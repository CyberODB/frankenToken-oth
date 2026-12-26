"""The GatedDeltaNet layer against the pure-torch HF reference math (``layers/linear_attn/gdn_reference.py``): a ragged bs=3 prefill (up to 1000 tokens), decode steps and a speculative verify off the carried state, for both GQA head ratios and both output gates."""

from __future__ import annotations

import pytest
import torch

from freetoken.core import Batch, Context, Req, SamplingParams
from freetoken.layers.linear_attn import GatedDeltaNet
from freetoken.layers.linear_attn.gdn_reference import GatedDeltaNetReference
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.utils import torch_dtype

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
HIDDEN, HEAD_DIM, CONV_K, EPS = 256, 128, 4, 1e-6
RTOL = ATOL = 2e-2
# (num_k_heads, num_v_heads) per value:key head ratio; 3:1 is the Qwen3.8-Flash-Next shape.
HEADS = {2: (8, 16), 3: (16, 48)}
K = 3  # drafts per verify step


def _bf(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(DEV, torch.bfloat16)


def _state_dict(ref) -> dict[str, torch.Tensor]:
    """HF's four in_proj matrices fused into the op's single qkv|z|b|a GEMM. A_log / dt_bias
    stay fp32, as the weight loader keeps them."""
    return {
        "in_proj.weight": _bf(torch.cat([ref.in_proj_qkv.weight, ref.in_proj_z.weight,
                                         ref.in_proj_b.weight, ref.in_proj_a.weight], dim=0)),
        "conv1d.weight": _bf(ref.conv1d.weight),
        "dt_bias": ref.dt_bias.detach().to(DEV, torch.float32),
        "A_log": ref.A_log.detach().to(DEV, torch.float32),
        "norm.weight": _bf(ref.norm.weight),
        "out_proj.weight": _bf(ref.out_proj.weight),
    }


def _make_layer(ratio: int, output_gate: str, seed: int = 0):
    """fp32 reference + bf16 kernel op over one set of weights. The op is built on meta under
    the serving dtype, the way the engine builds a model, so load_state_dict's dtype check bites."""
    from freetoken.distributed import set_tp_info, try_get_tp_info

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    num_k, num_v = HEADS[ratio]
    torch.manual_seed(seed)
    ref = GatedDeltaNetReference(
        hidden_size=HIDDEN, num_k_heads=num_k, num_v_heads=num_v, head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM, conv_kernel_size=CONV_K, rms_norm_eps=EPS, output_gate=output_gate,
    ).to(DEV).float().eval()
    with torch.no_grad():
        # HF inits A_log = log(U(0.01, 16)); a zero dt_bias or a unit gate norm would hide sign errors.
        ref.A_log.uniform_(0.01, 16.0).log_()
        ref.dt_bias.uniform_(-1.0, 1.0)
        ref.norm.weight.normal_(1.0, 0.1)
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        op = GatedDeltaNet(
            hidden_size=HIDDEN, num_k_heads=num_k, num_v_heads=num_v, head_k_dim=HEAD_DIM,
            head_v_dim=HEAD_DIM, conv_kernel_size=CONV_K, rms_norm_eps=EPS, layer_id=0,
            output_gate=output_gate,
        )
    op.load_state_dict(_state_dict(ref))
    return op, ref


def _ctx(monkeypatch, ratio: int, num_slots: int = 8) -> Context:
    import freetoken.core as core
    from freetoken.kvcache.linear_state_pool import LinearStatePool

    num_k, num_v = HEADS[ratio]
    group = LinearGatedDeltaGroupConfig(
        name="linear", layer_ids=(0,), num_key_heads=num_k, num_value_heads=num_v,
        key_head_dim=HEAD_DIM, value_head_dim=HEAD_DIM, conv_kernel_dim=CONV_K,
        output_gate="sigmoid",
    )
    ctx = Context(page_size=64)
    ctx.linear_state_pool = LinearStatePool(group, num_slots, torch.bfloat16, DEV, tp_size=1)
    ctx.linear_state_pool.attach_verify_scratch(num_slots, K + 1)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    return ctx


def _prefill(op, ctx: Context, lengths: list[int], seed: int):
    """One ragged prefill batch, one state slot per request. Returns the per-request hidden
    states, the reqs (for a follow-up decode) and the packed output."""
    torch.manual_seed(seed)
    hidden = [torch.randn(n, HIDDEN, device=DEV, dtype=torch.bfloat16) for n in lengths]
    reqs = [
        Req(input_ids=torch.zeros(n, dtype=torch.int32), table_idx=i + 1, cached_len=0,
            output_len=1, uid=i, sampling_params=SamplingParams(), cache_handle=None)
        for i, n in enumerate(lengths)
    ]
    batch = Batch(reqs=reqs, phase="prefill")
    batch.padded_reqs = reqs
    with ctx.forward_batch(batch):
        out = op.forward(torch.cat(hidden, dim=0))
    return hidden, reqs, out


def _step(op, ctx: Context, reqs, hidden: torch.Tensor, phase: str = "decode", rows: int = 1) -> torch.Tensor:
    batch = Batch(reqs=reqs, phase=phase, rows_per_req=rows)
    batch.padded_reqs = reqs
    with ctx.forward_batch(batch):
        return op.forward(hidden)


@torch.no_grad()
def _ref_out(ref, hidden: torch.Tensor) -> torch.Tensor:
    return ref(hidden.float().unsqueeze(0))[0]


def _set_fused(monkeypatch, on: bool) -> list:
    """Picks the prefill kernels; the returned list gets one entry per call of the fused ones."""
    from freetoken.kernel.fla import gdn_fused

    calls, real = [], gdn_fused.fused_gated_delta_rule
    monkeypatch.setenv("FREETOKEN_GDN_FUSED", "1" if on else "0")
    monkeypatch.setattr(gdn_fused, "fused_gated_delta_rule", lambda **kw: calls.append(1) or real(**kw))
    return calls


# 3:1 with sigmoid is Qwen3.8-Flash-Next; the sigmoid case also catches a layer that ignores output_gate (the default is silu)
@pytest.mark.parametrize("fused", [False, True], ids=["chunk", "fused"])
@pytest.mark.parametrize("ratio,output_gate", [(2, "silu"), (3, "sigmoid")])
def test_prefill_decode_and_verify_match_reference(monkeypatch, ratio, output_gate, fused):
    """bs=3 ragged prefill, a decode step, a verify of K+1 rows committed at a different accept count per request, then another decode step.
    Each step is checked against the reference over the request's whole sequence so far, so a state that did not survive a step, or a verify that wrote the live state, shows up in the next one."""
    calls = _set_fused(monkeypatch, fused)
    op, ref = _make_layer(ratio, output_gate, seed=ratio)
    ctx = _ctx(monkeypatch, ratio)
    lengths = [128, 1000, 37]
    seqs, reqs, out = _prefill(op, ctx, lengths, seed=13)
    assert len(calls) == fused

    off = 0
    for h, n in zip(seqs, lengths):
        torch.testing.assert_close(
            out[off:off + n].float(), _ref_out(ref, h), rtol=RTOL, atol=ATOL
        )
        off += n

    nxt = torch.randn(len(lengths), HIDDEN, device=DEV, dtype=torch.bfloat16)
    dec = _step(op, ctx, reqs, nxt)
    seqs = [torch.cat([h, nxt[i:i + 1]]) for i, h in enumerate(seqs)]
    for i, h in enumerate(seqs):
        torch.testing.assert_close(dec[i].float(), _ref_out(ref, h)[-1], rtol=RTOL, atol=ATOL)

    rows = torch.randn(len(lengths), K + 1, HIDDEN, device=DEV, dtype=torch.bfloat16)
    ver = _step(op, ctx, reqs, rows.flatten(0, 1), "verify", K + 1).view(len(lengths), K + 1, -1)
    for i, h in enumerate(seqs):
        want = _ref_out(ref, torch.cat([h, rows[i]]))[-(K + 1):]
        torch.testing.assert_close(ver[i].float(), want, rtol=RTOL, atol=ATOL)
    accepted = [1, 2, K + 1]
    # FT_DECODE_CKPT replays a prefix of the step into another slot first: with the same count it is the live commit bit for bit,
    # rows sharing the padding slot are fine, and the live commit after it is not disturbed (checked by the decode below)
    pool = ctx.linear_state_pool
    pool.copy_from(reqs[2].table_idx, 7)
    pool.commit_verify([pool.padding_slot, pool.padding_slot, 7], [1, 1, accepted[2]])
    pool.commit_verify([r.table_idx for r in reqs], accepted)
    assert torch.equal(pool.recurrent_states[:, 7], pool.recurrent_states[:, reqs[2].table_idx])
    assert torch.equal(pool.conv_states[:, 7], pool.conv_states[:, reqs[2].table_idx])
    seqs = [torch.cat([h, rows[i, :n]]) for i, (h, n) in enumerate(zip(seqs, accepted))]

    last = torch.randn(len(lengths), HIDDEN, device=DEV, dtype=torch.bfloat16)
    dec = _step(op, ctx, reqs, last)
    for i, h in enumerate(seqs):
        want = _ref_out(ref, torch.cat([h, last[i:i + 1]]))[-1]
        torch.testing.assert_close(dec[i].float(), want, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("ratio", [2, 3])
def test_fused_prefill_matches_chunk_path(monkeypatch, ratio):
    """The fused prefill kernels against the shipped ones on a prompt read in two pieces: output, live state and the prefix-cache snapshot.
    The third request is too short for a snapshot and the fourth is not, so a snapshot row taken by the wrong index shows."""
    op, _ = _make_layer(ratio, "sigmoid", seed=ratio)
    pieces = [[128, 1000, 37, 65], [200, 64, 30, 129]]
    torch.manual_seed(29)
    hidden = [torch.randn(sum(p), HIDDEN, device=DEV, dtype=torch.bfloat16) for p in pieces]

    def run(fused: bool):
        calls = _set_fused(monkeypatch, fused)
        ctx = _ctx(monkeypatch, ratio, num_slots=16)
        got, done = [], [0] * len(pieces[0])
        for step, (lengths, h) in enumerate(zip(pieces, hidden)):
            reqs = [
                Req(input_ids=torch.zeros(c + n, dtype=torch.int32), table_idx=i + 1, cached_len=c, output_len=1, uid=i,
                    sampling_params=SamplingParams(), cache_handle=None, mamba_ping_pong=(5 + 2 * i, 6 + 2 * i), mamba_next_track_idx=step)
                for i, (c, n) in enumerate(zip(done, lengths))
            ]
            batch = Batch(reqs=reqs, phase="prefill")
            batch.padded_reqs = reqs
            with ctx.forward_batch(batch):
                got.append(op.forward(h).float())
            done = [c + n for c, n in zip(done, lengths)]
            tracked = [r.mamba_ping_pong[step] for r, n in zip(reqs, lengths) if n > 64]
            assert batch.fla_metadata.track_dst.tolist() == tracked
        monkeypatch.undo()
        assert len(calls) == len(pieces) * fused
        pool = ctx.linear_state_pool
        return got, pool.recurrent_states[0].clone(), pool.conv_states[0].clone()

    (out_a, rec_a, conv_a), (out_b, rec_b, conv_b) = run(False), run(True)
    for a, b in zip(out_a, out_b):
        torch.testing.assert_close(b, a, rtol=RTOL, atol=ATOL)
    assert torch.equal(conv_a, conv_b)
    # per slot: live ones 1-4, snapshots 5-12; a slot nothing wrote is the same on both sides
    for slot in range(1, 13):
        a, b = rec_a[slot].float(), rec_b[slot].float()
        assert (a - b).norm() <= 1e-2 * a.norm(), f"slot {slot}"
    assert not torch.equal(rec_a[5], rec_a[7])
