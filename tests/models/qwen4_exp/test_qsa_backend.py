"""The QSA backend behind the real Qwen4ExpAttention layer.

(a) dense-oracle equivalence -- while a request sees at most ``index_budget + index_ratio - 1``
    tokens every complete block is selected, so QSA IS dense attention: the selection must be
    exactly the causal prefix and the layer output must match ``TorchDenseQSAReference`` (fp32)
    and a flashinfer dense run over the same pool;
(b) chunked prefill at unaligned cut points equals one-shot prefill (the dual-source compress);
(c) a captured decode or verify replay equals the eager step.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from .common import Fixture, requires_cuda, parsed_config, selection_spy

QSA_LAYER = 3


def _inputs(fixture: Fixture, lengths, extra: int = 0, seed: int = 11):
    generator = torch.Generator(device=fixture.device).manual_seed(seed)
    return [
        torch.randn(
            n + extra, fixture.config.hidden_size, device=fixture.device,
            dtype=fixture.dtype, generator=generator,
        )
        * 0.5
        for n in lengths
    ]


def _assert_selection_is_causal_prefix(indices: torch.Tensor, positions: torch.Tensor) -> None:
    for row, position in enumerate(positions.tolist()):
        selected = indices[row][indices[row] >= 0]
        assert torch.equal(
            selected.sort().values,
            torch.arange(position + 1, dtype=selected.dtype, device=selected.device),
        ), f"row {row} (position {position}) did not select its whole causal prefix"


@requires_cuda
def test_prefill_is_dense_below_the_budget(monkeypatch):
    """bs=3 ragged prefill, longest request exactly at budget + ratio - 1."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=128)
    attn = fixture.layer(QSA_LAYER)
    lengths = [2051, 1000, 137]
    inputs = _inputs(fixture, lengths)
    x = torch.cat([row[:n] for row, n in zip(inputs, lengths)])
    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]

    seen = selection_spy(monkeypatch, fixture.backend)
    batch = fixture.batch(reqs, "prefill")
    got = attn.forward(x, batch)
    _assert_selection_is_causal_prefix(seen["indices"], batch.positions)

    fixture.ctx.attn_backend = _dense_oracle(fixture)
    reference = attn.forward(x, batch)
    torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)


def _dense_oracle(fixture: Fixture):
    from freetoken.models.qwen4_exp.attention import TorchDenseQSAReference

    return TorchDenseQSAReference(
        fixture.config,
        num_slots=fixture.num_req_slots,
        max_len=4096,
        device=fixture.device,
        dtype=fixture.dtype,
    )


@requires_cuda
def test_decode_is_dense_below_the_budget(monkeypatch):
    """Prefill then five decode steps, sparse path vs the fp32 dense oracle."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=128)
    attn = fixture.layer(QSA_LAYER)
    lengths, steps = [300, 411, 64], 5
    inputs = _inputs(fixture, lengths, extra=steps)
    oracle = _dense_oracle(fixture)

    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]
    seen = selection_spy(monkeypatch, fixture.backend)

    steps_x = [torch.cat([row[:n] for row, n in zip(inputs, lengths)])]
    steps_x += [
        torch.stack([row[n + step] for row, n in zip(inputs, lengths)]) for step in range(steps)
    ]
    for step, x in enumerate(steps_x):
        if step:
            for req in reqs:
                fixture.step(req)
        batch = fixture.batch(reqs, "prefill" if step == 0 else "decode")
        fixture.ctx.attn_backend = fixture.backend
        got = attn.forward(x, batch)
        _assert_selection_is_causal_prefix(seen["indices"], batch.positions)
        fixture.ctx.attn_backend = oracle
        reference = attn.forward(x, batch)
        torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)


@requires_cuda
def test_flashinfer_dense_matches_the_sparse_path():
    """The engine's dense FULL backend over the same pool, as an independent oracle."""
    pytest.importorskip("flashinfer")
    from freetoken.attention.fi import FlashInferBackend

    config = parsed_config()
    fixture = Fixture(config, num_pages=64)
    attn = fixture.layer(QSA_LAYER)
    length = 500
    x = _inputs(fixture, [length])[0]
    req = fixture.req(0, 0, length)
    got = attn.forward(x, fixture.batch([req], "prefill"))

    dense = FlashInferBackend(config)
    oracle = _dense_oracle(fixture)
    kv = {}

    def prepare(attn, index, layer_id, batch):
        q, kv["k"], kv["v"], gate = oracle.project(attn, batch)
        return q, gate

    fixture.ctx.attn_backend = SimpleNamespace(
        qsa_plan=lambda layer_id, batch: None,
        qsa_prepare=prepare,
        qsa_select=lambda layer_id, batch: None,
        qsa_attend=lambda q, indices, layer_id, batch: dense.forward(
            q, kv["k"], kv["v"], layer_id, batch
        ),
    )
    batch = fixture.batch([req], "prefill")
    dense.prepare_metadata(batch)
    reference = attn.forward(x, batch)
    torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("cut", [1001, 4096, 4097], ids=["unaligned", "page-boundary", "boundary+1"])
def test_chunked_prefill_matches_one_shot(cut: int, monkeypatch):
    """Cut points that are not multiples of index_ratio exercise the dual-source compress."""
    config = parsed_config()
    fixture = Fixture(config, num_pages=512)
    attn = fixture.layer(QSA_LAYER)
    length = 5000
    x = _inputs(fixture, [length])[0]
    seen = selection_spy(monkeypatch, fixture.backend)

    one_shot = attn.forward(x, fixture.batch([fixture.req(0, 0, length)], "prefill"))
    one_shot_indices = seen["indices"]
    head = fixture.req(1, 0, cut)
    attn.forward(x[:cut], fixture.batch([head], "prefill"))
    tail = fixture.req(1, cut, length)
    got = attn.forward(x[cut:], fixture.batch([tail], "prefill"))
    assert torch.equal(seen["indices"], one_shot_indices[cut:])
    # NOTE: cuBLAS may take another algorithm (split-K on sm_89) for the shorter tail, so the bf16 projections can differ by an ulp
    torch.testing.assert_close(got, one_shot[cut:], rtol=2**-6, atol=2**-10)


@requires_cuda
@pytest.mark.parametrize("rows_per_req", [1, 4], ids=["decode", "verify"])
def test_decode_graph_replay_matches_eager(rows_per_req):
    config = parsed_config()
    # the pending ring holds the rows a verify may reject
    fixture = Fixture(config, num_pages=256, num_speculative_tokens=rows_per_req - 1)
    attn = fixture.layer(QSA_LAYER)
    lengths, steps = [300, 411], 4
    bs, phase = len(lengths), "decode" if rows_per_req == 1 else "verify"
    inputs = _inputs(fixture, lengths, extra=steps * rows_per_req)
    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]
    attn.forward(
        torch.cat([row[:n] for row, n in zip(inputs, lengths)]),
        fixture.batch(reqs, "prefill"),
    )

    fixture.backend.init_capture_graph(max_seq_len=fixture.page_table.shape[1], bs_list=[bs], rows_per_req=rows_per_req)
    dummy = SimpleNamespace(
        table_idx=fixture.num_req_slots - 1, cached_len=1, device_len=1 + rows_per_req, extend_len=rows_per_req
    )
    rows = bs * rows_per_req
    static = {
        "x": torch.zeros(rows, config.hidden_size, device=fixture.device, dtype=fixture.dtype),
        "positions": torch.zeros(rows, dtype=torch.int32, device=fixture.device),
        "out_loc": torch.zeros(rows, dtype=torch.int32, device=fixture.device),
    }
    capture_batch = SimpleNamespace(
        padded_reqs=[dummy] * bs, reqs=[dummy] * bs, phase=phase, size=bs, padded_size=bs,
        is_prefill=False, is_decode=rows_per_req == 1, positions=static["positions"],
        get_attn_positions=lambda: static["positions"],
        out_loc=static["out_loc"], attn_metadata=None, active_table_idx=None,
    )
    fixture.backend.prepare_for_capture(capture_batch)
    attn.forward(static["x"], capture_batch)  # warmup, same metadata object as the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = attn.forward(static["x"], capture_batch)
    torch.cuda.synchronize()

    for step in range(steps):
        for req in reqs:
            fixture.step(req, rows_per_req)
        start = step * rows_per_req
        x = torch.cat([row[n + start : n + start + rows_per_req] for row, n in zip(inputs, lengths)])
        batch = fixture.batch(reqs, phase)
        static["x"].copy_(x)
        static["positions"].copy_(batch.positions)
        static["out_loc"].copy_(batch.out_loc)
        fixture.backend.prepare_for_replay(batch)
        # replay must stage into the captured buffers, never reallocate them
        md = batch.attn_metadata
        assert md.block_table.data_ptr() == fixture.backend._graph["block_table"].data_ptr()
        graph.replay()
        replayed = captured_out.clone()
        eager = attn.forward(x, fixture.batch(reqs, phase))
        assert torch.equal(replayed, eager), f"graph replay diverged at {phase} step {step}"


def _is_rdna4() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")
    )


@requires_cuda
@pytest.mark.parametrize("octave", [False, True], ids=["bf16", "octave"])
def test_verify_after_rejected_rows_compresses_like_decode(octave):
    """A verify whose last rows get rejected must leave the pending ring able to close the open group: the next verify compresses it as decode steps do.
    The octave case also checks the attention output of the second verify against decode
    (2026-12-17, claude-code/claude-opus-5-5): a rejected draft's K/V must not leak into later reads."""
    from freetoken.kvcache.format import NONE, OCTAVE

    if octave and not _is_rdna4():
        pytest.skip("octave kernels need gfx1200/gfx1201")
    config = parsed_config()
    rows, ratio = 4, config.qwen4_args.index_ratio
    fixture = Fixture(config, num_pages=64, num_speculative_tokens=rows - 1, kv_format=OCTAVE if octave else NONE)
    attn = fixture.layer(QSA_LAYER)
    # group 300..303 is open after the prompt, its first member in the ring
    length = 301
    x = _inputs(fixture, [length], extra=rows + 1)[0]
    # the rejected drafts are different tokens from the ones later accepted at the same positions
    junk = torch.randn_like(x[length : length + rows]) * 4
    spec, decode = fixture.req(0, 0, length), fixture.req(1, 0, length)
    attn.forward(torch.cat([x[:length]] * 2), fixture.batch([spec, decode], "prefill"))
    # verify 301..304 and keep only 301, then verify 302..305, which closes the group at 303
    fixture.step(spec, rows)
    first = torch.cat([x[length : length + 1], junk[1:]])
    attn.forward(first, fixture.batch([spec], "verify"))
    spec.device_len = length + 1
    fixture.step(spec, rows)
    spec_out = attn.forward(x[length + 1 : length + 1 + rows], fixture.batch([spec], "verify"))
    decode_outs = []
    for position in range(length, length + 1 + rows):
        fixture.step(decode)
        decode_outs.append(attn.forward(x[position : position + 1], fixture.batch([decode], "decode")))
    if octave:
        torch.testing.assert_close(
            spec_out.float(), torch.cat(decode_outs[1:]).float(), rtol=2e-2, atol=2e-2
        )

    group = length - length % ratio
    slab = fixture.pool.cmp_k_cache(0)
    got, want = (slab[int(fixture.page_table[r.table_idx, group]) // ratio].float() for r in (spec, decode))
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_row_chunked_scoring_matches_one_chunk(monkeypatch):
    """The scoring workspace bound splits long prefills into row chunks."""
    import freetoken.attention.qsa_sparse as qsa_sparse

    config = parsed_config()
    fixture = Fixture(config, num_pages=64)
    attn = fixture.layer(QSA_LAYER)
    length = 600
    x = _inputs(fixture, [length])[0]
    whole = attn.forward(x, fixture.batch([fixture.req(0, 0, length)], "prefill"))

    columns = fixture.page_table.shape[1] // config.qwen4_args.index_ratio
    monkeypatch.setattr(qsa_sparse, "_LOGITS_WORKSPACE_BYTES", 64 * columns * 4)
    chunked = attn.forward(x, fixture.batch([fixture.req(1, 0, length)], "prefill"))
    assert torch.equal(chunked, whole)


@requires_cuda
def test_two_qsa_layers_keep_separate_slab_slots(monkeypatch):
    """Both QSA layers of one forward must hit their own slab slot and ring slice."""
    config = parsed_config(num_layers=8)
    assert config.attention_groups[1].layer_ids == (3, 7)
    fixture = Fixture(config, num_pages=64)
    layers = [fixture.layer(layer_id, seed=layer_id) for layer_id in (3, 7)]
    oracle = _dense_oracle(fixture)
    lengths, steps = [200, 71], 3
    inputs = _inputs(fixture, lengths, extra=steps)
    reqs = [fixture.req(i, 0, n) for i, n in enumerate(lengths)]

    xs = [torch.cat([row[:n] for row, n in zip(inputs, lengths)])]
    xs += [torch.stack([row[n + step] for row, n in zip(inputs, lengths)]) for step in range(steps)]
    for step, x in enumerate(xs):
        if step:
            for req in reqs:
                fixture.step(req)
        batch = fixture.batch(reqs, "prefill" if step == 0 else "decode")
        for attn in layers:
            fixture.ctx.attn_backend = fixture.backend
            got = attn.forward(x, batch)
            fixture.ctx.attn_backend = oracle
            reference = attn.forward(x, batch)
            torch.testing.assert_close(got.float(), reference.float(), rtol=2e-2, atol=2e-2)

    slab = fixture.pool.cmp_k_cache
    assert not torch.equal(slab(0), slab(1))


@requires_cuda
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")
    ),
    reason="octave kernels need gfx1200/gfx1201",
)
def test_octave_verify_matches_decode():
    """Octave KV under verify must land on the same tokens as step decode: all-accepted verify
    rows, then the same positions one at a time -- outputs and the closed group's slab row equal."""
    from freetoken.kvcache.format import OCTAVE

    config = parsed_config()
    rows, ratio = 4, config.qwen4_args.index_ratio
    fixture = Fixture(config, num_pages=64, kv_format=OCTAVE, num_speculative_tokens=rows - 1)
    attn = fixture.layer(QSA_LAYER)
    length = 301  # group 300..303 is open after the prompt; the first verify closes it
    x = _inputs(fixture, [length], extra=rows * 2)[0]
    spec, decode = fixture.req(0, 0, length), fixture.req(1, 0, length)

    attn.forward(torch.cat([x[:length]] * 2), fixture.batch([spec, decode], "prefill"))

    spec_outs, decode_outs = [], []
    for rnd in range(2):
        fixture.step(spec, rows)
        spec_outs.append(
            attn.forward(
                x[length + rnd * rows : length + (rnd + 1) * rows], fixture.batch([spec], "verify")
            )
        )
        for step in range(rows):
            pos = length + rnd * rows + step
            fixture.step(decode, 1)
            decode_outs.append(attn.forward(x[pos : pos + 1], fixture.batch([decode], "decode")))
    torch.testing.assert_close(
        torch.cat(spec_outs).float(), torch.cat(decode_outs).float(), rtol=2e-2, atol=2e-2
    )

    # the closed group's compressed row must match between the two paths
    group = length - length % ratio
    slab = fixture.pool.cmp_k_cache
    got = slab(0)[int(fixture.page_table[spec.table_idx, group]) // ratio].float()
    want = slab(0)[int(fixture.page_table[decode.table_idx, group]) // ratio].float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
