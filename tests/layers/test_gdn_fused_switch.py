"""FREETOKEN_GDN_FUSED: the fused GDN prefill kernels are on unless turned off. Needs no GPU; the kernels are tested in test_gdn.py."""

from freetoken.kernel.fla import gdn_fused


def test_fused_prefill_is_on_unless_turned_off(monkeypatch, tmp_path):
    flag = tmp_path / "gdn_fused.on"
    monkeypatch.setattr(gdn_fused, "FLAG_FILE", flag)
    monkeypatch.delenv("FREETOKEN_GDN_FUSED", raising=False)
    assert gdn_fused.enabled()
    for mode, on in [("1", True), ("0", False), ("file", False)]:
        monkeypatch.setenv("FREETOKEN_GDN_FUSED", mode)
        assert gdn_fused.enabled() == on
    flag.touch()
    assert gdn_fused.enabled()
