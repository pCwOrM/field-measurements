#!/usr/bin/env python3
"""End-to-end verification suite for `v2/unified_formula_wm/` (6/6 checks).

Runs static AST, JSON parity, and before-vs-after Phase 3.1 AST-gate audits
in any Python environment, AND executes live PyTorch end-to-end tensor tests
across upstream `program.py` (1,102), patched core (64x64 / T=6 / anisotropic),
`UnifiedBestStrategy` (77 families / 1,126 outputs), and `UnifiedFormulaWMEncoder`
(Physics-JEPA `active_matter`, `shear_flow`, `rayleigh_benard` + noise stress)
whenever PyTorch is installed (including GitHub Actions CI and `uv`).
"""

from __future__ import annotations

import ast
import json
import pathlib
import sys

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
V2_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(V2_DIR / "ast_proof_gate"), str(V2_DIR / "physics_extension")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ast_proof_gate import audit_local_it98b_aggregate  # noqa: E402


def test_01_families_json_77_families_1126_parity() -> None:
    up = json.loads((THIS_DIR / "families_upstream_73.json").read_text(encoding="utf-8"))
    un = json.loads((THIS_DIR / "families_unified_77.json").read_text(encoding="utf-8"))
    assert len(up["families"]) == 73
    assert len(un["families"]) == 77
    assert un["n_families"] == 77 and un["n_outputs"] == 1126
    assert sum(int(f["output_dim"]) for f in un["families"]) == 1126
    assert all(len(f["numbers"]) == int(f["output_dim"]) for f in un["families"])
    print("[PASS] test_01_families_json_77_families_1126_parity (73->77 families, 1,126 exact named outputs)")


def test_02_ast_syntax_and_phase31_before_after_audit() -> None:
    up_path = THIS_DIR / "program_upstream_base.py"
    pa_path = THIS_DIR / "program_patched.py"
    un_path = THIS_DIR / "unified_program.py"
    for p in (up_path, pa_path, un_path):
        ast.parse(p.read_text(encoding="utf-8"))

    up_rep = audit_local_it98b_aggregate(up_path)
    pa_rep = audit_local_it98b_aggregate(pa_path)
    assert up_rep["total_feat_nodes_parsed"] == 73 and pa_rep["total_feat_nodes_parsed"] == 73
    assert not up_rep["line127_stack_in_forward"] and not pa_rep["line127_stack_in_forward"]
    up_c = up_rep["summary_counts"]
    pa_c = pa_rep["summary_counts"]
    assert pa_c["hardcoded_t8_or_7frame_nodes"] < up_c["hardcoded_t8_or_7frame_nodes"]
    assert pa_c["exact_eq_or_neq_static_gate_nodes"] < up_c["exact_eq_or_neq_static_gate_nodes"]
    assert pa_c["raw_pixel_fd_without_dxdy_nodes"] < up_c["raw_pixel_fd_without_dxdy_nodes"]
    assert pa_rep["flagged_node_count_total"] < up_rep["flagged_node_count_total"]
    print(
        f"[PASS] test_02_ast_syntax_and_phase31_before_after_audit "
        f"(total AST flags: {up_rep['flagged_node_count_total']}->{pa_rep['flagged_node_count_total']}; "
        f"T=8: {up_c['hardcoded_t8_or_7frame_nodes']}->{pa_c['hardcoded_t8_or_7frame_nodes']}, "
        f"exact_eq: {up_c['exact_eq_or_neq_static_gate_nodes']}->{pa_c['exact_eq_or_neq_static_gate_nodes']}, "
        f"unscaled_fd: {up_c['raw_pixel_fd_without_dxdy_nodes']}->{pa_c['raw_pixel_fd_without_dxdy_nodes']})"
    )


def _run_live_pytorch_tests() -> None:
    import torch
    from program_upstream_base import BestStrategy as UpstreamBestStrategy
    from program_patched import BestStrategy as PatchedBestStrategy
    from unified_program import UnifiedBestStrategy, UnifiedFormulaWMEncoder

    torch.manual_seed(7)

    # Test 03: Upstream base exact 73 families / 1,102 outputs
    up_model = UpstreamBestStrategy().eval()
    x128 = torch.randn(2, 8, 12, 128, 128) * 0.2 + 1.5
    inp128 = {
        "x": x128,
        "dx": torch.full((2,), 0.05),
        "dy": torch.full((2,), 0.05),
        "dt": torch.full((2,), 0.02),
    }
    with torch.no_grad():
        up_list = up_model(inp128)
    assert isinstance(up_list, list) and len(up_list) == 73
    up_cat = torch.cat([f.reshape(2, -1) for f in up_list], dim=1)
    assert up_cat.shape == (2, 1102)
    print(f"[PASS] test_03_upstream_base_live_pytorch (73 families, shape={tuple(up_cat.shape)})")

    # Test 04: Patched core runs on 64x64 small grid + non-standard T=6 + anisotropic dx/dy
    pa_model = PatchedBestStrategy().eval()
    for tag, shape, dxv, dyv in [
        ("small_64x64_T8", (2, 8, 12, 64, 64), 0.05, 0.05),
        ("nonstd_T6_128", (2, 6, 12, 128, 128), 0.05, 0.05),
        ("aniso_4to1_64", (2, 8, 12, 64, 64), 0.02, 0.08),
    ]:
        B = shape[0]
        inp = {
            "x": torch.randn(*shape) * 0.2 + 1.5,
            "dx": torch.full((B,), dxv),
            "dy": torch.full((B,), dyv),
            "dt": torch.full((B,), 0.02),
        }
        with torch.no_grad():
            y = pa_model(inp, return_list=False)
        assert y.shape == (B, 1102) and torch.isfinite(y).all(), (tag, y.shape)
    print("[PASS] test_04_patched_core_64x64_T6_anisotropic_live (all 3 stress shapes finite, width=1,102)")

    # Test 05: UnifiedBestStrategy (77 families / 1,126 outputs) + UnifiedFormulaWMEncoder across all 3 Physics-JEPA layouts
    uni = UnifiedBestStrategy(mode="unified_1126").eval()
    with torch.no_grad():
        uni_list = uni(inp128, return_list=True)
        uni_cat = uni(inp128, return_list=False)
    assert len(uni_list) == 77 and uni_cat.shape == (2, 1126) and torch.isfinite(uni_cat).all()
    un_meta = json.loads((THIS_DIR / "families_unified_77.json").read_text(encoding="utf-8"))
    live_widths = [int(f.reshape(2, -1).shape[1]) for f in uni_list]
    json_widths = [int(f["output_dim"]) for f in un_meta["families"]]
    assert live_widths == json_widths, f"Width mismatch: {[(i, a, b) for i, (a, b) in enumerate(zip(live_widths, json_widths)) if a != b]}"

    jepa_specs = [
        ("active_matter", (1, 11, 16, 64, 64)),
        ("shear_flow", (1, 4, 16, 64, 64)),
        ("rayleigh_benard", (1, 4, 16, 64, 64)),
    ]
    for ds_name, ctx_shape in jepa_specs:
        enc_full = UnifiedFormulaWMEncoder(ds_name, mode="unified_1126").eval()
        enc_shld = UnifiedFormulaWMEncoder(ds_name, mode="noise_shield_24").eval()
        ctx = torch.randn(*ctx_shape) * 0.2 + 1.0
        with torch.no_grad():
            y_full = enc_full(ctx)
            y_shld = enc_shld(ctx)
        assert y_full.shape == (1, 1126) and torch.isfinite(y_full).all()
        assert y_shld.shape == (1, 24) and torch.isfinite(y_shld).all()
    print("[PASS] test_05_unified_77_1126_and_physics_jepa_encoders (active_matter, shear_flow, rayleigh_benard)")

    # Test 06: Live Physics-JEPA 5% noise stress test verifying Family 74-77 exact nu recovery under noise
    H = W = 64
    T = 8
    dx = dy = 2.0 * np.pi / H
    dt = 0.05
    nu_true = 0.06
    k = 2.0
    xs = np.arange(W) * dx
    ys = np.arange(H) * dy
    XX, YY = np.meshgrid(xs, ys)
    x_clean = np.zeros((1, T, 12, H, W), dtype=np.float32)
    for t in range(T):
        decay = np.exp(-2.0 * nu_true * (k**2) * (t * dt))
        x_clean[0, t, 2] = -np.cos(k * XX) * np.sin(k * YY) * decay
        x_clean[0, t, 3] = np.sin(k * XX) * np.cos(k * YY) * decay
        x_clean[0, t, 0] = np.sin(k * XX) * np.cos(k * YY) * np.exp(-2.0 * 0.015 * (k**2) * (t * dt))
    rng = np.random.default_rng(123)
    sigma = 0.05 * np.std(x_clean[0, 0, 2])
    x_noisy = x_clean.copy()
    x_noisy[:, :, 0] += rng.normal(0.0, sigma, size=x_clean[:, :, 0].shape).astype(np.float32)
    x_noisy[:, :, 2] += rng.normal(0.0, sigma, size=x_clean[:, :, 2].shape).astype(np.float32)
    x_noisy[:, :, 3] += rng.normal(0.0, sigma, size=x_clean[:, :, 3].shape).astype(np.float32)

    shld = UnifiedBestStrategy(mode="noise_shield_24").eval()
    inp_n = {
        "x": torch.from_numpy(x_noisy),
        "dx": torch.tensor([dx], dtype=torch.float32),
        "dy": torch.tensor([dy], dtype=torch.float32),
        "dt": torch.tensor([dt], dtype=torch.float32),
    }
    with torch.no_grad():
        f24 = shld(inp_n, return_list=False)[0].numpy()
    nu_est = float(np.exp(f24[1]))  # f74_log_nu_ro_lag1_unbiased (natural log)
    rel_err = abs(nu_est - nu_true) / nu_true
    assert rel_err < 0.05, f"Expected <5% error on noisy nu recovery, got {rel_err*100:.2f}%"
    print(f"[PASS] test_06_live_noisy_transport_recovery (5% noise: nu_est={nu_est:.4f} vs true={nu_true:.4f}, rel_err={rel_err*100:.2f}%)")


if __name__ == "__main__":
    test_01_families_json_77_families_1126_parity()
    test_02_ast_syntax_and_phase31_before_after_audit()
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False
    if has_torch:
        _run_live_pytorch_tests()
        print("\nALL 6/6 UNIFIED FORMULA WORLD MODEL (1,126 OUTPUTS) LIVE PYTORCH & AST TESTS PASSED!")
    else:
        print("[INFO] PyTorch not installed in system Python; static AST + JSON parity (2/2) PASSED. Run with `uv run --extra-index-url https://download.pytorch.org/whl/cpu --with torch --with numpy python unified_formula_wm/test_unified_formula_wm.py` for full 6/6 live PyTorch execution.")
