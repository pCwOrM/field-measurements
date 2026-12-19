#!/usr/bin/env python3
"""Unit tests for the Python AST -> Buckingham-Pi & Core Lean 4.21.0 Gate."""
from __future__ import annotations

import pathlib
import sys
import tempfile

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ast_proof_gate import (
    audit_four_evolved_programs,
    audit_python_source_ast,
    build_120_mutation_ast_pool,
    synthesize_and_compile_ast_lean_cert,
)


def test_01_120_mutation_pool_100pct_precision_recall() -> None:
    pool = build_120_mutation_ast_pool()
    assert len(pool) == 120
    # Verify all 120 function bodies (ignoring def header names) are structurally distinct
    bodies = {"\n".join(line for line in src.strip().splitlines()[1:]) for src, _, _ in pool}
    assert len(bodies) == 120, f"Expected 120 unique function bodies, got {len(bodies)}"
    tp = tn = fp = fn = 0
    for src, exp_dim, cat in pool:
        res = audit_python_source_ast(src, expected_dim=exp_dim)
        if cat.startswith("valid_"):
            if res.passed:
                tp += 1
            else:
                fn += 1
                raise AssertionError(f"False negative on {res.func_name}: {res.failures}")
        else:
            if not res.passed:
                tn += 1
            else:
                fp += 1
                raise AssertionError(f"False positive on {res.func_name} ({cat})")
    assert tp == 60 and tn == 60 and fp == 0 and fn == 0
    print(f"[PASS] test_01_120_mutation_pool_100pct_precision_recall (TP={tp}, TN={tn}, FP={fp}, FN={fn})")


def test_02_buckingham_pi_ast_catches_dim_error() -> None:
    bad_src = """
def bad_dim(u, p):
    return mean(u + p)
"""
    res = audit_python_source_ast(bad_src, expected_dim=(0, 0, 0))
    assert not res.passed
    assert any("DIM_ADD_MISMATCH" in f for f in res.failures), res.failures
    print(f"[PASS] test_02_buckingham_pi_ast_catches_dim_error ({res.failures})")


def test_03_ast_catches_line127_pad64_and_exact_eq() -> None:
    r1 = audit_python_source_ast("def f(a, b):\n    return torch.stack([a, b], dim=-1)\n")
    assert not r1.passed and any("LINE127" in f for f in r1.failures)
    r2 = audit_python_source_ast("def g(s):\n    return mean(s[:, :, 34:-34, 34:-34])\n")
    assert not r2.passed and any("GRID64_CRASH_RISK" in f for f in r2.failures)
    r3 = audit_python_source_ast("def h(s_t, s_t1):\n    return mean(s_t == s_t1)\n")
    assert not r3.passed and any("BRITTLE_EXACT_EQ_GATE" in f for f in r3.failures)
    print("[PASS] test_03_ast_catches_line127_pad64_and_exact_eq (3/3 exact tags)")


def test_04_live_ast_to_lean4_certificate() -> None:
    good_src = """
def ast_ro_lag1(u, omega, dx, dy, dt):
    num = -slope_t(0.5 * mean(u * u))
    den = mean(omega[:-1, 4:-4, 4:-4] * omega[1:, 4:-4, 4:-4])
    return num / den
"""
    res = audit_python_source_ast(good_src, expected_dim=(2, -1, 0))
    assert res.passed, res.failures
    assert res.inferred_dim == (2, -1, 0)
    assert res.max_pad_detected == 4
    with tempfile.TemporaryDirectory() as tmpd:
        res = synthesize_and_compile_ast_lean_cert(res, out_dir=pathlib.Path(tmpd), compile_live=True)
    assert len(res.lean_cert_sha256) == 64
    assert res.lean_dim_expr != "DimExpr.const", "Lowered DimExpr must be non-trivial"
    # Verify ALL 6 generated representative certificates prove non-trivial DimExpr trees
    cert_dir = pathlib.Path(__file__).resolve().parent / "generated_ast_certificates"
    cand_certs = sorted(cert_dir.glob("ASTCert_cand_*.lean"))
    assert len(cand_certs) == 6, f"Expected 6 candidate certs, got {len(cand_certs)}"
    for cp in cand_certs:
        ct = cp.read_text(encoding="utf-8")
        assert "def candidateExpr : DimExpr :=\n  DimExpr.const\n" not in ct, f"Trivial DimExpr.const in {cp.name}"
    print(
        f"[PASS] test_04_live_ast_to_lean4_certificate "
        f"(dim={res.inferred_dim}, pad={res.max_pad_detected}, lean_verified={res.lean_verified}, sha={res.lean_cert_sha256[:12]})"
    )


def test_05_soundness_rejects_dim_exp_and_unused_dx() -> None:
    r_exp = audit_python_source_ast("def bad_exp(u):\n    return mean(exp(u))\n")
    assert not r_exp.passed and any("DIM_TRANSCENDENTAL_NON_DIMLESS" in f for f in r_exp.failures), r_exp.failures
    r_dx = audit_python_source_ast("def unused_dx(s, dx, dy):\n    return mean(grad_x(s))\n")
    assert not r_dx.passed and any("MISSING_DX_DY_SCALING" in f for f in r_dx.failures), r_dx.failures
    print("[PASS] test_05_soundness_rejects_dim_exp_and_unused_dx (2/2 soundness checks)")


def test_06_four_evolved_programs_real_ast_counts() -> None:
    counts = audit_four_evolved_programs()
    expected = {
        "base": {"laplacian_references": 10, "fixed_pow10_comparisons": 14},
        "polymer": {"laplacian_references": 10, "fixed_pow10_comparisons": 23},
        "noise_a": {"laplacian_references": 10, "fixed_pow10_comparisons": 21},
        "noise_b": {"laplacian_references": 7, "fixed_pow10_comparisons": 19},
    }
    assert counts == expected, f"Real-program AST mismatch: {counts} != {expected}"
    print(f"[PASS] test_06_four_evolved_programs_real_ast_counts ({counts})")


if __name__ == "__main__":
    test_01_120_mutation_pool_100pct_precision_recall()
    test_02_buckingham_pi_ast_catches_dim_error()
    test_03_ast_catches_line127_pad64_and_exact_eq()
    test_04_live_ast_to_lean4_certificate()
    test_05_soundness_rejects_dim_exp_and_unused_dx()
    test_06_four_evolved_programs_real_ast_counts()
    print("\nALL 6/6 PYTHON AST-TO-LEAN4 GATE TESTS PASSED!")
