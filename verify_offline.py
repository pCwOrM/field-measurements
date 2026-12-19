#!/usr/bin/env python3
"""One-command offline verification suite for field-measurements."""
import pathlib, subprocess, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def run(cmd, cwd=ROOT):
    print(f"==> {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd))
    if res.returncode != 0:
        print(f"FAILED (exit {res.returncode}): {' '.join(cmd)}")
        sys.exit(res.returncode)

def verify_api_smoke():
    from field_measurements import extract_gain_invariant_microscopy
    rng = np.random.default_rng(2026)
    img = rng.uniform(0.1, 10.0, size=(5, 64, 64))
    d1 = extract_gain_invariant_microscopy(img)
    d2 = extract_gain_invariant_microscopy(img * 5.0)
    drift = float(np.linalg.norm(d1 - d2) / (np.linalg.norm(d1) + 1e-12))
    assert d1.shape == (65,), f"Unexpected shape: {d1.shape}"
    assert drift < 1e-9, f"Gain invariance failed: drift={drift}"
    print(f"[PASS] API smoke: 65-dim microscopy descriptor 5x gain drift = {drift:.3e}")

def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    verify_api_smoke()
    run([sys.executable, "analysis/check_decay.py"])
    run([sys.executable, "analysis/motion.py", "--check"])
    run([sys.executable, "physics_extension/run_spacing_check.py", "--check"])
    run([sys.executable, "analysis/convection_checks/mismatched_noise.py", "--verify-csv"])
    run([sys.executable, "analysis/figures.py"])
    expected_figs = ["convection.pdf", "motion.pdf", "decay.pdf", "parameters.pdf", "walrus.pdf", "fields.pdf"]
    for name in expected_figs:
        p = ROOT / "figures" / name
        if not p.exists() or p.stat().st_size < 5000:
            print(f"MISSING OR EMPTY FIGURE: {p}")
            sys.exit(1)
    run([sys.executable, "ast_proof_gate/test_ast_proof_gate.py"])
    run([sys.executable, "physics_extension/test_families_74_77.py"])
    run([sys.executable, "cross_domain_benchmarks/test_cross_domain_benchmarks.py"])
    run([sys.executable, "real_wetlab_cell_painting/test_jump_cp_wetlab.py"])
    run([sys.executable, "real_wetlab_cell_painting/test_jump_cp_dl_baselines.py"])
    run([sys.executable, "real_pde_the_well_eval/test_convection_5draw_loo.py"])
    run([sys.executable, "real_pde_the_well_eval/test_the_well_later_ablation.py"])
    print("\nALL 13 OFFLINE VERIFICATION CHECKS PASSED (API + 6/6 figures + decay + motion + spacing + mismatched CSV + AST gate + physics + Cahn-Hilliard + JUMP-CP + 35-regime RB).")

if __name__ == "__main__":
    main()
