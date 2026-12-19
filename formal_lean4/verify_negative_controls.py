#!/usr/bin/env python3
"""
v2/formal_lean4/verify_negative_controls.py
===========================================
Adversarial Kernel-Rejection & Axiom-Gate Verification Suite for Core Lean 4.21.0.

Verifies two independent formal-methods soundness properties:
  1. Negative Controls (`NC01..NC08`):
     Compiles 8 intentionally defective / false physical and AST-gate claims
     directly with Core Lean 4.21.0 (zero Mathlib) and asserts that EVERY
     file is rejected (`returncode != 0`) for a genuine semantic proof/type
     failure (`rfl` definitional mismatch or `omega` counterexample), NEVER
     for a syntax/parse error or missing import.
  2. Multi-line `sorryAx` & Custom-Axiom Gate Regression Test:
     Verifies that our multi-line `#print axioms` parser deterministically
     rejects `sorryAx`, custom axioms, and Lean warnings — both on wrapped
     synthetic multi-line outputs and on a live temporary `.lean` file
     containing `sorry`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
NC_DIR = THIS_DIR / "negative_controls"
REPORT_PATH = THIS_DIR / "negative_controls_report.json"

ALLOWED_CORE_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Genuine semantic rejection markers from Core Lean 4.21.0
SEMANTIC_REJECTION_PATTERNS = (
    "not definitionally equal",
    "rfl",
    "omega could not prove",
    "unsolved goals",
    "type mismatch",
    "decide",
)

# Forbidden parse / environment failure markers (would indicate broken test file, not semantic rejection)
FORBIDDEN_PARSE_PATTERNS = (
    "unexpected token",
    "unknown identifier",
    "unknown constant",
    "unknown module",
    "no such file",
)


def find_lean_exe() -> Optional[str]:
    found = shutil.which("lean")
    if found:
        return found
    for candidate in (
        Path.home() / ".elan" / "bin" / "lean.exe",
        Path.home() / ".elan" / "bin" / "lean",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def audit_lean_axioms_output(output: str) -> Tuple[bool, List[str]]:
    """
    Parse single-line and multi-line `#print axioms` output from Lean 4.
    Rejects `sorryAx`, any non-standard axiom outside ALLOWED_CORE_AXIOMS,
    and any compiler warning or error.
    """
    issues: List[str] = []
    if "sorryAx" in output:
        issues.append("Detected forbidden axiom `sorryAx`")
    if re.search(r"(?m)\bwarning:", output):
        issues.append("Detected compiler warning")

    # Capture multi-line axiom lists: `'foo' depends on axioms: [propext,\n sorryAx]`
    for m in re.finditer(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]+)\]", output, flags=re.DOTALL):
        thm = m.group(1)
        raw_axioms = [a.strip() for a in m.group(2).replace("\n", " ").split(",") if a.strip()]
        bad = [a for a in raw_axioms if a not in ALLOWED_CORE_AXIOMS]
        if bad:
            issues.append(f"Theorem `{thm}` depends on disallowed axiom(s): {bad}")
    return (len(issues) == 0), issues


def run_negative_controls(lean_exe: str) -> Dict[str, object]:
    nc_files = sorted(NC_DIR.glob("NC*.lean"))
    assert len(nc_files) == 8, f"Expected 8 negative control files (NC01..NC08), found {len(nc_files)}"

    lean_ver = subprocess.run([lean_exe, "--version"], capture_output=True, text=True).stdout.strip()
    results = []
    for nc_path in nc_files:
        t0 = time.perf_counter()
        proc = subprocess.run([lean_exe, str(nc_path)], capture_output=True, text=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        low = combined.lower()

        # 1. Must be rejected by Lean 4 kernel
        assert proc.returncode != 0, f"CRITICAL SOUNDNESS FAILURE: Lean ACCEPTED negative control {nc_path.name}!"

        # 2. Must NOT be a syntax / missing-symbol error
        for bad_tok in FORBIDDEN_PARSE_PATTERNS:
            assert bad_tok not in low, (
                f"Negative control {nc_path.name} failed with parse/env error ({bad_tok!r}), "
                f"not a semantic proof rejection:\n{combined}"
            )

        # 3. Must contain a genuine semantic proof/type rejection marker
        matched = [pat for pat in SEMANTIC_REJECTION_PATTERNS if pat in low]
        assert matched, (
            f"Negative control {nc_path.name} did not emit a recognized semantic kernel rejection:\n{combined}"
        )

        first_err = next((ln.strip() for ln in combined.splitlines() if "error:" in ln.lower()), combined.splitlines()[0])
        # Normalise absolute checkout paths to repo-relative paths for portable reports
        first_err = first_err.replace(str(NC_DIR) + "/", "formal_lean4/negative_controls/").replace(
            str(NC_DIR) + "\\", "formal_lean4/negative_controls/"
        )
        results.append(
            {
                "id": nc_path.name.split("_", 1)[0],
                "file": nc_path.name,
                "returncode": proc.returncode,
                "rejected_by_kernel": True,
                "semantic_markers": matched,
                "compile_ms": round(elapsed_ms, 1),
                "diagnostic": first_err,
            }
        )
        print(f"[PASS-REJECTED] {nc_path.name:50s} | rc={proc.returncode} | {elapsed_ms:6.1f} ms | {first_err}")

    # 4. Adversarial multi-line sorryAx & custom axiom audit gate regression tests
    multiline_sorry = "'Demo.thm' depends on axioms: [propext,\n Classical.choice,\n sorryAx]\n"
    ok_sorry, issues_sorry = audit_lean_axioms_output(multiline_sorry)
    assert not ok_sorry and any("sorryAx" in i for i in issues_sorry), f"Failed to catch multi-line sorryAx: {issues_sorry}"

    custom_ax = "'Demo.thm' depends on axioms: [propext, CustomPhysicalAxiom]\n"
    ok_custom, issues_custom = audit_lean_axioms_output(custom_ax)
    assert not ok_custom and any("CustomPhysicalAxiom" in i for i in issues_custom), f"Failed to catch custom axiom: {issues_custom}"

    clean_ax = "'Demo.thm' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n"
    ok_clean, issues_clean = audit_lean_axioms_output(clean_ax)
    assert ok_clean and not issues_clean, f"False positive on clean Core Lean axioms: {issues_clean}"

    # 5. Live temporary `.lean` file with `sorry` compiled through Lean 4.21.0
    with tempfile.TemporaryDirectory() as tmpdir:
        sorry_file = Path(tmpdir) / "AdversarialSorryCheck.lean"
        sorry_file.write_text(
            "theorem adversarial_sorry_probe : (1 : Nat) = 2 := by sorry\n"
            "#print axioms adversarial_sorry_probe\n",
            encoding="utf-8",
        )
        res_sorry = subprocess.run([lean_exe, str(sorry_file)], capture_output=True, text=True)
        out_sorry = (res_sorry.stdout or "") + "\n" + (res_sorry.stderr or "")
        ok_live, issues_live = audit_lean_axioms_output(out_sorry)
        assert not ok_live and any("sorryAx" in i for i in issues_live), (
            f"Live sorry probe was not caught by axiom gate:\n{out_sorry}"
        )
        print(f"[PASS-CAUGHT]   Adversarial live `sorryAx` probe rejected by axiom gate ({len(issues_live)} violations caught)")

    report = {
        "lean_version": lean_ver,
        "negative_controls_total": len(results),
        "negative_controls_rejected": sum(1 for r in results if r["rejected_by_kernel"]),
        "all_semantic_rejections": True,
        "multiline_sorry_gate_verified": True,
        "live_sorry_probe_caught": True,
        "mean_compile_ms": round(sum(r["compile_ms"] for r in results) / len(results), 1),
        "controls": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[PASS] {report['negative_controls_rejected']}/{report['negative_controls_total']} "
        f"Core Lean 4.21.0 Negative Controls semantically rejected "
        f"(mean {report['mean_compile_ms']} ms/file) + live `sorryAx` gate verified!"
    )
    return report


def main() -> int:
    lean_exe = find_lean_exe()
    if not lean_exe:
        print("ERROR: `lean` executable not found on PATH or ~/.elan/bin.", file=sys.stderr)
        return 1
    run_negative_controls(lean_exe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
