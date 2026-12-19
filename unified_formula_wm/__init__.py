"""Unified Frozen Formula World Model (73+4 = 77 families, 1,126 outputs).

Integrates Kamer Ali Yuksel's released 73-family (1,102-output) formula world
model (`program.py` from `kayuksel/physical-representation-learning`, branch
`formula-world-model-baseline`) with canonical hardening patches (P1-P6) and
the 24-output Lag-1 first-order conservation-budget + DC-centered even-m
Fourier Local Zernike noise shield (`Family 74..77`).
"""

from .unified_program import UnifiedBestStrategy, UnifiedFormulaWMEncoder, load_program

__all__ = ["UnifiedBestStrategy", "UnifiedFormulaWMEncoder", "load_program"]
