/-
  NC03_grid64_pad36_underflow.lean
  ================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Patch P2 grid-safety invariant (`NoiseRobustBudgets.lean` & `ast_proof_gate.py`).
  Defective claim: An unguarded `pad = 36` interior crop leaves at least 4 valid
  interior points (`4 <= W - 2 * 36`) for all grids `W >= 64`.
  Expected kernel failure: `omega` rejects (counterexample: `W = 64`, `64 - 72 = 0 < 4`,
  matching the exact 64x64 zero-slice collapse diagnosed in the legacy baseline).
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC03

theorem nc03_pad36_grid64_collapse_rejected (W : Nat) (hW : 64 ≤ W) :
    4 ≤ W - 2 * (36 : Nat) := by
  omega

end ReadablePhysicsWM.V2.NegativeControls.NC03
