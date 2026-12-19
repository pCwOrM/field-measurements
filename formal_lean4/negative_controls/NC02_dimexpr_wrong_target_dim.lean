/-
  NC02_dimexpr_wrong_target_dim.lean
  ==================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Phase 3.1 AST-to-Lean4 `DimExpr` target-dimension gate.
  Defective claim: A velocity gradient `grad_x(u)` (dimension T^-1, `some (0, -1, 0)`)
  matches kinematic viscosity / diffusivity target `L^2 T^-1` (`some (2, -1, 0)`).
  Expected kernel failure: `rfl` rejects `some (0, -1, 0) = some (2, -1, 0)`.
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC02

inductive DimExpr where
  | var  : Int → Int → Int → DimExpr
  | diff : Int → Int → Int → DimExpr → DimExpr

def evalDim : DimExpr → Option (Int × Int × Int)
  | .var l t m => some (l, t, m)
  | .diff dl dt dm a =>
      match evalDim a with
      | some (l, t, m) => some (l + dl, t + dt, m + dm)
      | none => none

-- Valid gradient grad_x(u), but wrong physical target dimension (T^-1 != L^2 T^-1)
def gradUExpr : DimExpr :=
  DimExpr.diff (-1) 0 0 (DimExpr.var 1 (-1) 0)

theorem nc02_wrong_target_dim_rejected :
    evalDim gradUExpr = some (2, -1, 0) := by
  rfl

end ReadablePhysicsWM.V2.NegativeControls.NC02
