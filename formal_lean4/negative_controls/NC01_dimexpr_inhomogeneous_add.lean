/-
  NC01_dimexpr_inhomogeneous_add.lean
  ===================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Phase 3.1 AST-to-Lean4 `DimExpr` evaluator (`v2/ast_proof_gate/`).
  Defective claim: Adding velocity `u` (L^1 T^-1) to vorticity `omega` (T^-1)
  yields a dimensionally valid velocity (`some (1, -1, 0)`).
  Expected kernel failure: `evalDim` returns `none` on mismatched `DimExpr.add`,
  so `rfl` fails with a definitional equality mismatch.
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC01

inductive DimExpr where
  | const     : DimExpr
  | var       : Int → Int → Int → DimExpr
  | add       : DimExpr → DimExpr → DimExpr

def evalDim : DimExpr → Option (Int × Int × Int)
  | .const => some (0, 0, 0)
  | .var l t m => some (l, t, m)
  | .add a b =>
      match evalDim a, evalDim b with
      | some d1, some d2 => if d1 == d2 then some d1 else none
      | _, _ => none

-- Defective candidate AST: u (1,-1,0) + omega (0,-1,0)
def badExpr : DimExpr :=
  DimExpr.add (DimExpr.var 1 (-1) 0) (DimExpr.var 0 (-1) 0)

theorem nc01_false_dim_add_rejected :
    evalDim badExpr = some (1, -1, 0) := by
  rfl

end ReadablePhysicsWM.V2.NegativeControls.NC01
