/-
  NC05_reynolds_orr_missing_nonzero_enstrophy.lean
  ================================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Theorem `reynolds_orr_exact_nu` in `NoiseRobustBudgets.lean`.
  Defective claim: Drops the physical non-degeneracy hypothesis `(hOm : Omega ≠ 0)`
  and attempts to prove unique viscosity recovery `nu_est_n * nu_d = nu_n * nu_est_d`
  even on a quiescent zero-enstrophy flow (`Omega = 0, neg_dE_dt = 0`).
  Expected kernel failure: Unprovable without `hOm` (counterexample: `Omega = 0`,
  `neg_dE_dt = 0`, `nu_n = 1, nu_d = 1, nu_est_n = 2, nu_est_d = 1`).
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC05

theorem nc05_reynolds_orr_without_nonzero_omega_rejected
    (neg_dE_dt Omega nu_n nu_d nu_est_n nu_est_d : Int)
    (h_law : nu_d * neg_dE_dt = nu_n * Omega)
    (h_est : nu_est_d * neg_dE_dt = nu_est_n * Omega) :
    nu_est_n * nu_d = nu_n * nu_est_d := by
  exact Int.eq_of_mul_eq_mul_right (by omega : Omega ≠ 0) (by
    calc
      (nu_est_n * nu_d) * Omega
          = nu_d * (nu_est_n * Omega) := by
            rw [Int.mul_comm nu_est_n nu_d, Int.mul_assoc]
      _ = nu_d * (nu_est_d * neg_dE_dt) := by rw [← h_est]
      _ = nu_est_d * (nu_d * neg_dE_dt) := by rw [Int.mul_left_comm]
      _ = nu_est_d * (nu_n * Omega) := by rw [h_law]
      _ = (nu_n * nu_est_d) * Omega := by
            rw [Int.mul_comm nu_est_d (nu_n * Omega), Int.mul_assoc,
                Int.mul_comm Omega nu_est_d, ← Int.mul_assoc])

end ReadablePhysicsWM.V2.NegativeControls.NC05
