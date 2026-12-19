/-
  NC06_euler_gamma_missing_nonzero_grad_rho.lean
  ==============================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Compressible Euler adiabatic index identifiability (`CompressibleEulerGamma.lean`).
  Defective claim: Drops the non-uniform density gradient hypothesis (`grad_log_rho ≠ 0`)
  and attempts to prove unique `gamma` recovery from `grad_log_p = gamma * grad_log_rho`.
  Expected kernel failure: Unprovable when `grad_log_rho = 0` (uniform density field).
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC06

theorem nc06_euler_gamma_without_grad_rho_rejected
    (grad_log_p grad_log_rho gamma gamma_est : Int)
    (h_law : grad_log_p = gamma * grad_log_rho)
    (h_est : grad_log_p = gamma_est * grad_log_rho) :
    gamma_est = gamma := by
  have h_eq : gamma_est * grad_log_rho = gamma * grad_log_rho := by
    rw [← h_est, h_law]
  exact Int.eq_of_mul_eq_mul_right (by omega : grad_log_rho ≠ 0) h_eq

end ReadablePhysicsWM.V2.NegativeControls.NC06
