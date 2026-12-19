/-
  NC04_same_frame_noise_unbiased_false.lean
  =========================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Lag-1 cross-temporal noise shield (`NoiseRobustBudgets.lean`).
  Defective claim: Same-frame quadratic enstrophy with strictly positive additive
  noise floor `N1 > 0` (`Omega_clean + N1`) equals the clean enstrophy `Omega_clean`.
  Expected kernel failure: `omega` rejects, confirming same-frame dissipation cannot
  be certified unbiased when `N1 > 0`.
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC04

theorem nc04_same_frame_unbiased_rejected
    (Omega_clean N1 : Int)
    (hN1 : 0 < N1) :
    Omega_clean + N1 = Omega_clean := by
  omega

end ReadablePhysicsWM.V2.NegativeControls.NC04
