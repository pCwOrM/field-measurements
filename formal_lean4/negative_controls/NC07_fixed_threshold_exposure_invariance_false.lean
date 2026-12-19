/-
  NC07_fixed_threshold_exposure_invariance_false.lean
  ===================================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Patch P6 biology fluorescence illumination invariance (`ProofCarryingDiscovery.lean`).
  Defective claim: A fixed dimensional intensity threshold `tau < x` is invariant
  under a 5x positive camera exposure gain shift (`tau < 5 * x`), matching the
  5.0x upper bound of the Broad JUMP-CP exposure-shift stress test.
  Expected kernel failure: `omega` (complete linear Presburger decision procedure)
  constructs a counterexample (`x = 1, tau = 2`, where `2 < 1` is False while
  `2 < 5` is True), proving fixed thresholds break whereas dimensionless Patch P6
  (`5 * tau < 5 * x`) holds identically.
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC07

theorem nc07_fixed_threshold_5x_gain_invariance_rejected
    (x tau : Int)
    (hx : 0 < x)
    (htau : 0 < tau) :
    (tau < x ↔ tau < 5 * x) := by
  omega

end ReadablePhysicsWM.V2.NegativeControls.NC07
