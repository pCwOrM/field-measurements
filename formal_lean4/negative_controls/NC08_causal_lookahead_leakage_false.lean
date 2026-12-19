/-
  NC08_causal_lookahead_leakage_false.lean
  ========================================
  NEGATIVE CONTROL (MUST BE REJECTED BY CORE LEAN 4.21.0 KERNEL).

  Target: Proof-Carrying Discovery causal window screen (`ProofCarryingDiscovery.lean`).
  Defective claim: A stencil reading future frame `t + 1` satisfies the causal
  non-lookahead invariant `read_time <= current_time` for all frames `t`.
  Expected kernel failure: `omega` rejects `t + 1 <= t`.
-/

namespace ReadablePhysicsWM.V2.NegativeControls.NC08

theorem nc08_future_frame_causality_rejected (t : Nat) :
    t + 1 ≤ t := by
  omega

end ReadablePhysicsWM.V2.NegativeControls.NC08
