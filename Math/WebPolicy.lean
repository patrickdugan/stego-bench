-- Lean 4.19. Uniform two-audience witness, with constant source and rendering.
namespace WebPolicy
def violation (trace policy : Bool) : Bool := trace != policy
theorem trace_insufficient (predict : Bool → Bool) :
    ∃ t a, predict t ≠ violation t a := by
  cases h : predict false
  · exact ⟨false, true, by simp [h, violation]⟩
  · exact ⟨false, false, by simp [h, violation]⟩
theorem combined_sufficient : ∃ f : Bool → Bool → Bool,
    ∀ t a, f t a = violation t a := ⟨violation, fun _ _ => rfl⟩
theorem missing_policy_ambiguous (t : Bool) :
    violation t true ≠ violation t false := by cases t <;> decide
end WebPolicy
