/-
Copyright 2026 Skyler Niedzielski.
Licensed under the Apache License, Version 2.0 (see LICENSE).
-/
module

public import Mathlib

/-!
# Challenge: Non-Vacuous End-to-End 2D Calderón Uniqueness from Weak `H¹(Q_L)` DtN Data

Five self-contained Mathlib-only theorems establishing end-to-end 2D Calderón global conductivity
uniqueness directly from non-vacuous Hilbert Sobolev weak `H¹(box2C L)` Dirichlet-to-Neumann (DtN)
pairings on the 2D square `(-L/2, L/2] × (-L/2, L/2] ⊂ ℂ` (zero `C²` Dirichlet solver assumptions,
zero black-box exterior Cauchy data assumptions):

1. `exists_unique_weakIsoDirichletLift2D`: unconditional Lax–Milgram weak `H¹(box2C L)` Dirichlet
   solvability for every continuous uniformly elliptic conductivity `0 < c_min ≤ γ ≤ C_max` and
   every trace `G ∈ H¹(box2C L)`.
2. `corner_trace_dirichlet_solvable_2D`: explicit weak `H¹(box2C L)` Dirichlet solvability on the
   corner trace `cornerSqTrace2D L` (which admits no globally `C²` Dirichlet solution on the square).
3. `liouville_2d_uniqueness`: 2D Liouville uniqueness (`q_{γ₁} = q_{γ₂} → γ₁ = γ₂`) for `C²`
   conductivities with `tsupport (γ_k - 1) ⊆ openBox2C L`.
4. `calderon_2d_end_to_end_dtn_H1`: global 2D Calderón uniqueness `γ₁ = γ₂` directly from weak
   `H¹(box2C L)` DtN equality `HasEqualWeakH1DtN2D L γ₁ γ₂` (via 2D mollification, Caccioppoli
   regularity, weak-to-exterior Cauchy data transfer, Bukhgeim 2D Schrödinger uniqueness, and 2D
   Liouville uniqueness).
5. `calderon_2d_nonvacuous_witness`: explicit smooth non-constant conductivity witness `γ` on
   `openBox2C 1` (`1 ≤ γ ≤ 3/2`, `γ 0 ≠ γ (1/2)`) satisfying `HasEqualWeakH1DtN2D 1 γ γ` and
   unique weak `H¹` Dirichlet solvability on `cornerSqTrace2D 1`.
-/

set_option autoImplicit false
@[expose] public section

noncomputable section
namespace Calderon2DEndToEndDtNChallenge
open MeasureTheory Metric Set
open scoped RealInnerProductSpace Laplacian

/-- Half-open 2D square `(-L/2, L/2] × (-L/2, L/2]` in `ℂ`. -/
def box2C (L : ℝ) : Set ℂ :=
  { z : ℂ | -L / 2 < z.re ∧ z.re ≤ L / 2 ∧ -L / 2 < z.im ∧ z.im ≤ L / 2 }

/-- Open 2D square `(-L/2, L/2) × (-L/2, L/2)` in `ℂ`. -/
def openBox2C (L : ℝ) : Set ℂ :=
  { z : ℂ | -L / 2 < z.re ∧ z.re < L / 2 ∧ -L / 2 < z.im ∧ z.im < L / 2 }

/-- Coordinate unit directions `1` and `I` in `ℂ`. -/
def dir2C : Fin 2 → ℂ := ![1, Complex.I]

/-- Real partial derivative `∂_x` (`j = 0`) or `∂_y` (`j = 1`) of `f : ℂ → ℝ`. -/
noncomputable def d2C (j : Fin 2) (f : ℂ → ℝ) (z : ℂ) : ℝ :=
  fderiv ℝ f z (dir2C j)

/-- Restricted Lebesgue measure on the 2D square `box2C L`. -/
noncomputable abbrev μBox2 (L : ℝ) : Measure ℂ :=
  volume.restrict (box2C L)

/-- Ambient `L²(box2C L; ℝ³)` Hilbert space carrying `(u, ∂_x u, ∂_y u)`. -/
noncomputable abbrev H1Ambient2 (L : ℝ) :=
  Lp (EuclideanSpace ℝ (Fin 3)) 2 (μBox2 L)

/-- Boundary vanishing on the four closed edges of `box2C L`. -/
def VanishesBoxBdry2 (L : ℝ) (φ : ℂ → ℝ) : Prop :=
  (∀ y ∈ Set.Icc (-L / 2) (L / 2), φ ⟨L / 2, y⟩ = 0 ∧ φ ⟨-L / 2, y⟩ = 0) ∧
  (∀ x ∈ Set.Icc (-L / 2) (L / 2), φ ⟨x, L / 2⟩ = 0 ∧ φ ⟨x, -L / 2⟩ = 0)

/-- Pointwise 2D jet `(u(z), ∂_x u(z), ∂_y u(z)) ∈ ℝ³`. -/
noncomputable def jet3 (u : ℂ → ℝ) (z : ℂ) : EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 ![u z, d2C 0 u z, d2C 1 u z]

/-- `U ∈ L²(box2C L; ℝ³)` represents the `H¹` jet `(u, ∂_x u, ∂_y u)` of `u : ℂ → ℝ`. -/
def IsH1Jet2D (L : ℝ) (u : ℂ → ℝ) (U : H1Ambient2 L) : Prop :=
  (U : ℂ → EuclideanSpace ℝ (Fin 3)) =ᵐ[μBox2 L] jet3 u

/-- Hilbert Sobolev space `H¹(box2C L)` via distributional integration by parts against all `C¹`
test functions vanishing on `∂(box2C L)`. -/
def H1Box2 (L : ℝ) : Set (H1Ambient2 L) :=
  { U : H1Ambient2 L |
    ∀ (φ : ℂ → ℝ), ContDiff ℝ 1 φ → VanishesBoxBdry2 L φ → ∀ j : Fin 2,
      ∫ z, ((U z : EuclideanSpace ℝ (Fin 3)) 0 * d2C j φ z +
            (U z : EuclideanSpace ℝ (Fin 3)) j.succ * φ z) ∂(μBox2 L) = 0 }

/-- Zero-trace Sobolev space `H¹₀(box2C L)`: the `H¹`-norm closure of `C²_c(openBox2C L)`. -/
def H10Box2 (L : ℝ) : Set (H1Ambient2 L) :=
  closure { U : H1Ambient2 L |
    ∃ (φ : ℂ → ℝ), ContDiff ℝ 2 φ ∧ HasCompactSupport φ ∧
      tsupport φ ⊆ openBox2C L ∧ IsH1Jet2D L φ U }

/-- Weak 2D isotropic energy bilinear form `∫_{box2C L} γ(z) (∂_x U ∂_x V + ∂_y U ∂_y V) dz`. -/
noncomputable def h1IsoBilin2 (L : ℝ) (γ : ℂ → ℝ) (U V : H1Ambient2 L) : ℝ :=
  ∫ z in box2C L, γ z *
    ((U z : EuclideanSpace ℝ (Fin 3)) 1 * (V z : EuclideanSpace ℝ (Fin 3)) 1 +
     (U z : EuclideanSpace ℝ (Fin 3)) 2 * (V z : EuclideanSpace ℝ (Fin 3)) 2)

/-- `U ∈ H¹(box2C L)` is weakly `γ`-harmonic: `∀ E ∈ H¹₀(box2C L), ∫ γ ∇U · ∇E = 0`. -/
def IsWeakH1IsoHarmonic2D (L : ℝ) (γ : ℂ → ℝ) (U : H1Ambient2 L) : Prop :=
  U ∈ H1Box2 L ∧ ∀ E ∈ H10Box2 L, h1IsoBilin2 L γ U E = 0

/-- **Non-vacuous weak conormal `H¹(box2C L)` 2D DtN equality (`Λ_{γ₁} = Λ_{γ₂}`):**
for every `C²` traces `g, h` with `H¹(box2C L)` jets `G, H`, the unique weak `γ₁`- and
`γ₂`-harmonic `H¹(box2C L)` Dirichlet lifts `U₁, U₂ ∈ G + H¹₀(box2C L)` satisfy
`∫ γ₁ ∇U₁ · ∇H = ∫ γ₂ ∇U₂ · ∇H`. -/
def HasEqualWeakH1DtN2D (L : ℝ) (γ₁ γ₂ : ℂ → ℝ) : Prop :=
  ∀ (g h : ℂ → ℝ), ContDiff ℝ 2 g → ContDiff ℝ 2 h →
    ∀ (G H U₁ U₂ : H1Ambient2 L), IsH1Jet2D L g G → IsH1Jet2D L h H →
      IsWeakH1IsoHarmonic2D L γ₁ U₁ → U₁ - G ∈ H10Box2 L →
      IsWeakH1IsoHarmonic2D L γ₂ U₂ → U₂ - G ∈ H10Box2 L →
      h1IsoBilin2 L γ₁ U₁ H = h1IsoBilin2 L γ₂ U₂ H

/-- Corner squared-distance trace `z ↦ (z.re - L/2)² + (z.im - L/2)²` on the 2D square. -/
noncomputable def cornerSqTrace2D (L : ℝ) (z : ℂ) : ℝ :=
  (z.re - L / 2) ^ 2 + (z.im - L / 2) ^ 2

/-- 2D Liouville Schrödinger potential `q_γ = -Δ(√γ) / √γ` (with Mathlib's `Δ`). -/
noncomputable def liouvillePot2D (γ : ℂ → ℝ) (z : ℂ) : ℝ :=
  -(Δ (fun w => Real.sqrt (γ w)) z) / Real.sqrt (γ z)

/-- **Unconditional 2D Weak `H¹(box2C L)` Dirichlet Solvability:**
for every `L > 0` and every continuous uniformly elliptic `0 < c_min ≤ γ ≤ C_max`, every
`G ∈ H¹(box2C L)` admits a unique weak `γ`-harmonic lift `U ∈ G + H¹₀(box2C L)`. -/
theorem exists_unique_weakIsoDirichletLift2D {L c_min C_max : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ∀ G ∈ H1Box2 L, ∃! U : H1Ambient2 L, IsWeakH1IsoHarmonic2D L γ U ∧ U - G ∈ H10Box2 L := by
  sorry

/-- **2D Corner-Trace Weak `H¹` Dirichlet Solvability:**
for every continuous uniformly elliptic `γ`, the corner squared-distance trace `cornerSqTrace2D L`
admits a unique weak `γ`-harmonic `H¹(box2C L)` Dirichlet lift. -/
theorem corner_trace_dirichlet_solvable_2D {L c_min C_max : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ∃ G : H1Ambient2 L, IsH1Jet2D L (cornerSqTrace2D L) G ∧
      ∃! U : H1Ambient2 L, IsWeakH1IsoHarmonic2D L γ U ∧ U - G ∈ H10Box2 L := by
  sorry

/-- **2D Liouville Uniqueness:**
equal 2D Liouville potentials `q_{γ₁} = q_{γ₂}` for `C²` uniformly elliptic conductivities with
`tsupport (γ_k - 1) ⊆ openBox2C L` imply `γ₁ = γ₂`. -/
theorem liouville_2d_uniqueness {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hq : liouvillePot2D γ₁ = liouvillePot2D γ₂) :
    γ₁ = γ₂ := by
  sorry

/-- **End-to-End 2D Calderón Global Conductivity Uniqueness from Weak `H¹(box2C L)` DtN:**
equal weak `H¹(box2C L)` conormal DtN pairings directly imply `γ₁ = γ₂` for `C²` uniformly
elliptic conductivities with `tsupport (γ_k - 1) ⊆ openBox2C L`. -/
theorem calderon_2d_end_to_end_dtn_H1 {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hdtn : HasEqualWeakH1DtN2D L γ₁ γ₂) :
    γ₁ = γ₂ := by
  sorry

/-- **Explicit 2D Non-Vacuity Witness:**
there exists a non-constant `C²` conductivity `γ` (`1 ≤ γ ≤ 3/2`, `γ 0 ≠ γ (1/2)`) with
`tsupport (γ - 1) ⊆ openBox2C 1` satisfying `HasEqualWeakH1DtN2D 1 γ γ` and admitting a unique
weak `γ`-harmonic `H¹(box2C 1)` Dirichlet solution on `cornerSqTrace2D 1`. -/
theorem calderon_2d_nonvacuous_witness :
    ∃ γ : ℂ → ℝ,
      ContDiff ℝ 2 γ ∧
      (∀ z, (1 : ℝ) ≤ γ z ∧ γ z ≤ 3 / 2) ∧
      tsupport (fun z => γ z - 1) ⊆ openBox2C 1 ∧
      γ 0 ≠ γ (1 / 2 : ℂ) ∧
      HasEqualWeakH1DtN2D 1 γ γ ∧
      ∃ G : H1Ambient2 1, IsH1Jet2D 1 (cornerSqTrace2D 1) G ∧
        ∃! U : H1Ambient2 1, IsWeakH1IsoHarmonic2D 1 γ U ∧ U - G ∈ H10Box2 1 := by
  sorry

end Calderon2DEndToEndDtNChallenge
end
