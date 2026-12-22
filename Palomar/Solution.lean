/-
Copyright 2026 Skyler Niedzielski.
Licensed under the Apache License, Version 2.0 (see LICENSE).
-/
module

public import Mathlib
public import Calderon2DEndToEndDtN

/-!
# Solution: Non-Vacuous End-to-End 2D Calderón Uniqueness from Weak `H¹(Q_L)` DtN Data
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

section Bridge

private lemma inner_vec_ibpTestVec2 (v : EuclideanSpace ℝ (Fin 3))
    (φ : ℂ → ℝ) (j : Fin 2) (z : ℂ) :
    ⟪v, MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.ibpTestVec2 φ j z⟫ =
      v 0 * MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.d2C j φ z +
      v j.succ * φ z := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  have h1 : (1 : Fin 3) = Fin.succ 0 := rfl
  have h2 : (2 : Fin 3) = Fin.succ 1 := rfl
  simp only [star_trivial, dotProduct, Fin.sum_univ_three,
    MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.ibpTestVec2, WithLp.ofLp_toLp, h1, h2]
  fin_cases j <;> simp [Fin.succ] <;> ring

private lemma inner_ibpTestLp2_eq (L : ℝ)
    (U : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L)
    (φ : ℂ → ℝ) (hφ : ContDiff ℝ 1 φ) (j : Fin 2) :
    ⟪U, MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.ibpTestLp2 L φ hφ j⟫ =
      ∫ z, ((U z : EuclideanSpace ℝ (Fin 3)) 0 *
            MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.d2C j φ z +
            (U z : EuclideanSpace ℝ (Fin 3)) j.succ * φ z)
        ∂(MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.μBox2 L) := by
  rw [MeasureTheory.L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [(MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.memLp_two_μBox2_of_continuous L
    (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.continuous_ibpTestVec2 hφ j)).coeFn_toLp] with z hz
  dsimp only [MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.ibpTestLp2]
  rw [hz, inner_vec_ibpTestVec2]

private lemma mem_H1Box2_iff (L : ℝ) (U : H1Ambient2 L) :
    U ∈ H1Box2 L ↔ U ∈ MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L := by
  let U' : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L := U
  constructor
  · intro hU φ hφ hb j
    exact (inner_ibpTestLp2_eq L U' φ hφ j).trans (hU φ hφ hb j)
  · intro hU φ hφ hb j
    exact (inner_ibpTestLp2_eq L U' φ hφ j).symm.trans (hU φ hφ hb j)

private lemma isH1Jet2D_embH1Box2 {L : ℝ} (hL : 0 < L) {u : ℂ → ℝ} (hu : ContDiff ℝ 1 u) :
    IsH1Jet2D L u (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 L hL u hu).1 :=
  (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.memLp_two_μBox2_of_continuous L
    (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.continuous_jet3 hu)).coeFn_toLp

private lemma eq_embH1Box2_of_isH1Jet2D {L : ℝ} (hL : 0 < L) {u : ℂ → ℝ} (hu : ContDiff ℝ 1 u)
    {U : H1Ambient2 L} (hU : IsH1Jet2D L u U) :
    U = (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 L hL u hu).1 :=
  Lp.ext (hU.trans (isH1Jet2D_embH1Box2 hL hu).symm)

private lemma mem_closure_ext_H10Smooth2_iff {L : ℝ} (hL : 0 < L)
    (U : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L) :
    U ∈ closure (Subtype.val '' (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
        Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L))) ↔
      ∃ hU : U ∈ MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L,
        (⟨U, hU⟩ : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L) ∈
          MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Box2 L hL := by
  have hcl : closure (Subtype.val '' (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
        Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L))) =
      Subtype.val '' closure (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
        Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L)) := by
    apply Set.Subset.antisymm
    · have hclosed_img : IsClosed (Subtype.val '' closure
          (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
            Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L))) := by
        obtain ⟨t, ht_closed, ht_eq⟩ := isClosed_induced_iff.mp
          (isClosed_closure (s := (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
            Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L))))
        have himg_eq : Subtype.val '' closure
            (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
              Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L)) =
            t ∩ (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L :
              Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L)) := by
          rw [← ht_eq]
          ext x
          constructor
          · rintro ⟨⟨y, hy⟩, hyt, rfl⟩
            exact ⟨hyt, hy⟩
          · rintro ⟨hxt, hx⟩
            exact ⟨⟨x, hx⟩, hxt, rfl⟩
        rw [himg_eq]
        exact ht_closed.inter (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.isClosed_H1Box2 L)
      exact hclosed_img.closure_subset_iff.mpr (Set.image_mono subset_closure)
    · exact image_closure_subset_closure_image continuous_subtype_val
  rw [hcl]
  constructor
  · rintro ⟨⟨V, hV⟩, hmem, rfl⟩
    exact ⟨hV, hmem⟩
  · rintro ⟨hU, hmem⟩
    exact ⟨⟨U, hU⟩, hmem, rfl⟩

private lemma mem_H10Box2_iff {L : ℝ} (hL : 0 < L) (U : H1Ambient2 L) :
    U ∈ H10Box2 L ↔
      ∃ hU : U ∈ MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L,
        (⟨U, hU⟩ : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L) ∈
          MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Box2 L hL := by
  let U' : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L := U
  have hset : ({ V : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L |
        ∃ (φ : ℂ → ℝ), ContDiff ℝ 2 φ ∧ HasCompactSupport φ ∧
          tsupport φ ⊆ openBox2C L ∧ IsH1Jet2D L φ V }) =
      Subtype.val '' (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
        Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L)) := by
    ext V
    constructor
    · rintro ⟨φ, hφ, hcs, hsupp, hjet⟩
      exact ⟨MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 L hL φ
          (hφ.of_le (by norm_num)),
        ⟨φ, hφ, hcs, hsupp, rfl⟩,
        (eq_embH1Box2_of_isH1Jet2D hL (hφ.of_le (by norm_num)) hjet).symm⟩
    · rintro ⟨_, ⟨φ, hφ, hcs, hsupp, rfl⟩, rfl⟩
      exact ⟨φ, hφ, hcs, hsupp, isH1Jet2D_embH1Box2 hL (hφ.of_le (by norm_num))⟩
  have hcl_eq : closure ({ V : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L |
        ∃ (φ : ℂ → ℝ), ContDiff ℝ 2 φ ∧ HasCompactSupport φ ∧
          tsupport φ ⊆ openBox2C L ∧ IsH1Jet2D L φ V }) =
      closure (Subtype.val '' (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Smooth2 L hL :
        Set (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L))) :=
    congrArg closure hset
  have hiff : U' ∈ closure ({ V : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Ambient2 L |
        ∃ (φ : ℂ → ℝ), ContDiff ℝ 2 φ ∧ HasCompactSupport φ ∧
          tsupport φ ⊆ openBox2C L ∧ IsH1Jet2D L φ V }) ↔
      ∃ hU : U' ∈ MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L,
        (⟨U', hU⟩ : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L) ∈
          MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Box2 L hL := by
    rw [hcl_eq]
    exact mem_closure_ext_H10Smooth2_iff hL U'
  exact hiff

private lemma isWeakIsoHarmonic2D_iff {L : ℝ} (hL : 0 < L) (γ : ℂ → ℝ) (U : H1Ambient2 L) :
    IsWeakH1IsoHarmonic2D L γ U ↔
      ∃ hU : U ∈ MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L,
        ∀ e ∈ MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H10Box2 L hL,
          MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.h1IsoBilin2 L γ ⟨U, hU⟩ e = 0 := by
  constructor
  · rintro ⟨hU, hharm⟩
    refine ⟨(mem_H1Box2_iff L U).mp hU, fun e he => ?_⟩
    exact hharm e.1 ((mem_H10Box2_iff hL e.1).mpr ⟨e.2, he⟩)
  · rintro ⟨hU, hharm⟩
    refine ⟨(mem_H1Box2_iff L U).mpr hU, fun E hE => ?_⟩
    obtain ⟨hE1, hE0⟩ := (mem_H10Box2_iff hL E).mp hE
    exact hharm ⟨E, hE1⟩ hE0

private lemma hasEqualWeakH1DtN2D_toExt {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hdtn : HasEqualWeakH1DtN2D L γ₁ γ₂) :
    MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.HasEqualWeakH1DtN2D
      hL hc_min hγ₁_cont hγ₂_cont hbnd₁ hbnd₂ := by
  intro g h hg hh
  let G := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 L hL g (hg.of_le (by norm_num))
  let H := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 L hL h (hh.of_le (by norm_num))
  let U₁ := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D hL hc_min hγ₁_cont hbnd₁ G
  let U₂ := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D hL hc_min hγ₂_cont hbnd₂ G
  have hspec₁ := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D_spec hL hc_min hγ₁_cont hbnd₁ G
  have hspec₂ := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D_spec hL hc_min hγ₂_cont hbnd₂ G
  have hU₁ : IsWeakH1IsoHarmonic2D L γ₁ U₁.1 := (isWeakIsoHarmonic2D_iff hL γ₁ U₁.1).mpr ⟨U₁.2, hspec₁.2⟩
  have hU₂ : IsWeakH1IsoHarmonic2D L γ₂ U₂.1 := (isWeakIsoHarmonic2D_iff hL γ₂ U₂.1).mpr ⟨U₂.2, hspec₂.2⟩
  have hsub₁ : U₁.1 - G.1 ∈ H10Box2 L := (mem_H10Box2_iff hL _).mpr ⟨(U₁ - G).2, hspec₁.1⟩
  have hsub₂ : U₂.1 - G.1 ∈ H10Box2 L := (mem_H10Box2_iff hL _).mpr ⟨(U₂ - G).2, hspec₂.1⟩
  exact hdtn g h hg hh G.1 H.1 U₁.1 U₂.1
    (isH1Jet2D_embH1Box2 hL (hg.of_le (by norm_num)))
    (isH1Jet2D_embH1Box2 hL (hh.of_le (by norm_num)))
    hU₁ hsub₁ hU₂ hsub₂

end Bridge

theorem exists_unique_weakIsoDirichletLift2D {L c_min C_max : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ∀ G ∈ H1Box2 L, ∃! U : H1Ambient2 L, IsWeakH1IsoHarmonic2D L γ U ∧ U - G ∈ H10Box2 L := by
  intro G hG
  let g : MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.H1Box2 L :=
    ⟨G, (mem_H1Box2_iff L G).mp hG⟩
  let u := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g
  have hspec := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g
  refine ⟨u.1, ⟨(isWeakIsoHarmonic2D_iff hL γ u.1).mpr ⟨u.2, hspec.2⟩,
    (mem_H10Box2_iff hL _).mpr ⟨(u - g).2, hspec.1⟩⟩, ?_⟩
  rintro V ⟨hV_harm, hV_sub⟩
  obtain ⟨hV_mem, hV_h⟩ := (isWeakIsoHarmonic2D_iff hL γ V).mp hV_harm
  obtain ⟨_, hV_0⟩ := (mem_H10Box2_iff hL _).mp hV_sub
  exact congrArg Subtype.val
    (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.weakIsoDirichletLift2D_unique
      hL hc_min hγ_cont hbnd hV_0 hV_h)

theorem corner_trace_dirichlet_solvable_2D {L c_min C_max : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ∃ G : H1Ambient2 L, IsH1Jet2D L (cornerSqTrace2D L) G ∧
      ∃! U : H1Ambient2 L, IsWeakH1IsoHarmonic2D L γ U ∧ U - G ∈ H10Box2 L := by
  let G := MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 L hL
    (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.cornerSqTrace2D L)
    ((MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.contDiff_cornerSqTrace2D L).of_le (by norm_num))
  refine ⟨G.1, isH1Jet2D_embH1Box2 hL
    ((MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.contDiff_cornerSqTrace2D L).of_le (by norm_num)), ?_⟩
  exact exists_unique_weakIsoDirichletLift2D hL hc_min hγ_cont hbnd G.1 ((mem_H1Box2_iff L _).mpr G.2)

theorem liouville_2d_uniqueness {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hq : liouvillePot2D γ₁ = liouvillePot2D γ₂) :
    γ₁ = γ₂ :=
  MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.liouville_2d_uniqueness
    hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂ hsupp₁ hsupp₂ hq

theorem calderon_2d_end_to_end_dtn_H1 {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hdtn : HasEqualWeakH1DtN2D L γ₁ γ₂) :
    γ₁ = γ₂ :=
  MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.calderon_2d_end_to_end_dtn_H1
    hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂ hsupp₁ hsupp₂
    (hasEqualWeakH1DtN2D_toExt hL hc_min hγ₁.continuous hγ₂.continuous hbnd₁ hbnd₂ hdtn)

theorem calderon_2d_nonvacuous_witness :
    ∃ γ : ℂ → ℝ,
      ContDiff ℝ 2 γ ∧
      (∀ z, (1 : ℝ) ≤ γ z ∧ γ z ≤ 3 / 2) ∧
      tsupport (fun z => γ z - 1) ⊆ openBox2C 1 ∧
      γ 0 ≠ γ (1 / 2 : ℂ) ∧
      HasEqualWeakH1DtN2D 1 γ γ ∧
      ∃ G : H1Ambient2 1, IsH1Jet2D 1 (cornerSqTrace2D 1) G ∧
        ∃! U : H1Ambient2 1, IsWeakH1IsoHarmonic2D 1 γ U ∧ U - G ∈ H10Box2 1 := by
  obtain ⟨γ, hγ, hbnd, hsupp, hne, _, _⟩ :=
    MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.calderon_2d_nonvacuous_witness
  refine ⟨γ, hγ, hbnd, hsupp, hne, ?_,
    corner_trace_dirichlet_solvable_2D zero_lt_one zero_lt_one hγ.continuous hbnd⟩
  intro g h hg _ G _ U₁ U₂ hG _ hU₁ hsub₁ hU₂ hsub₂
  have hG_eq := eq_embH1Box2_of_isH1Jet2D zero_lt_one (hg.of_le (by norm_num)) hG
  have hG_mem : G ∈ H1Box2 1 := by
    rw [hG_eq]
    exact (mem_H1Box2_iff 1 _).mpr
      (MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN.embH1Box2 1 zero_lt_one g
        (hg.of_le (by norm_num))).2
  obtain ⟨_, _, huniq⟩ := exists_unique_weakIsoDirichletLift2D zero_lt_one zero_lt_one
    hγ.continuous hbnd G hG_mem
  have h12 : U₁ = U₂ := (huniq U₁ ⟨hU₁, hsub₁⟩).trans (huniq U₂ ⟨hU₂, hsub₂⟩).symm
  rw [h12]

end Calderon2DEndToEndDtNChallenge
end
