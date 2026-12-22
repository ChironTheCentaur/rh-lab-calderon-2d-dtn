/-
Copyright 2026 Skyler Niedzielski.
Licensed under the Apache License, Version 2.0 (see LICENSE).
-/
module

public import Mathlib.Analysis.Calculus.ContDiff.Convolution
public import Mathlib.Analysis.Normed.Module.WeakDual
public import Mathlib.MeasureTheory.Measure.Lebesgue.Complex
public import MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D
public import MathlibExt.Analysis.Scattering.BukhgeimBoundedUniqueness2D

/-!
# End-to-End 2D Calderón Uniqueness Directly from Non-Vacuous Weak `H¹` DtN Data (AH59)

Proves genuine global 2D Calderón uniqueness for `C²` isotropic conductivities `γ₁, γ₂ : ℂ → ℝ`
(`c_min ≤ γ_k ≤ C_max`, `tsupport (γ_k - 1) ⊆ openBox2C L`) **directly** from equality of the
non-vacuous Hilbert Sobolev `H¹(box2C L)` weak conormal Dirichlet-to-Neumann pairing
`HasEqualWeakH1DtN2D` on `C²` boundary traces — with **zero** `ExteriorDataSubset` assumption,
**zero** `C²` Dirichlet solver assumption, and **zero** assumed `H¹` regularity on Bukhgeim's
`L²(disc L)` distributional Schrödinger solutions.

## Architecture
1. **Section 1 (Concrete 2D Hilbert Sobolev Spaces `H¹(box2C L)`, `H¹₀(box2C L)` & Weak DtN):**
   - `box2C L`, `openBox2C L`, `closedBox2C L ⊆ Metric.closedBall 0 (3 * L / 4) ⊂ disc L`,
     `μBox2 L := volume.restrict (box2C L)`, and `H1Ambient2 L := Lp (EuclideanSpace ℝ (Fin 3)) 2`.
   - `H1Box2 L` (weak `H¹` space tested against `C¹` functions vanishing on `∂(box2C L)`),
     `embH1Box2`, `h1MulSmooth2` (smooth multiplier on `H¹`), and `H10Box2 L hL` (closure of
     `C²_c(openBox2C L)`).
   - 1D FTC Poincaré inequality `h10_poincare_ineq_2D`, proved Lax–Milgram weak Dirichlet solver
     `weakIsoDirichletLift2D` via `hilbert_lax_milgram_exists_unique`, weak conormal DtN pairing
     `weakIsoDtNPairing2D`, `HasEqualWeakH1DtN2D`, and corner-trace non-vacuity witness
     `corner_trace_dirichlet_solvable_2D`.
2. **Section 2 (Interior `L² → H¹` Regularity via Mollification, Caccioppoli & Banach–Alaoglu):**
   - `laplacian_mollify`: exact pointwise `Δ (mollify ε hε g) z = ∫ y, Δ (moll ε hε) (z - y) * g y`
     for `g ∈ L²(ℂ)`.
   - `caccioppoli_2D`: uniform `H¹(box2C L)` gradient energy bound for `C²` solutions of
     `Δ w = -g` on `closedBall 0 (7 * L / 8)` via `ContDiffBump` and integration by parts on `ℂ`.
   - `isWeakSol_mem_H1Box2_with_smooth_cluster`: proves every `L²(disc L)` distributional solution
     `u` of `(Δ + q) u = 0` (for bounded real-valued `q`) restricts on `box2C L` to genuine
     `H¹(box2C L)` elements `U_re, U_im` arising as weak-* cluster points
     (`WeakDual.isCompact_closedBall`) of smooth `C²` mollifications.
3. **Section 3 (Exact `H¹` Liouville Gluing: `HasEqualWeakH1DtN2D → ExteriorDataSubset`):**
   - Exact `H¹` Liouville identity relating `h1IsoBilin2 L γ (h1MulSmooth2 s⁻¹ U) (embH1Box2 ψ)` to
     distributional `(Δ + q) U` using `ContDiff ℝ 2 γ` alone.
   - `hasEqualWeakH1DtN2D_implies_exteriorDataSubset`: glues the weak `γ₂`-harmonic Dirichlet lift
     inside `box2C L` to `u₁` outside `closedBox2C L` to construct `v` satisfying
     `IsWeakSol L q₂ v` on the full disc `disc L` and `v = u₁` off `closedBox2C L`.
4. **Section 4 (End-to-End 2D Calderón Uniqueness, Non-Constant Witness & Capstone):**
   - `liouville_2d_uniqueness`: `q₁ = q₂ → γ₁ = γ₂` for `C²` conductivities equal to `1` outside
     `openBox2C L`.
   - `calderon_2d_end_to_end_dtn_H1`: combines Sections 1–3 with
     `BukhgeimBoundedUniqueness2D.ae_eq_of_exteriorDataSubset_of_bounded` to prove `γ₁ = γ₂`
     directly from `HasEqualWeakH1DtN2D`.
   - `calderon_2d_nonvacuous_witness` & `calderon_2d_end_to_end_dtn_capstone`.
-/

set_option autoImplicit false

@[expose] public section

namespace MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN

open MeasureTheory Filter Topology Set Real
open scoped BigOperators RealInnerProductSpace ENNReal NNReal Laplacian Convolution
open MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D (hilbert_lax_milgram_exists_unique)
open MathlibExt.Analysis.Scattering.BukhgeimCauchyTransform2D
open MathlibExt.Analysis.Scattering.BukhgeimCGOWeakPDE2D
open MathlibExt.Analysis.Scattering.BukhgeimUniqueness2D
open MathlibExt.Analysis.Scattering.BukhgeimCauchyData2D
open MathlibExt.Analysis.Scattering.BukhgeimBoundedUniqueness2D

/-! ## Section 1: Concrete 2D Hilbert Sobolev Space `H¹(box2C L)`, `H¹₀(box2C L)` & Weak DtN -/

section BoxSobolev2D

/-- Half-open 2D square `(-L/2, L/2] × (-L/2, L/2]` in `ℂ`. -/
def box2C (L : ℝ) : Set ℂ :=
  { z : ℂ | -L / 2 < z.re ∧ z.re ≤ L / 2 ∧ -L / 2 < z.im ∧ z.im ≤ L / 2 }

/-- Open 2D square `(-L/2, L/2) × (-L/2, L/2)` in `ℂ`. -/
def openBox2C (L : ℝ) : Set ℂ :=
  { z : ℂ | -L / 2 < z.re ∧ z.re < L / 2 ∧ -L / 2 < z.im ∧ z.im < L / 2 }

/-- Closed 2D square `[-L/2, L/2] × [-L/2, L/2]` in `ℂ`. -/
def closedBox2C (L : ℝ) : Set ℂ :=
  { z : ℂ | -L / 2 ≤ z.re ∧ z.re ≤ L / 2 ∧ -L / 2 ≤ z.im ∧ z.im ≤ L / 2 }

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

lemma box2C_eq_preimage (L : ℝ) :
    box2C L = Complex.measurableEquivRealProd ⁻¹'
      (Set.Ioc (-L / 2) (L / 2) ×ˢ Set.Ioc (-L / 2) (L / 2)) := by
  ext z; simp [box2C, Complex.measurableEquivRealProd_apply, and_assoc]

lemma openBox2C_eq_preimage (L : ℝ) :
    openBox2C L = Complex.measurableEquivRealProd ⁻¹'
      (Set.Ioo (-L / 2) (L / 2) ×ˢ Set.Ioo (-L / 2) (L / 2)) := by
  ext z; simp [openBox2C, Complex.measurableEquivRealProd_apply, and_assoc]

lemma closedBox2C_eq_preimage (L : ℝ) :
    closedBox2C L = Complex.measurableEquivRealProd ⁻¹'
      (Set.Icc (-L / 2) (L / 2) ×ˢ Set.Icc (-L / 2) (L / 2)) := by
  ext z
  simp only [closedBox2C, Set.mem_preimage, Set.mem_prod, Set.mem_Icc,
    Complex.measurableEquivRealProd_apply, Set.mem_ofPred_eq]
  tauto

lemma measurableSet_box2C (L : ℝ) : MeasurableSet (box2C L) := by
  rw [box2C_eq_preimage]
  exact (measurableSet_Ioc.prod measurableSet_Ioc).preimage
    Complex.measurableEquivRealProd.measurable

lemma isOpen_openBox2C (L : ℝ) : IsOpen (openBox2C L) := by
  have h : openBox2C L =
      (fun z : ℂ => z.re) ⁻¹' Set.Ioo (-L / 2) (L / 2) ∩
      (fun z : ℂ => z.im) ⁻¹' Set.Ioo (-L / 2) (L / 2) := by
    ext z; simp [openBox2C, and_assoc]
  rw [h]
  exact (isOpen_Ioo.preimage Complex.continuous_re).inter
    (isOpen_Ioo.preimage Complex.continuous_im)

lemma isCompact_closedBox2C (L : ℝ) : IsCompact (closedBox2C L) := by
  have h : closedBox2C L = Complex.equivRealProdCLM.symm ''
      (Set.Icc (-L / 2) (L / 2) ×ˢ Set.Icc (-L / 2) (L / 2)) := by
    ext z; constructor
    · intro hz
      refine ⟨(z.re, z.im), ⟨⟨hz.1, hz.2.1⟩, ⟨hz.2.2.1, hz.2.2.2⟩⟩, ?_⟩
      apply Complex.ext <;> simp
    · rintro ⟨⟨x, y⟩, ⟨⟨hx1, hx2⟩, ⟨hy1, hy2⟩⟩, rfl⟩
      exact ⟨hx1, hx2, hy1, hy2⟩
  rw [h]
  exact (isCompact_Icc.prod isCompact_Icc).image Complex.equivRealProdCLM.symm.continuous

lemma openBox2C_subset_box2C (L : ℝ) : openBox2C L ⊆ box2C L := fun _ hz =>
  ⟨hz.1, hz.2.1.le, hz.2.2.1, hz.2.2.2.le⟩

lemma box2C_subset_closedBox2C (L : ℝ) : box2C L ⊆ closedBox2C L := fun _ hz =>
  ⟨hz.1.le, hz.2.1, hz.2.2.1.le, hz.2.2.2⟩

lemma closedBox2C_subset_closedBall_three_fourths {L : ℝ} (hL : 0 < L) :
    closedBox2C L ⊆ Metric.closedBall (0 : ℂ) (3 * L / 4) := fun z hz => by
  rw [Metric.mem_closedBall, dist_zero_right]
  have hre : |z.re| ≤ L / 2 := abs_le.mpr ⟨by linarith [hz.1], hz.2.1⟩
  have him : |z.im| ≤ L / 2 := abs_le.mpr ⟨by linarith [hz.2.2.1], hz.2.2.2⟩
  have hsq : ‖z‖ ^ 2 ≤ (3 * L / 4) ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    have hr2 : z.re * z.re ≤ (L / 2) ^ 2 := by
      have := (sq_le_sq₀ (abs_nonneg z.re) (by linarith : (0 : ℝ) ≤ L / 2)).mpr hre
      rw [sq_abs] at this; nlinarith
    have hi2 : z.im * z.im ≤ (L / 2) ^ 2 := by
      have := (sq_le_sq₀ (abs_nonneg z.im) (by linarith : (0 : ℝ) ≤ L / 2)).mpr him
      rw [sq_abs] at this; nlinarith
    nlinarith
  exact (sq_le_sq₀ (norm_nonneg z) (by positivity)).mp hsq

lemma closedBox2C_subset_disc {L : ℝ} (hL : 0 < L) : closedBox2C L ⊆ disc L :=
  (closedBox2C_subset_closedBall_three_fourths hL).trans
    (Metric.closedBall_subset_ball (by linarith))

lemma box2C_subset_disc {L : ℝ} (hL : 0 < L) : box2C L ⊆ disc L :=
  (box2C_subset_closedBox2C L).trans (closedBox2C_subset_disc hL)

lemma volume_box2C_diff_openBox2C (L : ℝ) :
    volume (box2C L \ openBox2C L) = 0 := by
  have hsub : box2C L \ openBox2C L ⊆
      Complex.measurableEquivRealProd ⁻¹'
        (({L / 2} ×ˢ (Set.univ : Set ℝ)) ∪ ((Set.univ : Set ℝ) ×ˢ {L / 2})) := by
    intro z ⟨hzb, hzo⟩
    change (z.re = L / 2 ∧ True) ∨ (True ∧ z.im = L / 2)
    by_contra h
    exact hzo ⟨hzb.1, lt_of_le_of_ne hzb.2.1 fun hre => h (Or.inl ⟨hre, trivial⟩),
      hzb.2.2.1, lt_of_le_of_ne hzb.2.2.2 fun him => h (Or.inr ⟨trivial, him⟩)⟩
  refine measure_mono_null hsub ?_
  rw [Complex.volume_preserving_equiv_real_prod.measure_preimage
    (((measurableSet_singleton _).prod MeasurableSet.univ).union
      (MeasurableSet.univ.prod (measurableSet_singleton _))).nullMeasurableSet]
  refine measure_union_null ?_ ?_
  · rw [Measure.volume_eq_prod, Measure.prod_prod, Real.volume_singleton, zero_mul]
  · rw [Measure.volume_eq_prod, Measure.prod_prod, Real.volume_singleton, mul_zero]

lemma restrict_openBox2C_eq_μBox2 (L : ℝ) :
    volume.restrict (openBox2C L) = μBox2 L := by
  refine Measure.restrict_congr_set ?_
  rw [ae_eq_set]
  refine ⟨measure_mono_null (Set.sdiff_eq_empty.mpr (openBox2C_subset_box2C L) ▸ subset_rfl)
    measure_empty, volume_box2C_diff_openBox2C L⟩

instance isFiniteMeasure_μBox2 (L : ℝ) : IsFiniteMeasure (μBox2 L) := by
  refine ⟨?_⟩
  rw [Measure.restrict_apply_univ]
  exact lt_of_le_of_lt (measure_mono (box2C_subset_closedBox2C L))
    (isCompact_closedBox2C L).measure_lt_top

/-- Any continuous function `ℂ → E` belongs to `L²(μBox2 L)`. -/
theorem memLp_two_μBox2_of_continuous {E : Type*} [NormedAddCommGroup E] (L : ℝ)
    {f : ℂ → E} (hf : Continuous f) : MemLp f 2 (μBox2 L) := by
  obtain ⟨C, hC⟩ := (isCompact_closedBox2C L).exists_bound_of_continuousOn hf.continuousOn
  refine MemLp.of_bound hf.aestronglyMeasurable C ?_
  rw [ae_restrict_iff' (measurableSet_box2C L)]
  exact Eventually.of_forall fun z hz => hC z (box2C_subset_closedBox2C L hz)

/-- Fubini on `box2C L`: integral in `x` outer, `y` inner. -/
lemma integral_box2C_eq_iterated_xy {L : ℝ} (hL : 0 < L) {f : ℂ → ℝ} (hf : Continuous f) :
    ∫ z in box2C L, f z =
      ∫ x in (-L / 2)..(L / 2), ∫ y in (-L / 2)..(L / 2), f ⟨x, y⟩ := by
  have hmp := Complex.volume_preserving_equiv_real_prod.symm
  have himg : box2C L = Complex.measurableEquivRealProd.symm ''
      (Set.Ioc (-L / 2) (L / 2) ×ˢ Set.Ioc (-L / 2) (L / 2)) := by
    rw [box2C_eq_preimage]; exact (Complex.measurableEquivRealProd.image_symm_eq_preimage _).symm
  rw [himg, hmp.setIntegral_image_emb Complex.measurableEquivRealProd.symm.measurableEmbedding]
  have hint : IntegrableOn (fun p : ℝ × ℝ => f (Complex.measurableEquivRealProd.symm p))
      (Set.Ioc (-L / 2) (L / 2) ×ˢ Set.Ioc (-L / 2) (L / 2)) (volume.prod volume) := by
    have hc : Continuous (fun p : ℝ × ℝ => f (Complex.measurableEquivRealProd.symm p)) :=
      hf.comp Complex.equivRealProdCLM.symm.continuous
    exact (hc.continuousOn.integrableOn_compact
      (isCompact_Icc.prod isCompact_Icc)).mono_set
      (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self)
  rw [Measure.volume_eq_prod, setIntegral_prod _ hint]
  simp only [Complex.measurableEquivRealProd_symm_apply]
  have hle : -L / 2 ≤ L / 2 := by linarith
  simp_rw [← intervalIntegral.integral_of_le hle]

/-- Fubini on `box2C L`: integral in `y` outer, `x` inner. -/
lemma integral_box2C_eq_iterated_yx {L : ℝ} (hL : 0 < L) {f : ℂ → ℝ} (hf : Continuous f) :
    ∫ z in box2C L, f z =
      ∫ y in (-L / 2)..(L / 2), ∫ x in (-L / 2)..(L / 2), f ⟨x, y⟩ := by
  have hmp := Complex.volume_preserving_equiv_real_prod.symm
  have himg : box2C L = Complex.measurableEquivRealProd.symm ''
      (Set.Ioc (-L / 2) (L / 2) ×ˢ Set.Ioc (-L / 2) (L / 2)) := by
    rw [box2C_eq_preimage]; exact (Complex.measurableEquivRealProd.image_symm_eq_preimage _).symm
  rw [himg, hmp.setIntegral_image_emb Complex.measurableEquivRealProd.symm.measurableEmbedding]
  have hint : Integrable (fun p : ℝ × ℝ => f (Complex.measurableEquivRealProd.symm p))
      ((volume.restrict (Set.Ioc (-L / 2) (L / 2))).prod
        (volume.restrict (Set.Ioc (-L / 2) (L / 2)))) := by
    rw [Measure.prod_restrict]
    have hc : Continuous (fun p : ℝ × ℝ => f (Complex.measurableEquivRealProd.symm p)) :=
      hf.comp Complex.equivRealProdCLM.symm.continuous
    exact (hc.continuousOn.integrableOn_compact
      (isCompact_Icc.prod isCompact_Icc)).mono_set
      (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self)
  rw [Measure.volume_eq_prod, ← Measure.prod_restrict, integral_prod_symm _ hint]
  simp only [Complex.measurableEquivRealProd_symm_apply]
  have hle : -L / 2 ≤ L / 2 := by linarith
  simp_rw [← intervalIntegral.integral_of_le hle]

lemma hasDerivAt_mk_re {f : ℂ → ℝ} {x y : ℝ} (hf : DifferentiableAt ℝ f ⟨x, y⟩) :
    HasDerivAt (fun t : ℝ => f ⟨t, y⟩) (d2C 0 f ⟨x, y⟩) x := by
  have hline : HasDerivAt (fun t : ℝ => (⟨t, y⟩ : ℂ)) (1 : ℂ) x := by
    have heq : (fun t : ℝ => (⟨t, y⟩ : ℂ)) = fun t : ℝ => (t : ℂ) + (y : ℂ) * Complex.I := by
      funext t; apply Complex.ext <;> simp
    rw [heq]
    simpa using (hasDerivAt_id x).ofReal_comp.add_const ((y : ℂ) * Complex.I)
  exact hf.hasFDerivAt.comp_hasDerivAt x hline

lemma hasDerivAt_mk_im {f : ℂ → ℝ} {x y : ℝ} (hf : DifferentiableAt ℝ f ⟨x, y⟩) :
    HasDerivAt (fun t : ℝ => f ⟨x, t⟩) (d2C 1 f ⟨x, y⟩) y := by
  have hline : HasDerivAt (fun t : ℝ => (⟨x, t⟩ : ℂ)) Complex.I y := by
    have heq : (fun t : ℝ => (⟨x, t⟩ : ℂ)) = fun t : ℝ => (x : ℂ) + (t : ℂ) * Complex.I := by
      funext t; apply Complex.ext <;> simp
    rw [heq]
    simpa using ((hasDerivAt_id y).ofReal_comp.mul_const Complex.I).const_add (x : ℂ)
  exact hf.hasFDerivAt.comp_hasDerivAt y hline

lemma continuous_d2C {f : ℂ → ℝ} (hf : ContDiff ℝ 1 f) (j : Fin 2) :
    Continuous (d2C j f) :=
  (ContinuousLinearMap.apply ℝ ℝ (dir2C j)).continuous.comp (hf.continuous_fderiv one_ne_zero)

lemma contDiff_d2C {n : ℕ} {f : ℂ → ℝ} (hf : ContDiff ℝ (n + 1 : ℕ) f) (j : Fin 2) :
    ContDiff ℝ (n : ℕ) (d2C j f) := by
  have hfd : ContDiff ℝ (n : ℕ) (fderiv ℝ f) := (contDiff_succ_iff_fderiv.mp hf).2.2
  exact hfd.clm_apply contDiff_const

lemma d2C_add {f g : ℂ → ℝ} {z : ℂ} (hf : DifferentiableAt ℝ f z) (hg : DifferentiableAt ℝ g z)
    (j : Fin 2) : d2C j (fun w => f w + g w) z = d2C j f z + d2C j g z := by
  unfold d2C
  rw [fderiv_fun_add hf hg, add_apply]

lemma d2C_sub {f g : ℂ → ℝ} {z : ℂ} (hf : DifferentiableAt ℝ f z) (hg : DifferentiableAt ℝ g z)
    (j : Fin 2) : d2C j (fun w => f w - g w) z = d2C j f z - d2C j g z := by
  unfold d2C
  rw [fderiv_fun_sub hf hg, sub_apply]

lemma d2C_const_mul (c : ℝ) {f : ℂ → ℝ} {z : ℂ} (hf : DifferentiableAt ℝ f z) (j : Fin 2) :
    d2C j (fun w => c * f w) z = c * d2C j f z := by
  unfold d2C
  rw [fderiv_const_mul hf, smul_apply, smul_eq_mul]

lemma d2C_mul {f g : ℂ → ℝ} {z : ℂ} (hf : DifferentiableAt ℝ f z) (hg : DifferentiableAt ℝ g z)
    (j : Fin 2) : d2C j (fun w => f w * g w) z = f z * d2C j g z + d2C j f z * g z := by
  unfold d2C
  rw [fderiv_fun_mul hf hg]
  simp only [add_apply, smul_apply, smul_eq_mul]
  ring

lemma d2C_eq_zero_of_notMem_tsupport {f : ℂ → ℝ} {z : ℂ} (hz : z ∉ tsupport f) (j : Fin 2) :
    d2C j f z = 0 := by
  have h : fderiv ℝ f z = 0 :=
    image_eq_zero_of_notMem_tsupport fun h => hz (tsupport_fderiv_subset ℝ h)
  simp [d2C, h]

lemma tsupport_d2C_subset (f : ℂ → ℝ) (j : Fin 2) : tsupport (d2C j f) ⊆ tsupport f :=
  closure_minimal (fun z hz => by
    by_contra h; exact hz (d2C_eq_zero_of_notMem_tsupport h j)) (isClosed_tsupport f)

lemma laplacian_real_eq_sum_d2C {f : ℂ → ℝ} (hf : ContDiff ℝ 2 f) (z : ℂ) :
    Δ f z = d2C 0 (d2C 0 f) z + d2C 1 (d2C 1 f) z := by
  have h1 : ∀ j : Fin 2, d2C j (d2C j f) z = iteratedFDeriv ℝ 2 f z ![dir2C j, dir2C j] := by
    intro j
    have hd : DifferentiableAt ℝ (fderiv ℝ f) z :=
      (hf.fderiv_right (m := 1) le_rfl).differentiable one_ne_zero z
    have hcomp : HasFDerivAt (d2C j f)
        ((ContinuousLinearMap.apply ℝ ℝ (dir2C j)).comp (fderiv ℝ (fderiv ℝ f) z)) z :=
      (ContinuousLinearMap.apply ℝ ℝ (dir2C j)).hasFDerivAt.comp z hd.hasFDerivAt
    rw [d2C, hcomp.fderiv, ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply,
      iteratedFDeriv_two_apply]
    simp
  rw [InnerProductSpace.laplacian_eq_iteratedFDeriv_complexPlane, h1 0, h1 1]
  rfl

lemma vanishesBoxBdry2_of_tsupport_subset {L : ℝ} {φ : ℂ → ℝ} (hs : tsupport φ ⊆ openBox2C L) :
    VanishesBoxBdry2 L φ := by
  constructor
  · intro y _
    exact ⟨image_eq_zero_of_notMem_tsupport fun h => (lt_irrefl (L / 2)) (hs h).2.1,
      image_eq_zero_of_notMem_tsupport fun h => (lt_irrefl (-L / 2)) (hs h).1⟩
  · intro x _
    exact ⟨image_eq_zero_of_notMem_tsupport fun h => (lt_irrefl (L / 2)) (hs h).2.2.2,
      image_eq_zero_of_notMem_tsupport fun h => (lt_irrefl (-L / 2)) (hs h).2.2.1⟩

lemma vanishesBoxBdry2_mul_left {L : ℝ} (a : ℂ → ℝ) {φ : ℂ → ℝ} (hφ : VanishesBoxBdry2 L φ) :
    VanishesBoxBdry2 L (fun z => a z * φ z) :=
  ⟨fun y hy => ⟨by dsimp only; rw [(hφ.1 y hy).1, mul_zero],
    by dsimp only; rw [(hφ.1 y hy).2, mul_zero]⟩,
   fun x hx => ⟨by dsimp only; rw [(hφ.2 x hx).1, mul_zero],
    by dsimp only; rw [(hφ.2 x hx).2, mul_zero]⟩⟩

/-- Pointwise 2D jet `(u(z), ∂_x u(z), ∂_y u(z)) ∈ ℝ³`. -/
noncomputable def jet3 (u : ℂ → ℝ) (z : ℂ) : EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 ![u z, d2C 0 u z, d2C 1 u z]

/-- Pointwise 2D IBP test vector `(∂_j φ(z), φ(z) e_j) ∈ ℝ³`. -/
noncomputable def ibpTestVec2 (φ : ℂ → ℝ) (j : Fin 2) (z : ℂ) : EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 (fun k : Fin 3 =>
    if k = 0 then d2C j φ z else if k = j.succ then φ z else 0)

lemma continuous_jet3 {u : ℂ → ℝ} (hu : ContDiff ℝ 1 u) : Continuous (jet3 u) := by
  unfold jet3
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
  fin_cases k
  · exact hu.continuous
  · exact continuous_d2C hu 0
  · exact continuous_d2C hu 1

lemma continuous_ibpTestVec2 {φ : ℂ → ℝ} (hφ : ContDiff ℝ 1 φ) (j : Fin 2) :
    Continuous (ibpTestVec2 φ j) := by
  unfold ibpTestVec2
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
  by_cases hk0 : k = 0
  · simp [hk0, continuous_d2C hφ j]
  · by_cases hkj : k = j.succ
    · simp [hkj, hφ.continuous]
    · simp [hk0, hkj, continuous_const]

/-- `L²(box2C L; ℝ³)` element representing the 2D IBP test vector. -/
noncomputable def ibpTestLp2 (L : ℝ) (φ : ℂ → ℝ) (hφ : ContDiff ℝ 1 φ) (j : Fin 2) :
    H1Ambient2 L :=
  (memLp_two_μBox2_of_continuous L (continuous_ibpTestVec2 hφ j)).toLp (ibpTestVec2 φ j)

/-- Concrete Hilbert Sobolev space `H¹(box2C L)` on the 2D square `box2C L ⊂ ℂ`:
the submodule of `L²(box2C L; ℝ³)` tuples `(u, g₀, g₁)` satisfying the weak distributional
gradient identity `∫_{box2C L} (u ∂_j φ + g_j φ) = 0` for every `C¹` test `φ` vanishing on
`∂(box2C L)` and `j ∈ {0, 1}`. -/
def H1Box2 (L : ℝ) : Submodule ℝ (H1Ambient2 L) where
  carrier := { U : H1Ambient2 L |
    ∀ (φ : ℂ → ℝ) (hφ : ContDiff ℝ 1 φ), VanishesBoxBdry2 L φ → ∀ j : Fin 2,
      ⟪U, ibpTestLp2 L φ hφ j⟫ = 0 }
  add_mem' {U V} hU hV φ hφ hb j := by
    rw [inner_add_left, hU φ hφ hb j, hV φ hφ hb j, add_zero]
  zero_mem' φ hφ hb j := by simp
  smul_mem' c {U} hU φ hφ hb j := by
    rw [inner_smul_left, hU φ hφ hb j, mul_zero]

theorem isClosed_H1Box2 (L : ℝ) : IsClosed (H1Box2 L : Set (H1Ambient2 L)) := by
  have hset : (H1Box2 L : Set (H1Ambient2 L)) =
      ⋂ (φ : ℂ → ℝ) (hφ : ContDiff ℝ 1 φ) (_ : VanishesBoxBdry2 L φ) (j : Fin 2),
        { U : H1Ambient2 L | ⟪U, ibpTestLp2 L φ hφ j⟫ = 0 } := by
    ext U; simp [H1Box2]
  rw [hset]
  refine isClosed_iInter fun φ => isClosed_iInter fun hφ => isClosed_iInter fun _ =>
    isClosed_iInter fun j => isClosed_eq (continuous_id.inner continuous_const) continuous_const

instance completeSpace_H1Box2 (L : ℝ) : CompleteSpace (H1Box2 L) :=
  (isClosed_H1Box2 L).completeSpace_coe

lemma inner_jet3_ibpTestVec2 (u φ : ℂ → ℝ) (j : Fin 2) (z : ℂ) :
    ⟪jet3 u z, ibpTestVec2 φ j z⟫ = u z * d2C j φ z + d2C j u z * φ z := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial, dotProduct, Fin.sum_univ_three, jet3, ibpTestVec2, WithLp.ofLp_toLp]
  fin_cases j <;> simp [Fin.succ] <;> ring

lemma inner_vec_ibpTestVec2 (v : EuclideanSpace ℝ (Fin 3)) (φ : ℂ → ℝ) (j : Fin 2) (z : ℂ) :
    ⟪v, ibpTestVec2 φ j z⟫ = v 0 * d2C j φ z + v j.succ * φ z := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial, dotProduct, Fin.sum_univ_three, ibpTestVec2, WithLp.ofLp_toLp]
  fin_cases j <;> simp [Fin.succ] <;> ring

/-- Weak gradient identity in integral form for any `U ∈ H1Box2 L`. -/
lemma h1Box2_weak_deriv_integral {L : ℝ} (U : H1Box2 L) {φ : ℂ → ℝ} (hφ : ContDiff ℝ 1 φ)
    (hb : VanishesBoxBdry2 L φ) (j : Fin 2) :
    ∫ z in box2C L, (U.1 z 0 * d2C j φ z + U.1 z j.succ * φ z) = 0 := by
  have h := U.2 φ hφ hb j
  rw [MeasureTheory.L2.inner_def] at h
  have hae : (fun z => ⟪U.1 z, (ibpTestLp2 L φ hφ j) z⟫) =ᵐ[μBox2 L]
      fun z => U.1 z 0 * d2C j φ z + U.1 z j.succ * φ z := by
    filter_upwards [(memLp_two_μBox2_of_continuous L (continuous_ibpTestVec2 hφ j)).coeFn_toLp]
      with z hz
    dsimp only [ibpTestLp2]
    rw [hz, inner_vec_ibpTestVec2]
  rw [integral_congr_ae hae] at h
  exact h

/-- 1D integration by parts on `box2C L` for real `C¹` functions when `φ` vanishes on
`∂(box2C L)`. -/
lemma box2C_ibp_zero_bdry {L : ℝ} (hL : 0 < L) (j : Fin 2)
    {u φ : ℂ → ℝ} (hu : ContDiff ℝ 1 u) (hφ : ContDiff ℝ 1 φ) (hb : VanishesBoxBdry2 L φ) :
    ∫ z in box2C L, (u z * d2C j φ z + d2C j u z * φ z) = 0 := by
  have hcont : Continuous (fun z : ℂ => u z * d2C j φ z + d2C j u z * φ z) :=
    (hu.continuous.mul (continuous_d2C hφ j)).add ((continuous_d2C hu j).mul hφ.continuous)
  have hle : -L / 2 ≤ L / 2 := by linarith
  fin_cases j
  · rw [integral_box2C_eq_iterated_yx hL hcont]
    refine (intervalIntegral.integral_congr fun y hy => ?_).trans intervalIntegral.integral_zero
    rw [Set.uIcc_of_le hle] at hy
    have hline : Continuous (fun x : ℝ => (⟨x, y⟩ : ℂ)) :=
      Complex.equivRealProdCLM.symm.continuous.comp (continuous_id.prodMk continuous_const)
    have hd : ∀ x ∈ Set.uIcc (-L / 2) (L / 2),
        HasDerivAt (fun t : ℝ => u ⟨t, y⟩ * φ ⟨t, y⟩)
          (u ⟨x, y⟩ * d2C 0 φ ⟨x, y⟩ + d2C 0 u ⟨x, y⟩ * φ ⟨x, y⟩) x := fun x _ => by
      have h1 := hasDerivAt_mk_re (hu.differentiable one_ne_zero ⟨x, y⟩)
      have h2 := hasDerivAt_mk_re (hφ.differentiable one_ne_zero ⟨x, y⟩)
      exact (h1.mul h2).congr_deriv (by ring)
    change ∫ x in (-L / 2)..(L / 2),
        (u ⟨x, y⟩ * d2C 0 φ ⟨x, y⟩ + d2C 0 u ⟨x, y⟩ * φ ⟨x, y⟩) = 0
    have hint : IntervalIntegrable
        (fun x => u ⟨x, y⟩ * d2C 0 φ ⟨x, y⟩ + d2C 0 u ⟨x, y⟩ * φ ⟨x, y⟩)
        volume (-L / 2) (L / 2) := (hcont.comp hline).intervalIntegrable _ _
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint]
    obtain ⟨hp, hn⟩ := hb.1 y hy
    simp [hp, hn]
  · rw [integral_box2C_eq_iterated_xy hL hcont]
    refine (intervalIntegral.integral_congr fun x hx => ?_).trans intervalIntegral.integral_zero
    rw [Set.uIcc_of_le hle] at hx
    have hline : Continuous (fun y : ℝ => (⟨x, y⟩ : ℂ)) :=
      Complex.equivRealProdCLM.symm.continuous.comp (continuous_const.prodMk continuous_id)
    have hd : ∀ y ∈ Set.uIcc (-L / 2) (L / 2),
        HasDerivAt (fun t : ℝ => u ⟨x, t⟩ * φ ⟨x, t⟩)
          (u ⟨x, y⟩ * d2C 1 φ ⟨x, y⟩ + d2C 1 u ⟨x, y⟩ * φ ⟨x, y⟩) y := fun y _ => by
      have h1 := hasDerivAt_mk_im (hu.differentiable one_ne_zero ⟨x, y⟩)
      have h2 := hasDerivAt_mk_im (hφ.differentiable one_ne_zero ⟨x, y⟩)
      exact (h1.mul h2).congr_deriv (by ring)
    change ∫ y in (-L / 2)..(L / 2),
        (u ⟨x, y⟩ * d2C 1 φ ⟨x, y⟩ + d2C 1 u ⟨x, y⟩ * φ ⟨x, y⟩) = 0
    have hint : IntervalIntegrable
        (fun y => u ⟨x, y⟩ * d2C 1 φ ⟨x, y⟩ + d2C 1 u ⟨x, y⟩ * φ ⟨x, y⟩)
        volume (-L / 2) (L / 2) := (hcont.comp hline).intervalIntegrable _ _
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint]
    obtain ⟨hp, hn⟩ := hb.2 x hx
    simp [hp, hn]

/-- Canonical embedding of any `C¹` function `u : ℂ → ℝ` into `H1Box2 L`. -/
noncomputable def embH1Box2 (L : ℝ) (hL : 0 < L) (u : ℂ → ℝ) (hu : ContDiff ℝ 1 u) : H1Box2 L :=
  ⟨(memLp_two_μBox2_of_continuous L (continuous_jet3 hu)).toLp (jet3 u), by
    intro φ hφ hb j
    rw [MeasureTheory.L2.inner_def]
    have hae : (fun z => ⟪((memLp_two_μBox2_of_continuous L (continuous_jet3 hu)).toLp (jet3 u)) z,
        (ibpTestLp2 L φ hφ j) z⟫) =ᵐ[μBox2 L]
        fun z => u z * d2C j φ z + d2C j u z * φ z := by
      filter_upwards [(memLp_two_μBox2_of_continuous L (continuous_jet3 hu)).coeFn_toLp,
        (memLp_two_μBox2_of_continuous L (continuous_ibpTestVec2 hφ j)).coeFn_toLp] with z hz1 hz2
      dsimp only [ibpTestLp2]
      rw [hz1, hz2, inner_jet3_ibpTestVec2]
    rw [integral_congr_ae hae]
    exact box2C_ibp_zero_bdry hL j hu hφ hb⟩

lemma embH1Box2_coeFn {L : ℝ} (hL : 0 < L) (u : ℂ → ℝ) (hu : ContDiff ℝ 1 u) :
    ((embH1Box2 L hL u hu).1 : ℂ → EuclideanSpace ℝ (Fin 3)) =ᵐ[μBox2 L] jet3 u :=
  (memLp_two_μBox2_of_continuous L (continuous_jet3 hu)).coeFn_toLp

lemma embH1Box2_add {L : ℝ} (hL : 0 < L) {u v : ℂ → ℝ} (hu : ContDiff ℝ 1 u)
    (hv : ContDiff ℝ 1 v) :
    embH1Box2 L hL (fun z => u z + v z) (hu.add hv) =
      embH1Box2 L hL u hu + embH1Box2 L hL v hv := by
  apply Subtype.ext; apply Lp.ext
  filter_upwards [embH1Box2_coeFn hL (fun z => u z + v z) (hu.add hv),
    Lp.coeFn_add (embH1Box2 L hL u hu).1 (embH1Box2 L hL v hv).1,
    embH1Box2_coeFn hL u hu, embH1Box2_coeFn hL v hv] with z h1 h2 h3 h4
  rw [h1, Submodule.coe_add, h2]; dsimp only [Pi.add_apply]; rw [h3, h4]
  ext k; fin_cases k
  · simp [jet3]
  · simp [jet3, d2C_add (hu.differentiable one_ne_zero z) (hv.differentiable one_ne_zero z)]
  · simp [jet3, d2C_add (hu.differentiable one_ne_zero z) (hv.differentiable one_ne_zero z)]

lemma embH1Box2_smul {L : ℝ} (hL : 0 < L) (c : ℝ) {u : ℂ → ℝ} (hu : ContDiff ℝ 1 u) :
    embH1Box2 L hL (fun z => c * u z) (contDiff_const.mul hu) =
      c • embH1Box2 L hL u hu := by
  apply Subtype.ext; apply Lp.ext
  filter_upwards [embH1Box2_coeFn hL (fun z => c * u z) (contDiff_const.mul hu),
    Lp.coeFn_smul c (embH1Box2 L hL u hu).1, embH1Box2_coeFn hL u hu] with z h1 h2 h3
  rw [h1, Submodule.coe_smul, h2]; dsimp only [Pi.smul_apply]; rw [h3]
  ext k; fin_cases k
  · simp [jet3]
  · simp [jet3, d2C_const_mul c (hu.differentiable one_ne_zero z)]
  · simp [jet3, d2C_const_mul c (hu.differentiable one_ne_zero z)]

lemma embH1Box2_sub {L : ℝ} (hL : 0 < L) {u v : ℂ → ℝ} (hu : ContDiff ℝ 1 u)
    (hv : ContDiff ℝ 1 v) :
    embH1Box2 L hL (fun z => u z - v z) (hu.sub hv) =
      embH1Box2 L hL u hu - embH1Box2 L hL v hv := by
  apply Subtype.ext; apply Lp.ext
  filter_upwards [embH1Box2_coeFn hL (fun z => u z - v z) (hu.sub hv),
    Lp.coeFn_sub (embH1Box2 L hL u hu).1 (embH1Box2 L hL v hv).1,
    embH1Box2_coeFn hL u hu, embH1Box2_coeFn hL v hv] with z h1 h2 h3 h4
  rw [h1, Submodule.coe_sub, h2]; dsimp only [Pi.sub_apply]; rw [h3, h4]
  ext k; fin_cases k
  · simp [jet3]
  · simp [jet3, d2C_sub (hu.differentiable one_ne_zero z) (hv.differentiable one_ne_zero z)]
  · simp [jet3, d2C_sub (hu.differentiable one_ne_zero z) (hv.differentiable one_ne_zero z)]

/-- Pointwise multiplication matrix on 2D jets `(u, ∂_x u, ∂_y u)` for a smooth scalar `a`. -/
noncomputable def mulSmoothJet2 (a : ℂ → ℝ) (z : ℂ) (v : EuclideanSpace ℝ (Fin 3)) :
    EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 ![a z * v 0, d2C 0 a z * v 0 + a z * v 1, d2C 1 a z * v 0 + a z * v 2]

lemma norm_mulSmoothJet2_le {L : ℝ} {a : ℂ → ℝ} {M : ℝ} (hM : 0 ≤ M)
    (ha0 : ∀ z ∈ closedBox2C L, |a z| ≤ M)
    (ha1 : ∀ z ∈ closedBox2C L, |d2C 0 a z| ≤ M)
    (ha2 : ∀ z ∈ closedBox2C L, |d2C 1 a z| ≤ M)
    {z : ℂ} (hz : z ∈ closedBox2C L) (v : EuclideanSpace ℝ (Fin 3)) :
    ‖mulSmoothJet2 a z v‖ ≤ 2 * M * ‖v‖ := by
  have hsq : ‖mulSmoothJet2 a z v‖ ^ 2 ≤ (2 * M * ‖v‖) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, mul_pow, mul_pow, EuclideanSpace.norm_sq_eq]
    simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs, mulSmoothJet2, WithLp.ofLp_toLp,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    have h0 := (sq_le_sq₀ (abs_nonneg _) hM).mpr (ha0 z hz); rw [sq_abs] at h0
    have h1 := (sq_le_sq₀ (abs_nonneg _) hM).mpr (ha1 z hz); rw [sq_abs] at h1
    have h2 := (sq_le_sq₀ (abs_nonneg _) hM).mpr (ha2 z hz); rw [sq_abs] at h2
    have hab1 : (d2C 0 a z * v 0 + a z * v 1) ^ 2 ≤
        2 * (d2C 0 a z ^ 2 * v 0 ^ 2) + 2 * (a z ^ 2 * v 1 ^ 2) := by
      nlinarith [sq_nonneg (d2C 0 a z * v 0 - a z * v 1)]
    have hab2 : (d2C 1 a z * v 0 + a z * v 2) ^ 2 ≤
        2 * (d2C 1 a z ^ 2 * v 0 ^ 2) + 2 * (a z ^ 2 * v 2 ^ 2) := by
      nlinarith [sq_nonneg (d2C 1 a z * v 0 - a z * v 2)]
    have h0v : a z ^ 2 * v 0 ^ 2 ≤ M ^ 2 * v 0 ^ 2 := mul_le_mul_of_nonneg_right h0 (sq_nonneg _)
    have h1v : d2C 0 a z ^ 2 * v 0 ^ 2 ≤ M ^ 2 * v 0 ^ 2 :=
      mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    have h2v : d2C 1 a z ^ 2 * v 0 ^ 2 ≤ M ^ 2 * v 0 ^ 2 :=
      mul_le_mul_of_nonneg_right h2 (sq_nonneg _)
    have h0v1 : a z ^ 2 * v 1 ^ 2 ≤ M ^ 2 * v 1 ^ 2 := mul_le_mul_of_nonneg_right h0 (sq_nonneg _)
    have h0v2 : a z ^ 2 * v 2 ^ 2 ≤ M ^ 2 * v 2 ^ 2 := mul_le_mul_of_nonneg_right h0 (sq_nonneg _)
    nlinarith [sq_nonneg (M * v 0), sq_nonneg (M * v 1), sq_nonneg (M * v 2)]
  exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp hsq

lemma exists_mulSmoothJet2_bound (L : ℝ) {a : ℂ → ℝ} (ha : ContDiff ℝ 1 a) :
    ∃ M : ℝ, 0 ≤ M ∧ ∀ z ∈ closedBox2C L, ∀ v : EuclideanSpace ℝ (Fin 3),
      ‖mulSmoothJet2 a z v‖ ≤ 2 * M * ‖v‖ := by
  have hcomp := isCompact_closedBox2C L
  obtain ⟨M0, hM0⟩ := hcomp.exists_bound_of_continuousOn ha.continuous.continuousOn
  obtain ⟨M1, hM1⟩ := hcomp.exists_bound_of_continuousOn (continuous_d2C ha 0).continuousOn
  obtain ⟨M2, hM2⟩ := hcomp.exists_bound_of_continuousOn (continuous_d2C ha 1).continuousOn
  let M : ℝ := max 0 (max M0 (max M1 M2))
  have hM : 0 ≤ M := le_max_left _ _
  have ha0 : ∀ z ∈ closedBox2C L, |a z| ≤ M := fun z hz => by
    have h : ‖a z‖ ≤ M :=
      (hM0 z hz).trans ((le_max_left M0 (max M1 M2)).trans (le_max_right 0 _))
    rwa [Real.norm_eq_abs] at h
  have ha1 : ∀ z ∈ closedBox2C L, |d2C 0 a z| ≤ M := fun z hz => by
    have h : ‖d2C 0 a z‖ ≤ M :=
      (hM1 z hz).trans (((le_max_left M1 M2).trans (le_max_right M0 _)).trans (le_max_right 0 _))
    rwa [Real.norm_eq_abs] at h
  have ha2 : ∀ z ∈ closedBox2C L, |d2C 1 a z| ≤ M := fun z hz => by
    have h : ‖d2C 1 a z‖ ≤ M :=
      (hM2 z hz).trans (((le_max_right M1 M2).trans (le_max_right M0 _)).trans (le_max_right 0 _))
    rwa [Real.norm_eq_abs] at h
  exact ⟨M, hM, fun z hz v => norm_mulSmoothJet2_le hM ha0 ha1 ha2 hz v⟩

lemma memLp_mulSmoothJet2 {L : ℝ} {a : ℂ → ℝ} (ha : ContDiff ℝ 1 a) (U : H1Box2 L) :
    MemLp (fun z => mulSmoothJet2 a z (U.1 z)) 2 (μBox2 L) := by
  obtain ⟨M, _, hM_bd⟩ := exists_mulSmoothJet2_bound L ha
  have haesm : AEStronglyMeasurable (fun z => mulSmoothJet2 a z (U.1 z)) (μBox2 L) := by
    have hc : Continuous (fun p : ℂ × EuclideanSpace ℝ (Fin 3) => mulSmoothJet2 a p.1 p.2) := by
      unfold mulSmoothJet2
      refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
      fin_cases k
      · exact (ha.continuous.comp continuous_fst).mul
          ((PiLp.continuous_apply 2 _ 0).comp continuous_snd)
      · exact (((continuous_d2C ha 0).comp continuous_fst).mul
            ((PiLp.continuous_apply 2 _ 0).comp continuous_snd)).add
          ((ha.continuous.comp continuous_fst).mul
            ((PiLp.continuous_apply 2 _ 1).comp continuous_snd))
      · exact (((continuous_d2C ha 1).comp continuous_fst).mul
            ((PiLp.continuous_apply 2 _ 0).comp continuous_snd)).add
          ((ha.continuous.comp continuous_fst).mul
            ((PiLp.continuous_apply 2 _ 2).comp continuous_snd))
    exact hc.comp_aestronglyMeasurable
      (aestronglyMeasurable_id.prodMk (Lp.aestronglyMeasurable U.1))
  refine MemLp.mono' ((Lp.memLp U.1).norm.const_mul (2 * M)) haesm ?_
  rw [ae_restrict_iff' (measurableSet_box2C L)]
  exact Eventually.of_forall fun z hz => hM_bd z (box2C_subset_closedBox2C L hz) (U.1 z)

lemma mem_H1Box2_mulSmoothJet2 {L : ℝ} {a : ℂ → ℝ} (ha : ContDiff ℝ 1 a) (U : H1Box2 L) :
    (memLp_mulSmoothJet2 ha U).toLp _ ∈ H1Box2 L := fun φ hφ hb j => by
  rw [MeasureTheory.L2.inner_def]
  have hae :
      (fun z => ⟪((memLp_mulSmoothJet2 ha U).toLp _) z, (ibpTestLp2 L φ hφ j) z⟫) =ᵐ[μBox2 L]
      fun z => U.1 z 0 * d2C j (fun w => a w * φ w) z + U.1 z j.succ * (a z * φ z) := by
    filter_upwards [(memLp_mulSmoothJet2 ha U).coeFn_toLp,
      (memLp_two_μBox2_of_continuous L (continuous_ibpTestVec2 hφ j)).coeFn_toLp] with z hz1 hz2
    dsimp only [ibpTestLp2]
    rw [hz1, hz2, inner_vec_ibpTestVec2,
      d2C_mul (ha.differentiable one_ne_zero z) (hφ.differentiable one_ne_zero z) j]
    fin_cases j <;> simp [mulSmoothJet2, Fin.succ] <;> ring
  rw [integral_congr_ae hae]
  exact h1Box2_weak_deriv_integral U (ha.mul hφ) (vanishesBoxBdry2_mul_left a hb) j

lemma norm_toLp_mulSmoothJet2_le {L : ℝ} {a : ℂ → ℝ} (ha : ContDiff ℝ 1 a) (U : H1Box2 L) :
    ‖(⟨(memLp_mulSmoothJet2 ha U).toLp _, mem_H1Box2_mulSmoothJet2 ha U⟩ : H1Box2 L)‖ ≤
      2 * Classical.choose (exists_mulSmoothJet2_bound L ha) * ‖U‖ := by
  let M : ℝ := Classical.choose (exists_mulSmoothJet2_bound L ha)
  have hM_spec := Classical.choose_spec (exists_mulSmoothJet2_bound L ha)
  have hM : 0 ≤ M := hM_spec.1
  have hM_bd := hM_spec.2
  change ‖(memLp_mulSmoothJet2 ha U).toLp _‖ ≤ 2 * M * ‖U.1‖
  rw [Lp.norm_def, Lp.norm_def]
  have hle : eLpNorm ((memLp_mulSmoothJet2 ha U).toLp _) 2 (μBox2 L) ≤
      eLpNorm ((2 * M) • (U.1 : ℂ → EuclideanSpace ℝ (Fin 3))) 2 (μBox2 L) := by
    refine eLpNorm_mono_ae (Lp.aestronglyMeasurable _) ?_
    filter_upwards [(memLp_mulSmoothJet2 ha U).coeFn_toLp,
      ae_restrict_mem (measurableSet_box2C L)] with z hz1 hz2
    rw [hz1, Pi.smul_apply, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact hM_bd z (box2C_subset_closedBox2C L hz2) (U.1 z)
  rw [eLpNorm_const_smul, Real.eNorm_eq_ofReal (by positivity : 0 ≤ 2 * M)] at hle
  calc (eLpNorm ((memLp_mulSmoothJet2 ha U).toLp _) 2 (μBox2 L)).toReal
      ≤ (ENNReal.ofReal (2 * M) * eLpNorm U.1 2 (μBox2 L)).toReal :=
        ENNReal.toReal_mono (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (Lp.eLpNorm_ne_top U.1)) hle
    _ = 2 * M * (eLpNorm U.1 2 (μBox2 L)).toReal := by
        rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (by positivity)]

/-- Smooth multiplication operator `U ↦ a · U` on `H1Box2 L` as a continuous linear map. -/
noncomputable def h1MulSmooth2 {L : ℝ} (a : ℂ → ℝ) (ha : ContDiff ℝ 1 a) :
    H1Box2 L →L[ℝ] H1Box2 L :=
  let f : H1Box2 L →ₗ[ℝ] H1Box2 L :=
    { toFun := fun U => ⟨(memLp_mulSmoothJet2 ha U).toLp _, mem_H1Box2_mulSmoothJet2 ha U⟩
      map_add' := fun U V => by
        apply Subtype.ext; apply Lp.ext
        filter_upwards [(memLp_mulSmoothJet2 ha (U + V)).coeFn_toLp,
          Lp.coeFn_add ((memLp_mulSmoothJet2 ha U).toLp _) ((memLp_mulSmoothJet2 ha V).toLp _),
          (memLp_mulSmoothJet2 ha U).coeFn_toLp, (memLp_mulSmoothJet2 ha V).coeFn_toLp,
          Lp.coeFn_add U.1 V.1] with z h1 h2 h3 h4 h5
        rw [h1]
        simp only [Submodule.coe_add]
        rw [h2]; dsimp only [Pi.add_apply]; rw [h3, h4, h5]; dsimp only [Pi.add_apply]
        ext k; fin_cases k <;> simp [mulSmoothJet2] <;> ring
      map_smul' := fun c U => by
        apply Subtype.ext; apply Lp.ext
        filter_upwards [(memLp_mulSmoothJet2 ha (c • U)).coeFn_toLp,
          Lp.coeFn_smul c ((memLp_mulSmoothJet2 ha U).toLp _),
          (memLp_mulSmoothJet2 ha U).coeFn_toLp, Lp.coeFn_smul c U.1] with z h1 h2 h3 h4
        rw [h1]
        simp only [RingHom.id_apply, Submodule.coe_smul]
        rw [h2]; dsimp only [Pi.smul_apply]; rw [h3, h4]; dsimp only [Pi.smul_apply]
        ext k; fin_cases k <;> simp [mulSmoothJet2] <;> ring }
  f.mkContinuous (2 * Classical.choose (exists_mulSmoothJet2_bound L ha))
    (norm_toLp_mulSmoothJet2_le ha)

lemma h1MulSmooth2_coeFn {L : ℝ} (a : ℂ → ℝ) (ha : ContDiff ℝ 1 a) (U : H1Box2 L) :
    ((h1MulSmooth2 a ha U).1 : ℂ → EuclideanSpace ℝ (Fin 3)) =ᵐ[μBox2 L]
      fun z => mulSmoothJet2 a z (U.1 z) :=
  (memLp_mulSmoothJet2 ha U).coeFn_toLp

lemma h1MulSmooth2_embH1Box2 {L : ℝ} (hL : 0 < L) {a u : ℂ → ℝ} (ha : ContDiff ℝ 1 a)
    (hu : ContDiff ℝ 1 u) :
    h1MulSmooth2 a ha (embH1Box2 L hL u hu) =
      embH1Box2 L hL (fun z => a z * u z) (ha.mul hu) := by
  apply Subtype.ext; apply Lp.ext
  filter_upwards [h1MulSmooth2_coeFn a ha (embH1Box2 L hL u hu),
    embH1Box2_coeFn hL u hu, embH1Box2_coeFn hL (fun z => a z * u z) (ha.mul hu)] with z h1 h2 h3
  rw [h1, h2, h3]
  ext k; fin_cases k
  · simp [mulSmoothJet2, jet3]
  · simp [mulSmoothJet2, jet3,
      d2C_mul (ha.differentiable one_ne_zero z) (hu.differentiable one_ne_zero z) 0]; ring
  · simp [mulSmoothJet2, jet3,
      d2C_mul (ha.differentiable one_ne_zero z) (hu.differentiable one_ne_zero z) 1]; ring

lemma h1MulSmooth2_comp {L : ℝ} {a b : ℂ → ℝ} (ha : ContDiff ℝ 1 a) (hb : ContDiff ℝ 1 b)
    (U : H1Box2 L) :
    h1MulSmooth2 a ha (h1MulSmooth2 b hb U) =
      h1MulSmooth2 (fun z => a z * b z) (ha.mul hb) U := by
  apply Subtype.ext; apply Lp.ext
  filter_upwards [h1MulSmooth2_coeFn a ha (h1MulSmooth2 b hb U),
    h1MulSmooth2_coeFn b hb U,
    h1MulSmooth2_coeFn (fun z => a z * b z) (ha.mul hb) U] with z h1 h2 h3
  rw [h1, h2, h3]
  ext k; fin_cases k
  · simp [mulSmoothJet2]; ring
  · simp [mulSmoothJet2,
      d2C_mul (ha.differentiable one_ne_zero z) (hb.differentiable one_ne_zero z) 0]; ring
  · simp [mulSmoothJet2,
      d2C_mul (ha.differentiable one_ne_zero z) (hb.differentiable one_ne_zero z) 1]; ring

lemma h1MulSmooth2_one {L : ℝ} (U : H1Box2 L) :
    h1MulSmooth2 (fun _ : ℂ => (1 : ℝ)) contDiff_const U = U := by
  apply Subtype.ext; apply Lp.ext
  filter_upwards [h1MulSmooth2_coeFn (fun _ : ℂ => (1 : ℝ)) contDiff_const U] with z h1
  rw [h1]
  have hd0 : d2C 0 (fun _ : ℂ => (1 : ℝ)) z = 0 := by simp [d2C]
  have hd1 : d2C 1 (fun _ : ℂ => (1 : ℝ)) z = 0 := by simp [d2C]
  ext k; fin_cases k <;> simp [mulSmoothJet2, hd0, hd1]

lemma integrable_ibpTest_pairing {L : ℝ} (W : H1Box2 L) {φ : ℂ → ℝ} (hφ : ContDiff ℝ 1 φ)
    (j : Fin 2) :
    Integrable (fun z => W.1 z 0 * d2C j φ z + W.1 z j.succ * φ z) (μBox2 L) := by
  refine (MeasureTheory.L2.integrable_inner W.1 (ibpTestLp2 L φ hφ j)).congr ?_
  filter_upwards [(memLp_two_μBox2_of_continuous L (continuous_ibpTestVec2 hφ j)).coeFn_toLp]
    with z hz
  dsimp only [ibpTestLp2]
  rw [hz, inner_vec_ibpTestVec2]

/-- Exact zero-boundary IBP identity for `h1MulSmooth2 χ W` whenever `χ ∈ C¹` vanishes on
`∂(box2C L)` and `ψ ∈ C²` (NO boundary condition on `ψ`!). -/
lemma h1MulSmooth2_vanish_ibp_laplacian {L : ℝ} {χ ψ : ℂ → ℝ} (hχ : ContDiff ℝ 1 χ)
    (hχb : VanishesBoxBdry2 L χ) (hψ : ContDiff ℝ 2 ψ) (W : H1Box2 L) :
    ∫ z in box2C L,
      ((h1MulSmooth2 χ hχ W).1 z 0 * Δ ψ z +
        (h1MulSmooth2 χ hχ W).1 z 1 * d2C 0 ψ z +
        (h1MulSmooth2 χ hχ W).1 z 2 * d2C 1 ψ z) = 0 := by
  have hvb : ∀ j : Fin 2, VanishesBoxBdry2 L (fun w => χ w * d2C j ψ w) := fun j =>
    ⟨fun y hy => ⟨by dsimp only; rw [(hχb.1 y hy).1, zero_mul],
      by dsimp only; rw [(hχb.1 y hy).2, zero_mul]⟩,
     fun x hx => ⟨by dsimp only; rw [(hχb.2 x hx).1, zero_mul],
      by dsimp only; rw [(hχb.2 x hx).2, zero_mul]⟩⟩
  have h0 := h1Box2_weak_deriv_integral W (hχ.mul (contDiff_d2C (n := 1) hψ 0)) (hvb 0) 0
  have h1 := h1Box2_weak_deriv_integral W (hχ.mul (contDiff_d2C (n := 1) hψ 1)) (hvb 1) 1
  have hint : ∀ j : Fin 2, Integrable (fun z =>
      W.1 z 0 * d2C j (fun w => χ w * d2C j ψ w) z + W.1 z j.succ * (χ z * d2C j ψ z))
      (μBox2 L) := fun j =>
    integrable_ibpTest_pairing W (hχ.mul (contDiff_d2C (n := 1) hψ j)) j
  have hsum : ∫ z in box2C L,
      ((W.1 z 0 * d2C 0 (fun w => χ w * d2C 0 ψ w) z + W.1 z 1 * (χ z * d2C 0 ψ z)) +
       (W.1 z 0 * d2C 1 (fun w => χ w * d2C 1 ψ w) z + W.1 z 2 * (χ z * d2C 1 ψ z))) = 0 := by
    have ha := integral_add (hint 0) (hint 1)
    change ∫ z in box2C L,
      ((W.1 z 0 * d2C 0 (fun w => χ w * d2C 0 ψ w) z + W.1 z (Fin.succ 0) * (χ z * d2C 0 ψ z)) +
       (W.1 z 0 * d2C 1 (fun w => χ w * d2C 1 ψ w) z + W.1 z (Fin.succ 1) * (χ z * d2C 1 ψ z))) = 0
    rw [ha, h0, h1, add_zero]
  rw [← hsum]
  refine integral_congr_ae ?_
  filter_upwards [h1MulSmooth2_coeFn χ hχ W] with z hz
  rw [hz, laplacian_real_eq_sum_d2C hψ z,
    d2C_mul (hχ.differentiable one_ne_zero z)
      ((contDiff_d2C (n := 1) hψ 0).differentiable one_ne_zero z) 0,
    d2C_mul (hχ.differentiable one_ne_zero z)
      ((contDiff_d2C (n := 1) hψ 1).differentiable one_ne_zero z) 1]
  simp only [mulSmoothJet2, WithLp.ofLp_toLp, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val]
  ring

/-- Submodule of `H1Box2 L` consisting of `C²` functions compactly supported in `openBox2C L`. -/
def H10Smooth2 (L : ℝ) (hL : 0 < L) : Submodule ℝ (H1Box2 L) where
  carrier := { U : H1Box2 L | ∃ (φ : ℂ → ℝ) (hφ : ContDiff ℝ 2 φ),
    HasCompactSupport φ ∧ tsupport φ ⊆ openBox2C L ∧
      U = embH1Box2 L hL φ (hφ.of_le (by norm_num)) }
  add_mem' := by
    rintro _ _ ⟨φ₁, hφ₁, hc₁, hs₁, rfl⟩ ⟨φ₂, hφ₂, hc₂, hs₂, rfl⟩
    refine ⟨fun z => φ₁ z + φ₂ z, hφ₁.add hφ₂, hc₁.add hc₂,
      (tsupport_add (f := φ₁) (g := φ₂)).trans (Set.union_subset hs₁ hs₂),
      (embH1Box2_add hL (hφ₁.of_le (by norm_num)) (hφ₂.of_le (by norm_num))).symm⟩
  zero_mem' := by
    refine ⟨fun _ => 0, contDiff_const, HasCompactSupport.zero, ?_, ?_⟩
    · simp [tsupport]
    · apply Subtype.ext; apply Lp.ext
      filter_upwards [Lp.coeFn_zero (EuclideanSpace ℝ (Fin 3)) 2 (μBox2 L),
        embH1Box2_coeFn hL (fun _ => 0) contDiff_const] with z h1 h2
      rw [Submodule.coe_zero, h1, h2]
      have hd0 : d2C 0 (fun _ : ℂ => (0 : ℝ)) z = 0 := by simp [d2C]
      have hd1 : d2C 1 (fun _ : ℂ => (0 : ℝ)) z = 0 := by simp [d2C]
      ext k; fin_cases k <;> simp [jet3, hd0, hd1]
  smul_mem' := by
    rintro c _ ⟨φ, hφ, hc, hs, rfl⟩
    refine ⟨fun z => c * φ z, contDiff_const.mul hφ, hc.mul_left,
      (tsupport_mul_subset_right (f := fun _ => c) (g := φ)).trans hs,
      (embH1Box2_smul hL c (hφ.of_le (by norm_num))).symm⟩

/-- Zero-trace Sobolev Hilbert space `H¹₀(box2C L)` = closure of `C²_c(openBox2C L)` in `H¹`. -/
noncomputable def H10Box2 (L : ℝ) (hL : 0 < L) : Submodule ℝ (H1Box2 L) :=
  (H10Smooth2 L hL).topologicalClosure

noncomputable instance normedAddCommGroup_H1Box2 (L : ℝ) : NormedAddCommGroup (H1Box2 L) :=
  Submodule.normedAddCommGroup (H1Box2 L)

noncomputable instance innerProductSpace_H1Box2 (L : ℝ) : InnerProductSpace ℝ (H1Box2 L) :=
  Submodule.innerProductSpace (H1Box2 L)

noncomputable instance normedAddCommGroup_H10Box2 (L : ℝ) (hL : 0 < L) :
    NormedAddCommGroup (H10Box2 L hL) :=
  Submodule.normedAddCommGroup (H10Box2 L hL)

noncomputable instance innerProductSpace_H10Box2 (L : ℝ) (hL : 0 < L) :
    InnerProductSpace ℝ (H10Box2 L hL) :=
  Submodule.innerProductSpace (H10Box2 L hL)

instance completeSpace_H10Box2 (L : ℝ) (hL : 0 < L) : CompleteSpace (H10Box2 L hL) :=
  (H10Smooth2 L hL).isClosed_topologicalClosure.completeSpace_coe

/-- Pointwise 1D Cauchy–Schwarz: `(∫_a^b f)² ≤ (b - a) ∫_a^b f²` for continuous `f`. -/
private lemma sq_intervalIntegral_le_length {a b : ℝ} (hab : a ≤ b) {f : ℝ → ℝ}
    (hf : Continuous f) :
    (∫ t in a..b, f t) ^ 2 ≤ (b - a) * ∫ t in a..b, f t ^ 2 := by
  have hquad : ∀ s : ℝ, 0 ≤ (b - a) * s ^ 2 + 2 * (∫ t in a..b, f t) * s +
      ∫ t in a..b, f t ^ 2 := fun s => by
    have hnn : 0 ≤ ∫ t in a..b, (s + f t) ^ 2 :=
      intervalIntegral.integral_nonneg hab fun t _ => sq_nonneg _
    have hexp : (fun t : ℝ => (s + f t) ^ 2) = fun t => (s ^ 2 + 2 * s * f t) + f t ^ 2 := by
      funext t; ring
    have hi1 : IntervalIntegrable (fun t : ℝ => s ^ 2 + 2 * s * f t) volume a b :=
      (continuous_const.add (continuous_const.mul hf)).intervalIntegrable a b
    have hi2 : IntervalIntegrable (fun t : ℝ => f t ^ 2) volume a b :=
      (hf.pow 2).intervalIntegrable a b
    have hi0 : IntervalIntegrable (fun _ : ℝ => s ^ 2) volume a b := intervalIntegrable_const
    have hif : IntervalIntegrable (fun t : ℝ => 2 * s * f t) volume a b :=
      (continuous_const.mul hf).intervalIntegrable a b
    rw [hexp, intervalIntegral.integral_add hi1 hi2,
      intervalIntegral.integral_add hi0 hif,
      intervalIntegral.integral_const, smul_eq_mul,
      intervalIntegral.integral_const_mul] at hnn
    linarith
  rcases eq_or_lt_of_le hab with rfl | hlt
  · simp
  · have hpos : 0 < b - a := sub_pos.mpr hlt
    have h := hquad (-(∫ t in a..b, f t) / (b - a))
    have hmul := mul_nonneg hpos.le h
    have halg : (b - a) * ((b - a) * (-(∫ t in a..b, f t) / (b - a)) ^ 2 +
        2 * (∫ t in a..b, f t) * (-(∫ t in a..b, f t) / (b - a)) + ∫ t in a..b, f t ^ 2) =
        (b - a) * (∫ t in a..b, f t ^ 2) - (∫ t in a..b, f t) ^ 2 := by
      field_simp [hpos.ne']; ring
    linarith

/-- Coordinate projection on `EuclideanSpace ℝ (Fin 3)` as a continuous linear map. -/
noncomputable def coordCLM3 (k : Fin 3) : EuclideanSpace ℝ (Fin 3) →L[ℝ] ℝ :=
  (ContinuousLinearMap.proj k).comp (WithLp.linearEquiv 2 ℝ (Fin 3 → ℝ)).toContinuousLinearMap

noncomputable def h1CoordLp2 (L : ℝ) (k : Fin 3) : H1Ambient2 L →L[ℝ] Lp ℝ 2 (μBox2 L) :=
  (coordCLM3 k).compLpL 2 (μBox2 L)

lemma h1CoordLp2_coeFn (L : ℝ) (k : Fin 3) (U : H1Ambient2 L) :
    (h1CoordLp2 L k U : ℂ → ℝ) =ᵐ[μBox2 L] fun z => U z k := by
  exact (coordCLM3 k).coeFn_compLp U

lemma norm_sq_h1CoordLp2 (L : ℝ) (k : Fin 3) (U : H1Ambient2 L) :
    ‖h1CoordLp2 L k U‖ ^ 2 = ∫ z in box2C L, (U z k) ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [h1CoordLp2_coeFn L k U] with z hz
  rw [hz, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]

lemma norm_sq_H1Ambient2_eq_sum (L : ℝ) (U : H1Ambient2 L) :
    ‖U‖ ^ 2 = ‖h1CoordLp2 L 0 U‖ ^ 2 + ‖h1CoordLp2 L 1 U‖ ^ 2 + ‖h1CoordLp2 L 2 U‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def,
    norm_sq_h1CoordLp2, norm_sq_h1CoordLp2, norm_sq_h1CoordLp2]
  have hi : ∀ k : Fin 3, Integrable (fun z => (U z k) ^ 2) (μBox2 L) := fun k => by
    have h := ((Lp.memLp (h1CoordLp2 L k U)).norm.integrable_sq)
    refine h.congr ?_
    filter_upwards [h1CoordLp2_coeFn L k U] with z hz
    rw [hz, Real.norm_eq_abs, sq_abs]
  have hi01 : Integrable (fun z => (U z 0) ^ 2 + (U z 1) ^ 2) (μBox2 L) :=
    (hi 0).add (hi 1)
  have h12 : (∫ z in box2C L, (U z 0) ^ 2) + (∫ z in box2C L, (U z 1) ^ 2) +
      (∫ z in box2C L, (U z 2) ^ 2) =
      ∫ z in box2C L, ((U z 0) ^ 2 + (U z 1) ^ 2 + (U z 2) ^ 2) := by
    rw [← integral_add (hi 0) (hi 1), ← integral_add hi01 (hi 2)]
  rw [h12]
  refine integral_congr_ae (Eventually.of_forall fun z => ?_)
  dsimp only
  rw [real_inner_self_eq_norm_sq, EuclideanSpace.norm_sq_eq]
  simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]

/-- **2D Poincaré Inequality on `H¹₀(box2C L)`:**
`‖e₀‖_{L²}² ≤ L² * (‖e₁‖_{L²}² + ‖e₂‖_{L²}²)` for EVERY `e ∈ H10Box2 L hL`. -/
theorem h10_poincare_ineq_2D {L : ℝ} (hL : 0 < L) {e : H1Box2 L} (he : e ∈ H10Box2 L hL) :
    ‖h1CoordLp2 L 0 e.1‖ ^ 2 ≤
      L ^ 2 * (‖h1CoordLp2 L 1 e.1‖ ^ 2 + ‖h1CoordLp2 L 2 e.1‖ ^ 2) := by
  let S : Set (H1Box2 L) := { u : H1Box2 L |
    ‖h1CoordLp2 L 0 u.1‖ ^ 2 ≤
      L ^ 2 * (‖h1CoordLp2 L 1 u.1‖ ^ 2 + ‖h1CoordLp2 L 2 u.1‖ ^ 2) }
  have hS_closed : IsClosed S := by
    have hc : ∀ k : Fin 3, Continuous (fun u : H1Box2 L => ‖h1CoordLp2 L k u.1‖ ^ 2) := fun k =>
      (((h1CoordLp2 L k).continuous.comp continuous_subtype_val).norm).pow 2
    exact isClosed_le (hc 0) (continuous_const.mul ((hc 1).add (hc 2)))
  have hsub : (H10Smooth2 L hL : Set (H1Box2 L)) ⊆ S := by
    rintro _ ⟨φ, hφ, _, hs, rfl⟩
    change ‖h1CoordLp2 L 0 (embH1Box2 L hL φ (hφ.of_le (by norm_num))).1‖ ^ 2 ≤ _
    rw [norm_sq_h1CoordLp2, norm_sq_h1CoordLp2, norm_sq_h1CoordLp2]
    have h1 := embH1Box2_coeFn hL φ (hφ.of_le (by norm_num))
    have heq0 : ∫ z in box2C L, ((embH1Box2 L hL φ (hφ.of_le (by norm_num))).1 z 0) ^ 2 =
        ∫ z in box2C L, (φ z) ^ 2 := integral_congr_ae (h1.mono fun z hz => by
          dsimp only; rw [hz]; simp [jet3])
    have heq1 : ∫ z in box2C L, ((embH1Box2 L hL φ (hφ.of_le (by norm_num))).1 z 1) ^ 2 =
        ∫ z in box2C L, (d2C 0 φ z) ^ 2 := integral_congr_ae (h1.mono fun z hz => by
          dsimp only; rw [hz]; simp [jet3])
    have heq2 : ∫ z in box2C L, ((embH1Box2 L hL φ (hφ.of_le (by norm_num))).1 z 2) ^ 2 =
        ∫ z in box2C L, (d2C 1 φ z) ^ 2 := integral_congr_ae (h1.mono fun z hz => by
          dsimp only; rw [hz]; simp [jet3])
    rw [heq0, heq1, heq2]
    have hnn2 : 0 ≤ ∫ z in box2C L, (d2C 1 φ z) ^ 2 :=
      setIntegral_nonneg (measurableSet_box2C L) fun _ _ => sq_nonneg _
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right hnn2) (sq_nonneg L))
    have hφ1 : ContDiff ℝ 1 φ := hφ.of_le (by norm_num)
    have hbd := vanishesBoxBdry2_of_tsupport_subset hs
    rw [integral_box2C_eq_iterated_yx hL (f := fun z => φ z ^ 2) (hφ1.continuous.pow 2),
      integral_box2C_eq_iterated_yx hL (f := fun z => d2C 0 φ z ^ 2) ((continuous_d2C hφ1 0).pow 2),
      ← intervalIntegral.integral_const_mul]
    have hle : -L / 2 ≤ L / 2 := by linarith
    have hcc : Continuous (fun p : ℝ × ℝ => φ ⟨p.2, p.1⟩ ^ 2) :=
      (hφ1.continuous.pow 2).comp
        (Complex.equivRealProdCLM.symm.continuous.comp (continuous_snd.prodMk continuous_fst))
    have hcd : Continuous (fun p : ℝ × ℝ => d2C 0 φ ⟨p.2, p.1⟩ ^ 2) :=
      ((continuous_d2C hφ1 0).pow 2).comp
        (Complex.equivRealProdCLM.symm.continuous.comp (continuous_snd.prodMk continuous_fst))
    have hiL : Continuous (fun y : ℝ => ∫ x in (-L / 2)..(L / 2), φ ⟨x, y⟩ ^ 2) :=
      intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hcc (-L / 2) (L / 2)
    have hiR : Continuous (fun y : ℝ => L ^ 2 * ∫ x in (-L / 2)..(L / 2), d2C 0 φ ⟨x, y⟩ ^ 2) :=
      continuous_const.mul
        (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
          hcd (-L / 2) (L / 2))
    refine intervalIntegral.integral_mono_on hle (hiL.intervalIntegrable _ _)
      (hiR.intervalIntegrable _ _) fun y hy => ?_
    have hline : Continuous (fun x : ℝ => (⟨x, y⟩ : ℂ)) :=
      Complex.equivRealProdCLM.symm.continuous.comp (continuous_id.prodMk continuous_const)
    have hpt : ∀ x ∈ Set.Icc (-L / 2) (L / 2),
        φ ⟨x, y⟩ ^ 2 ≤ L * ∫ t in (-L / 2)..(L / 2), d2C 0 φ ⟨t, y⟩ ^ 2 := fun x hx => by
      have hd : ∀ t ∈ Set.uIcc (-L / 2) x,
          HasDerivAt (fun s : ℝ => φ ⟨s, y⟩) (d2C 0 φ ⟨t, y⟩) t := fun t _ =>
        hasDerivAt_mk_re (hφ1.differentiable one_ne_zero ⟨t, y⟩)
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hd
        (((continuous_d2C hφ1 0).comp hline).intervalIntegrable _ _)
      rw [(hbd.1 y hy).2, sub_zero] at hftc
      rw [← hftc]
      have hcs := sq_intervalIntegral_le_length hx.1 ((continuous_d2C hφ1 0).comp hline)
      have hlen : x - (-L / 2) ≤ L := by linarith [hx.2]
      have hmono : ∫ t in (-L / 2)..x, d2C 0 φ ⟨t, y⟩ ^ 2 ≤
          ∫ t in (-L / 2)..(L / 2), d2C 0 φ ⟨t, y⟩ ^ 2 := by
        have hsplit := (intervalIntegral.integral_add_adjacent_intervals
          (((continuous_d2C hφ1 0).pow 2).comp hline |>.intervalIntegrable (μ := volume) (-L / 2) x)
          (((continuous_d2C hφ1 0).pow 2).comp hline |>.intervalIntegrable
            (μ := volume) x (L / 2))).symm
        dsimp only [Function.comp_apply, Pi.pow_apply] at hsplit
        have hnn : 0 ≤ ∫ t in x..(L / 2), d2C 0 φ ⟨t, y⟩ ^ 2 :=
          intervalIntegral.integral_nonneg hx.2 fun _ _ => sq_nonneg _
        linarith
      have hnn_int : 0 ≤ ∫ t in (-L / 2)..x, d2C 0 φ ⟨t, y⟩ ^ 2 :=
        intervalIntegral.integral_nonneg hx.1 fun _ _ => sq_nonneg _
      calc (∫ t in (-L / 2)..x, d2C 0 φ ⟨t, y⟩) ^ 2
          ≤ (x - -L / 2) * ∫ t in (-L / 2)..x, d2C 0 φ ⟨t, y⟩ ^ 2 := hcs
        _ ≤ L * ∫ t in (-L / 2)..x, d2C 0 φ ⟨t, y⟩ ^ 2 :=
            mul_le_mul_of_nonneg_right hlen hnn_int
        _ ≤ L * ∫ t in (-L / 2)..(L / 2), d2C 0 φ ⟨t, y⟩ ^ 2 :=
            mul_le_mul_of_nonneg_left hmono hL.le
    have hconst : ∫ _x in (-L / 2)..(L / 2), (L * ∫ t in (-L / 2)..(L / 2), d2C 0 φ ⟨t, y⟩ ^ 2) =
        L ^ 2 * ∫ t in (-L / 2)..(L / 2), d2C 0 φ ⟨t, y⟩ ^ 2 := by
      rw [intervalIntegral.integral_const, smul_eq_mul]; ring
    rw [← hconst]
    exact intervalIntegral.integral_mono_on hle
      (((hφ1.continuous.pow 2).comp hline).intervalIntegrable _ _)
      intervalIntegrable_const hpt
  exact closure_minimal hsub hS_closed he

/-- **Zero-boundary IBP on `H¹₀(box2C L)` against any `C²` function `ψ`
(no boundary condition on `ψ`):**
`∫_{box2C L} (e₀ Δψ + e₁ ∂_x ψ + e₂ ∂_y ψ) = 0`. -/
theorem h10_ibp_laplacian_2D {L : ℝ} (hL : 0 < L) {e : H1Box2 L} (he : e ∈ H10Box2 L hL)
    {ψ : ℂ → ℝ} (hψ : ContDiff ℝ 2 ψ) :
    ∫ z in box2C L, (e.1 z 0 * Δ ψ z + e.1 z 1 * d2C 0 ψ z + e.1 z 2 * d2C 1 ψ z) = 0 := by
  have hΔc : Continuous (Δ ψ) := by
    have heq : Δ ψ = fun z => d2C 0 (d2C 0 ψ) z + d2C 1 (d2C 1 ψ) z :=
      funext (laplacian_real_eq_sum_d2C hψ)
    rw [heq]
    exact (continuous_d2C (contDiff_d2C (n := 1) hψ 0) 0).add
      (continuous_d2C (contDiff_d2C (n := 1) hψ 1) 1)
  let tVec : ℂ → EuclideanSpace ℝ (Fin 3) := fun z =>
    WithLp.toLp 2 ![Δ ψ z, d2C 0 ψ z, d2C 1 ψ z]
  have htVec_c : Continuous tVec := by
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
    fin_cases k
    · exact hΔc
    · exact continuous_d2C (hψ.of_le (by norm_num)) 0
    · exact continuous_d2C (hψ.of_le (by norm_num)) 1
  let tLp : H1Ambient2 L := (memLp_two_μBox2_of_continuous L htVec_c).toLp tVec
  have hinner_eq : ∀ u : H1Box2 L,
      ⟪u.1, tLp⟫ = ∫ z in box2C L,
        (u.1 z 0 * Δ ψ z + u.1 z 1 * d2C 0 ψ z + u.1 z 2 * d2C 1 ψ z) := fun u => by
    rw [MeasureTheory.L2.inner_def]
    refine integral_congr_ae ?_
    filter_upwards [(memLp_two_μBox2_of_continuous L htVec_c).coeFn_toLp] with z hz
    dsimp only [tLp]; rw [hz, EuclideanSpace.inner_eq_star_dotProduct]
    simp only [star_trivial, dotProduct, Fin.sum_univ_three, tVec, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    ring
  rw [← hinner_eq e]
  let S : Set (H1Box2 L) := { u : H1Box2 L | ⟪u.1, tLp⟫ = 0 }
  have hS_closed : IsClosed S :=
    isClosed_eq (continuous_subtype_val.inner continuous_const) continuous_const
  have hsub : (H10Smooth2 L hL : Set (H1Box2 L)) ⊆ S := by
    rintro _ ⟨φ, hφ, _, hs, rfl⟩
    change ⟪(embH1Box2 L hL φ (hφ.of_le (by norm_num))).1, tLp⟫ = 0
    rw [hinner_eq]
    have h1 := embH1Box2_coeFn hL φ (hφ.of_le (by norm_num))
    have hae : (fun z => (embH1Box2 L hL φ (hφ.of_le (by norm_num))).1 z 0 * Δ ψ z +
        (embH1Box2 L hL φ (hφ.of_le (by norm_num))).1 z 1 * d2C 0 ψ z +
        (embH1Box2 L hL φ (hφ.of_le (by norm_num))).1 z 2 * d2C 1 ψ z) =ᵐ[μBox2 L]
        fun z => (φ z * d2C 0 (d2C 0 ψ) z + d2C 0 φ z * d2C 0 ψ z) +
                 (φ z * d2C 1 (d2C 1 ψ) z + d2C 1 φ z * d2C 1 ψ z) := by
      filter_upwards [h1] with z hz
      rw [hz, laplacian_real_eq_sum_d2C hψ z]
      simp only [jet3, WithLp.ofLp_toLp, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val]
      ring
    rw [integral_congr_ae hae]
    have hφ1 : ContDiff ℝ 1 φ := hφ.of_le (by norm_num)
    have hbd := vanishesBoxBdry2_of_tsupport_subset hs
    have hi0 : Integrable (fun z => φ z * d2C 0 (d2C 0 ψ) z + d2C 0 φ z * d2C 0 ψ z) (μBox2 L) :=
      (memLp_two_μBox2_of_continuous L ((hφ1.continuous.mul
        (continuous_d2C (contDiff_d2C (n := 1) hψ 0) 0)).add
        ((continuous_d2C hφ1 0).mul (continuous_d2C (hψ.of_le (by norm_num)) 0)))).integrable
        one_le_two
    have hi1 : Integrable (fun z => φ z * d2C 1 (d2C 1 ψ) z + d2C 1 φ z * d2C 1 ψ z) (μBox2 L) :=
      (memLp_two_μBox2_of_continuous L ((hφ1.continuous.mul
        (continuous_d2C (contDiff_d2C (n := 1) hψ 1) 1)).add
        ((continuous_d2C hφ1 1).mul (continuous_d2C (hψ.of_le (by norm_num)) 1)))).integrable
        one_le_two
    rw [integral_add hi0 hi1,
      show (∫ z in box2C L, (φ z * d2C 0 (d2C 0 ψ) z + d2C 0 φ z * d2C 0 ψ z)) =
        ∫ z in box2C L, (d2C 0 ψ z * d2C 0 φ z + d2C 0 (d2C 0 ψ) z * φ z) from
        integral_congr_ae (Eventually.of_forall fun z => by ring),
      show (∫ z in box2C L, (φ z * d2C 1 (d2C 1 ψ) z + d2C 1 φ z * d2C 1 ψ z)) =
        ∫ z in box2C L, (d2C 1 ψ z * d2C 1 φ z + d2C 1 (d2C 1 ψ) z * φ z) from
        integral_congr_ae (Eventually.of_forall fun z => by ring),
      box2C_ibp_zero_bdry hL 0 (contDiff_d2C (n := 1) hψ 0) hφ1 hbd,
      box2C_ibp_zero_bdry hL 1 (contDiff_d2C (n := 1) hψ 1) hφ1 hbd, add_zero]
  exact closure_minimal hsub hS_closed he

/-- Pointwise gradient multiplication `v ↦ (0, γ(z) v₁, γ(z) v₂)` on `ℝ³`. -/
noncomputable def isoGradVec2 (γ : ℂ → ℝ) (z : ℂ) (v : EuclideanSpace ℝ (Fin 3)) :
    EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 ![0, γ z * v 1, γ z * v 2]

lemma norm_isoGradVec2_le {c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (z : ℂ) (v : EuclideanSpace ℝ (Fin 3)) :
    ‖isoGradVec2 γ z v‖ ≤ C_max * ‖v‖ := by
  have hC : 0 ≤ C_max := hc_min.le.trans ((hbnd 0).1.trans (hbnd 0).2)
  have hsq : ‖isoGradVec2 γ z v‖ ^ 2 ≤ (C_max * ‖v‖) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, mul_pow, EuclideanSpace.norm_sq_eq]
    simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs, isoGradVec2, WithLp.ofLp_toLp,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    have hγsq : γ z ^ 2 ≤ C_max ^ 2 :=
      (sq_le_sq₀ (hc_min.le.trans (hbnd z).1) hC).mpr (hbnd z).2
    have h1 : γ z ^ 2 * v 1 ^ 2 ≤ C_max ^ 2 * v 1 ^ 2 :=
      mul_le_mul_of_nonneg_right hγsq (sq_nonneg _)
    have h2 : γ z ^ 2 * v 2 ^ 2 ≤ C_max ^ 2 * v 2 ^ 2 :=
      mul_le_mul_of_nonneg_right hγsq (sq_nonneg _)
    nlinarith [sq_nonneg (C_max * v 0)]
  exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp hsq

lemma memLp_isoGradVec2 {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U : H1Ambient2 L) :
    MemLp (fun z => isoGradVec2 γ z (U z)) 2 (μBox2 L) := by
  have haesm : AEStronglyMeasurable (fun z => isoGradVec2 γ z (U z)) (μBox2 L) := by
    have hc : Continuous (fun p : ℂ × EuclideanSpace ℝ (Fin 3) => isoGradVec2 γ p.1 p.2) := by
      unfold isoGradVec2
      refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
      fin_cases k
      · exact continuous_const
      · exact (hγ_cont.comp continuous_fst).mul
          ((PiLp.continuous_apply 2 _ 1).comp continuous_snd)
      · exact (hγ_cont.comp continuous_fst).mul
          ((PiLp.continuous_apply 2 _ 2).comp continuous_snd)
    exact hc.comp_aestronglyMeasurable
      (aestronglyMeasurable_id.prodMk (Lp.aestronglyMeasurable U))
  exact MemLp.mono' ((Lp.memLp U).norm.const_mul C_max) haesm
    (Eventually.of_forall fun z => norm_isoGradVec2_le hc_min hbnd z (U z))

lemma norm_toLp_isoGradVec2_le {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U : H1Ambient2 L) :
    ‖(memLp_isoGradVec2 hc_min hγ_cont hbnd U).toLp _‖ ≤ C_max * ‖U‖ := by
  have hC : 0 ≤ C_max := hc_min.le.trans ((hbnd 0).1.trans (hbnd 0).2)
  rw [Lp.norm_def, Lp.norm_def]
  have hle : eLpNorm ((memLp_isoGradVec2 hc_min hγ_cont hbnd U).toLp _) 2 (μBox2 L) ≤
      eLpNorm (C_max • (U : ℂ → EuclideanSpace ℝ (Fin 3))) 2 (μBox2 L) := by
    refine eLpNorm_mono_ae (Lp.aestronglyMeasurable _) ?_
    filter_upwards [(memLp_isoGradVec2 hc_min hγ_cont hbnd U).coeFn_toLp] with z hz
    dsimp only [Pi.smul_apply]
    rw [hz, norm_smul, Real.norm_eq_abs, abs_of_nonneg hC]
    exact norm_isoGradVec2_le hc_min hbnd z (U z)
  rw [eLpNorm_const_smul, Real.eNorm_eq_ofReal hC] at hle
  calc (eLpNorm ((memLp_isoGradVec2 hc_min hγ_cont hbnd U).toLp _) 2 (μBox2 L)).toReal
      ≤ (ENNReal.ofReal C_max * eLpNorm U 2 (μBox2 L)).toReal :=
        ENNReal.toReal_mono (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (Lp.eLpNorm_ne_top U)) hle
    _ = C_max * (eLpNorm U 2 (μBox2 L)).toReal := by
        rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hC]

/-- Bounded linear operator on `H1Ambient2 L` multiplying the gradient components by `γ`. -/
noncomputable def mulIsoGrad2 {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    H1Ambient2 L →L[ℝ] H1Ambient2 L :=
  let f : H1Ambient2 L →ₗ[ℝ] H1Ambient2 L :=
    { toFun := fun U => (memLp_isoGradVec2 hc_min hγ_cont hbnd U).toLp _
      map_add' := fun U V => by
        apply Lp.ext
        filter_upwards [(memLp_isoGradVec2 hc_min hγ_cont hbnd (U + V)).coeFn_toLp,
          Lp.coeFn_add ((memLp_isoGradVec2 hc_min hγ_cont hbnd U).toLp _)
            ((memLp_isoGradVec2 hc_min hγ_cont hbnd V).toLp _),
          (memLp_isoGradVec2 hc_min hγ_cont hbnd U).coeFn_toLp,
          (memLp_isoGradVec2 hc_min hγ_cont hbnd V).coeFn_toLp,
          Lp.coeFn_add U V] with z h1 h2 h3 h4 h5
        rw [h1, h2]; dsimp only [Pi.add_apply]; rw [h3, h4, h5]; dsimp only [Pi.add_apply]
        ext k; fin_cases k <;> simp [isoGradVec2] <;> ring
      map_smul' := fun c U => by
        apply Lp.ext
        filter_upwards [(memLp_isoGradVec2 hc_min hγ_cont hbnd (c • U)).coeFn_toLp,
          Lp.coeFn_smul c ((memLp_isoGradVec2 hc_min hγ_cont hbnd U).toLp _),
          (memLp_isoGradVec2 hc_min hγ_cont hbnd U).coeFn_toLp,
          Lp.coeFn_smul c U] with z h1 h2 h3 h4
        simp only [RingHom.id_apply]
        rw [h1, h2]; dsimp only [Pi.smul_apply]; rw [h3, h4]; dsimp only [Pi.smul_apply]
        ext k; fin_cases k <;> simp [isoGradVec2] <;> ring }
  f.mkContinuous C_max (norm_toLp_isoGradVec2_le hc_min hγ_cont hbnd)

lemma mulIsoGrad2_coeFn {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U : H1Ambient2 L) :
    (mulIsoGrad2 hc_min hγ_cont hbnd U : ℂ → EuclideanSpace ℝ (Fin 3)) =ᵐ[μBox2 L]
      fun z => isoGradVec2 γ z (U z) :=
  (memLp_isoGradVec2 hc_min hγ_cont hbnd U).coeFn_toLp

lemma mulIsoGrad2_norm_le {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U : H1Ambient2 L) :
    ‖mulIsoGrad2 hc_min hγ_cont hbnd U‖ ≤ C_max * ‖U‖ :=
  norm_toLp_isoGradVec2_le hc_min hγ_cont hbnd U

/-- 2D isotropic elliptic bilinear form `B_γ(U, V) = ∫_{box2C L} γ (U₁ V₁ + U₂ V₂)`. -/
noncomputable def h1IsoBilin2 (L : ℝ) (γ : ℂ → ℝ) (U V : H1Box2 L) : ℝ :=
  ∫ z in box2C L, γ z * (U.1 z 1 * V.1 z 1 + U.1 z 2 * V.1 z 2)

lemma h1IsoBilin2_eq_inner {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U V : H1Box2 L) :
    h1IsoBilin2 L γ U V = ⟪U.1, mulIsoGrad2 hc_min hγ_cont hbnd V.1⟫ := by
  rw [MeasureTheory.L2.inner_def]
  unfold h1IsoBilin2
  refine integral_congr_ae ?_
  filter_upwards [mulIsoGrad2_coeFn hc_min hγ_cont hbnd V.1] with z hz
  rw [hz, EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial, dotProduct, Fin.sum_univ_three, isoGradVec2,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

lemma h1IsoBilin2_symm (L : ℝ) (γ : ℂ → ℝ) (U V : H1Box2 L) :
    h1IsoBilin2 L γ U V = h1IsoBilin2 L γ V U := by
  unfold h1IsoBilin2
  exact integral_congr_ae (Eventually.of_forall fun z => by ring)

lemma h1IsoBilin2_add_left {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U₁ U₂ V : H1Box2 L) :
    h1IsoBilin2 L γ (U₁ + U₂) V = h1IsoBilin2 L γ U₁ V + h1IsoBilin2 L γ U₂ V := by
  simp only [h1IsoBilin2_eq_inner hc_min hγ_cont hbnd, Submodule.coe_add, inner_add_left]

lemma h1IsoBilin2_add_right {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U V₁ V₂ : H1Box2 L) :
    h1IsoBilin2 L γ U (V₁ + V₂) = h1IsoBilin2 L γ U V₁ + h1IsoBilin2 L γ U V₂ := by
  rw [h1IsoBilin2_symm, h1IsoBilin2_add_left hc_min hγ_cont hbnd,
    h1IsoBilin2_symm, h1IsoBilin2_symm L γ V₂ U]

lemma h1IsoBilin2_sub_right {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U V₁ V₂ : H1Box2 L) :
    h1IsoBilin2 L γ U (V₁ - V₂) = h1IsoBilin2 L γ U V₁ - h1IsoBilin2 L γ U V₂ := by
  simp only [h1IsoBilin2_eq_inner hc_min hγ_cont hbnd, Submodule.coe_sub, map_sub, inner_sub_right]

lemma h1IsoBilin2_smul_left {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (c : ℝ) (U V : H1Box2 L) :
    h1IsoBilin2 L γ (c • U) V = c * h1IsoBilin2 L γ U V := by
  simp only [h1IsoBilin2_eq_inner hc_min hγ_cont hbnd, Submodule.coe_smul, inner_smul_left,
    conj_trivial]

lemma h1IsoBilin2_bound {L c_min C_max : ℝ} (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U V : H1Box2 L) :
    |h1IsoBilin2 L γ U V| ≤ C_max * ‖U‖ * ‖V‖ := by
  rw [h1IsoBilin2_eq_inner hc_min hγ_cont hbnd]
  calc |⟪U.1, mulIsoGrad2 hc_min hγ_cont hbnd V.1⟫|
      ≤ ‖U.1‖ * ‖mulIsoGrad2 hc_min hγ_cont hbnd V.1‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖U.1‖ * (C_max * ‖V.1‖) := by
        gcongr
        exact mulIsoGrad2_norm_le hc_min hγ_cont hbnd V.1
    _ = C_max * ‖U‖ * ‖V‖ := by change ‖U.1‖ * (C_max * ‖V.1‖) = C_max * ‖U.1‖ * ‖V.1‖; ring

lemma h1IsoBilin2_coercive_H10 {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (e : H10Box2 L hL) :
    (c_min / (1 + L ^ 2)) * ‖e‖ ^ 2 ≤ h1IsoBilin2 L γ e.1 e.1 := by
  have hpoin := h10_poincare_ineq_2D hL e.2
  have hnorm : ‖e‖ ^ 2 ≤
      (1 + L ^ 2) * (‖h1CoordLp2 L 1 e.1.1‖ ^ 2 + ‖h1CoordLp2 L 2 e.1.1‖ ^ 2) := by
    change ‖e.1.1‖ ^ 2 ≤ _
    rw [norm_sq_H1Ambient2_eq_sum L e.1.1]
    linarith
  have hbilin : c_min * (‖h1CoordLp2 L 1 e.1.1‖ ^ 2 + ‖h1CoordLp2 L 2 e.1.1‖ ^ 2) ≤
      h1IsoBilin2 L γ e.1 e.1 := by
    rw [norm_sq_h1CoordLp2, norm_sq_h1CoordLp2]
    have hi1 : Integrable (fun z => (e.1.1 z 1) ^ 2) (μBox2 L) := by
      refine (Lp.memLp (h1CoordLp2 L 1 e.1.1)).norm.integrable_sq.congr ?_
      filter_upwards [h1CoordLp2_coeFn L 1 e.1.1] with z hz
      rw [hz, Real.norm_eq_abs, sq_abs]
    have hi2 : Integrable (fun z => (e.1.1 z 2) ^ 2) (μBox2 L) := by
      refine (Lp.memLp (h1CoordLp2 L 2 e.1.1)).norm.integrable_sq.congr ?_
      filter_upwards [h1CoordLp2_coeFn L 2 e.1.1] with z hz
      rw [hz, Real.norm_eq_abs, sq_abs]
    rw [← integral_add hi1 hi2, ← integral_const_mul]
    have hiB : Integrable (fun z => γ z * (e.1.1 z 1 * e.1.1 z 1 + e.1.1 z 2 * e.1.1 z 2))
        (μBox2 L) := by
      have hi := MeasureTheory.L2.integrable_inner (𝕜 := ℝ) e.1.1
        (mulIsoGrad2 hc_min hγ_cont hbnd e.1.1)
      refine hi.congr ?_
      filter_upwards [mulIsoGrad2_coeFn hc_min hγ_cont hbnd e.1.1] with z hz
      rw [hz, EuclideanSpace.inner_eq_star_dotProduct]
      simp only [star_trivial, dotProduct, Fin.sum_univ_three, isoGradVec2,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring
    refine integral_mono_ae ((hi1.add hi2).const_mul c_min) hiB (Eventually.of_forall fun z => ?_)
    have hnn : 0 ≤ (e.1.1 z 1) ^ 2 + (e.1.1 z 2) ^ 2 := by positivity
    nlinarith [(hbnd z).1]
  have hden : 0 < 1 + L ^ 2 := by positivity
  rw [div_mul_eq_mul_div, div_le_iff₀ hden]
  nlinarith

/-- **Proved 2D Lax–Milgram Weak Dirichlet Solver on `H¹(box2C L)`:**
for EVERY trace `g ∈ H1Box2 L`, constructs the unique `u_g ∈ H1Box2 L` such that
`u_g - g ∈ H10Box2 L hL` and `∀ e ∈ H10Box2 L hL, h1IsoBilin2 L γ u_g e = 0`. -/
theorem weakIsoDirichletLift2D_exists_unique {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (g : H1Box2 L) :
    ∃! u : H1Box2 L, u - g ∈ H10Box2 L hL ∧ ∀ e ∈ H10Box2 L hL, h1IsoBilin2 L γ u e = 0 := by
  have hC_pos : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd 0).1.trans (hbnd 0).2)
  have hα : 0 < c_min / (1 + L ^ 2) := div_pos hc_min (by positivity)
  let B_lin : H10Box2 L hL →ₗ[ℝ] H10Box2 L hL →ₗ[ℝ] ℝ :=
    { toFun := fun u =>
        { toFun := fun v => h1IsoBilin2 L γ u.1 v.1
          map_add' := fun v₁ v₂ => h1IsoBilin2_add_right hc_min hγ_cont hbnd u.1 v₁.1 v₂.1
          map_smul' := fun c v => by
            rw [Submodule.coe_smul, h1IsoBilin2_symm, h1IsoBilin2_smul_left hc_min hγ_cont hbnd,
              h1IsoBilin2_symm, RingHom.id_apply, smul_eq_mul] }
      map_add' := fun u₁ u₂ => by
        ext v; exact h1IsoBilin2_add_left hc_min hγ_cont hbnd u₁.1 u₂.1 v.1
      map_smul' := fun c u => by
        ext v; exact h1IsoBilin2_smul_left hc_min hγ_cont hbnd c u.1 v.1 }
  let B : H10Box2 L hL →L[ℝ] H10Box2 L hL →L[ℝ] ℝ :=
    LinearMap.mkContinuous₂ B_lin C_max fun u v => by
      rw [Real.norm_eq_abs]; exact h1IsoBilin2_bound hc_min hγ_cont hbnd u.1 v.1
  let ℓ_lin : H10Box2 L hL →ₗ[ℝ] ℝ :=
    { toFun := fun v => -h1IsoBilin2 L γ g v.1
      map_add' := fun v₁ v₂ => by
        rw [Submodule.coe_add, h1IsoBilin2_add_right hc_min hγ_cont hbnd]; ring
      map_smul' := fun c v => by
        rw [Submodule.coe_smul, h1IsoBilin2_symm, h1IsoBilin2_smul_left hc_min hγ_cont hbnd,
          h1IsoBilin2_symm, RingHom.id_apply, smul_eq_mul]; ring }
  let ℓ : StrongDual ℝ (H10Box2 L hL) :=
    LinearMap.mkContinuous ℓ_lin (C_max * ‖g‖) fun v => by
      change |-h1IsoBilin2 L γ g v.1| ≤ C_max * ‖g‖ * ‖v‖
      rw [abs_neg]; exact h1IsoBilin2_bound hc_min hγ_cont hbnd g v.1
  obtain ⟨w, hw, hw_uniq⟩ := hilbert_lax_milgram_exists_unique hα hC_pos B
    (fun u v => h1IsoBilin2_bound hc_min hγ_cont hbnd u.1 v.1)
    (fun u => h1IsoBilin2_coercive_H10 hL hc_min hγ_cont hbnd u) ℓ
  refine ⟨g + w.1, ⟨by simp [w.2], fun e he => ?_⟩, ?_⟩
  · have h := hw ⟨e, he⟩
    change h1IsoBilin2 L γ w.1 e = -h1IsoBilin2 L γ g e at h
    rw [h1IsoBilin2_add_left hc_min hγ_cont hbnd, h]; ring
  · rintro u ⟨hu_sub, hu_orth⟩
    have hw' : (⟨u - g, hu_sub⟩ : H10Box2 L hL) = w := hw_uniq ⟨u - g, hu_sub⟩ fun v => by
      change h1IsoBilin2 L γ (u - g) v.1 = -h1IsoBilin2 L γ g v.1
      rw [h1IsoBilin2_symm, h1IsoBilin2_sub_right hc_min hγ_cont hbnd,
        h1IsoBilin2_symm, hu_orth v.1 v.2, h1IsoBilin2_symm]; ring
    have hval : u - g = w.1 := congrArg Subtype.val hw'
    exact eq_add_of_sub_eq' hval

/-- Canonical weak `γ`-harmonic Dirichlet lift `g ↦ u_g` on `H1Box2 L`. -/
noncomputable def weakIsoDirichletLift2D {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (g : H1Box2 L) : H1Box2 L :=
  Classical.choose (weakIsoDirichletLift2D_exists_unique hL hc_min hγ_cont hbnd g)

lemma weakIsoDirichletLift2D_spec {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (g : H1Box2 L) :
    weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g - g ∈ H10Box2 L hL ∧
      ∀ e ∈ H10Box2 L hL,
        h1IsoBilin2 L γ (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g) e = 0 :=
  (Classical.choose_spec (weakIsoDirichletLift2D_exists_unique hL hc_min hγ_cont hbnd g)).1

lemma weakIsoDirichletLift2D_unique {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    {g u : H1Box2 L} (hsub : u - g ∈ H10Box2 L hL)
    (horth : ∀ e ∈ H10Box2 L hL, h1IsoBilin2 L γ u e = 0) :
    u = weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g :=
  (Classical.choose_spec (weakIsoDirichletLift2D_exists_unique hL hc_min hγ_cont hbnd g)).2 u
    ⟨hsub, horth⟩

lemma weakIsoDirichletLift2D_add {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (g₁ g₂ : H1Box2 L) :
    weakIsoDirichletLift2D hL hc_min hγ_cont hbnd (g₁ + g₂) =
      weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g₁ +
        weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g₂ := by
  symm
  refine weakIsoDirichletLift2D_unique hL hc_min hγ_cont hbnd ?_ ?_
  · have h1 := (weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g₁).1
    have h2 := (weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g₂).1
    have heq : weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g₁ +
        weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g₂ - (g₁ + g₂) =
        (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g₁ - g₁) +
          (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g₂ - g₂) := by abel
    rw [heq]; exact (H10Box2 L hL).add_mem h1 h2
  · intro e he
    rw [h1IsoBilin2_add_left hc_min hγ_cont hbnd,
      (weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g₁).2 e he,
      (weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g₂).2 e he, add_zero]

lemma weakIsoDirichletLift2D_smul {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (c : ℝ) (g : H1Box2 L) :
    weakIsoDirichletLift2D hL hc_min hγ_cont hbnd (c • g) =
      c • weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g := by
  symm
  refine weakIsoDirichletLift2D_unique hL hc_min hγ_cont hbnd ?_ ?_
  · have h1 := (weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g).1
    have heq : c • weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g - c • g =
        c • (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g - g) := (smul_sub c _ g).symm
    rw [heq]; exact (H10Box2 L hL).smul_mem c h1
  · intro e he
    rw [h1IsoBilin2_smul_left hc_min hγ_cont hbnd,
      (weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g).2 e he, mul_zero]

lemma weakIsoDirichletLift2D_norm_le {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (g : H1Box2 L) :
    ‖weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g‖ ≤
      (1 + C_max * (1 + L ^ 2) / c_min) * ‖g‖ := by
  have hC : 0 ≤ C_max := hc_min.le.trans ((hbnd 0).1.trans (hbnd 0).2)
  set u := weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g
  obtain ⟨hsub, horth⟩ := weakIsoDirichletLift2D_spec hL hc_min hγ_cont hbnd g
  set w : H10Box2 L hL := ⟨u - g, hsub⟩
  have hcoerc := h1IsoBilin2_coercive_H10 hL hc_min hγ_cont hbnd w
  have heq : h1IsoBilin2 L γ w.1 w.1 = -h1IsoBilin2 L γ g w.1 := by
    have h0 := horth w.1 w.2
    change h1IsoBilin2 L γ u w.1 = 0 at h0
    have hwg : u = g + w.1 := by dsimp only [w]; abel
    rw [hwg, h1IsoBilin2_add_left hc_min hγ_cont hbnd] at h0
    linarith
  have hbd : h1IsoBilin2 L γ w.1 w.1 ≤ C_max * ‖g‖ * ‖w‖ := by
    rw [heq]
    exact (neg_le_abs _).trans (h1IsoBilin2_bound hc_min hγ_cont hbnd g w.1)
  have hw_le : ‖w‖ ≤ (C_max * (1 + L ^ 2) / c_min) * ‖g‖ := by
    have hα : 0 < c_min / (1 + L ^ 2) := div_pos hc_min (by positivity)
    by_cases hw0 : ‖w‖ = 0
    · rw [hw0]; positivity
    · have hw_pos : 0 < ‖w‖ := lt_of_le_of_ne (norm_nonneg w) (Ne.symm hw0)
      have h1 : (c_min / (1 + L ^ 2)) * ‖w‖ ≤ C_max * ‖g‖ := by nlinarith
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity : 0 < 1 + L ^ 2)] at h1
      rw [mul_comm, ← mul_div_assoc, le_div_iff₀ hc_min]
      linarith
  have hu_tri : ‖u‖ ≤ ‖g‖ + ‖w‖ := by
    have hwg : u = g + w.1 := by dsimp only [w]; abel
    calc ‖u‖ = ‖g + w.1‖ := congrArg norm hwg
      _ ≤ ‖g‖ + ‖w.1‖ := norm_add_le _ _
  linarith

/-- Weak conormal Dirichlet-to-Neumann pairing `⟨Λ_γ g, h⟩ = B_γ(u_g, h)` on `H1Box2 L`. -/
noncomputable def weakIsoDtNPairing2D {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (g h : H1Box2 L) : ℝ :=
  h1IsoBilin2 L γ (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g) h

/-- For fixed `h`, `g ↦ weakIsoDtNPairing2D ... g h` is a continuous linear functional. -/
noncomputable def weakIsoDtNPairing2D_clm_left {L c_min C_max : ℝ} (hL : 0 < L)
    (hc_min : 0 < c_min) {γ : ℂ → ℝ} (hγ_cont : Continuous γ)
    (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) (h : H1Box2 L) : StrongDual ℝ (H1Box2 L) :=
  let L_lin : H1Box2 L →ₗ[ℝ] ℝ :=
    { toFun := fun g => weakIsoDtNPairing2D hL hc_min hγ_cont hbnd g h
      map_add' := fun g₁ g₂ => by
        unfold weakIsoDtNPairing2D
        rw [weakIsoDirichletLift2D_add, h1IsoBilin2_add_left hc_min hγ_cont hbnd]
      map_smul' := fun c g => by
        unfold weakIsoDtNPairing2D
        rw [weakIsoDirichletLift2D_smul, h1IsoBilin2_smul_left hc_min hγ_cont hbnd,
          RingHom.id_apply, smul_eq_mul] }
  LinearMap.mkContinuous L_lin
    (C_max * (1 + C_max * (1 + L ^ 2) / c_min) * ‖h‖) fun g => by
      have hC : 0 ≤ C_max := hc_min.le.trans ((hbnd 0).1.trans (hbnd 0).2)
      rw [Real.norm_eq_abs]
      change |h1IsoBilin2 L γ (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g) h| ≤ _
      calc |h1IsoBilin2 L γ (weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g) h|
          ≤ C_max * ‖weakIsoDirichletLift2D hL hc_min hγ_cont hbnd g‖ * ‖h‖ :=
            h1IsoBilin2_bound hc_min hγ_cont hbnd _ h
        _ ≤ C_max * ((1 + C_max * (1 + L ^ 2) / c_min) * ‖g‖) * ‖h‖ := by
            gcongr; exact weakIsoDirichletLift2D_norm_le hL hc_min hγ_cont hbnd g
        _ = C_max * (1 + C_max * (1 + L ^ 2) / c_min) * ‖h‖ * ‖g‖ := by ring

/-- **Non-Vacuous Weak `H¹(box2C L)` Conormal DtN Equality on `C²` Boundary Traces:**
two elliptic conductivities `γ₁, γ₂` have equal weak `H¹` DtN maps iff their weak conormal
pairings `⟨Λ_{γ_k} g, h⟩` agree for all `C²` boundary traces `g, h : ℂ → ℝ`. -/
def HasEqualWeakH1DtN2D {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max)
    (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max) : Prop :=
  ∀ (g h : ℂ → ℝ) (hg : ContDiff ℝ 2 g) (hh : ContDiff ℝ 2 h),
    weakIsoDtNPairing2D hL hc_min hγ₁_cont hbnd₁
      (embH1Box2 L hL g (hg.of_le (by norm_num)))
      (embH1Box2 L hL h (hh.of_le (by norm_num))) =
    weakIsoDtNPairing2D hL hc_min hγ₂_cont hbnd₂
      (embH1Box2 L hL g (hg.of_le (by norm_num)))
      (embH1Box2 L hL h (hh.of_le (by norm_num)))

theorem hasEqualWeakH1DtN2D_refl {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    HasEqualWeakH1DtN2D hL hc_min hγ_cont hγ_cont hbnd hbnd :=
  fun _ _ _ _ => rfl

/-- Corner squared-distance trace `z ↦ (z.re - L/2)² + (z.im - L/2)²` on the 2D square. -/
noncomputable def cornerSqTrace2D (L : ℝ) (z : ℂ) : ℝ :=
  (z.re - L / 2) ^ 2 + (z.im - L / 2) ^ 2

lemma contDiff_cornerSqTrace2D (L : ℝ) : ContDiff ℝ 2 (cornerSqTrace2D L) :=
  ((Complex.reCLM.contDiff.sub contDiff_const).pow 2).add
    ((Complex.imCLM.contDiff.sub contDiff_const).pow 2)

/-- **Non-Vacuity Witness (2D Corner Trace):** the corner trace `cornerSqTrace2D L` (which admits
NO globally `C²` solution on the square!) admits a unique weak `γ`-harmonic `H¹(box2C L)`
Dirichlet solution for EVERY continuous uniformly elliptic `γ`. -/
theorem corner_trace_dirichlet_solvable_2D {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ∃! u : H1Box2 L,
      u - embH1Box2 L hL (cornerSqTrace2D L)
          ((contDiff_cornerSqTrace2D L).of_le (by norm_num)) ∈ H10Box2 L hL ∧
      ∀ e ∈ H10Box2 L hL, h1IsoBilin2 L γ u e = 0 :=
  weakIsoDirichletLift2D_exists_unique hL hc_min hγ_cont hbnd _

end BoxSobolev2D

/-! ## Section 2: Interior `L² → H¹` Regularity via Mollification, Caccioppoli & Banach–Alaoglu -/

section InteriorH1Regularity2D

/-- Directional derivative of convolution with a smooth compactly supported real kernel. -/
private lemma fderiv_convolution_lsmul_apply {φ : ℂ → ℝ} (hcf : HasCompactSupport φ)
    (hφ : ContDiff ℝ 1 φ) {g : ℂ → ℂ} (hg : LocallyIntegrable g volume) (v x : ℂ) :
    fderiv ℝ (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) x v =
      ((fun t => fderiv ℝ φ t v) ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) x := by
  have hd := hcf.hasFDerivAt_convolution_left (ContinuousLinearMap.lsmul ℝ ℝ) hφ hg x
  rw [hd.fderiv]
  have hce := (hcf.fderiv ℝ).convolutionExists_left
    ((ContinuousLinearMap.lsmul ℝ ℝ).precompL ℂ) (hφ.continuous_fderiv one_ne_zero) hg x
  have hcomm := (ContinuousLinearMap.apply ℝ ℂ v).integral_comp_comm hce
  simpa [MeasureTheory.convolution_def] using hcomm.symm

private lemma iteratedFDeriv_two_convolution_lsmul {φ : ℂ → ℝ} (hcf : HasCompactSupport φ)
    (hφ : ContDiff ℝ 2 φ) {g : ℂ → ℂ} (hgloc : LocallyIntegrable g volume) (v z : ℂ) :
    iteratedFDeriv ℝ 2 (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z ![v, v] =
      ((fun t => iteratedFDeriv ℝ 2 φ t ![v, v]) ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z := by
  have hconv_c2 : ContDiff ℝ 2 (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) :=
    hcf.contDiff_convolution_left (ContinuousLinearMap.lsmul ℝ ℝ) hφ hgloc
  have h1 :
      fderiv ℝ (fun w => fderiv ℝ (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) w v) z v =
      iteratedFDeriv ℝ 2 (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z ![v, v] := by
    rw [(hasFDerivAt_fderiv_apply hconv_c2 z v).fderiv]
    simp [iteratedFDeriv_two_apply]
  have h2 : ∀ t, fderiv ℝ (fun w => fderiv ℝ φ w v) t v = iteratedFDeriv ℝ 2 φ t ![v, v] := by
    intro t
    have hd : DifferentiableAt ℝ (fderiv ℝ φ) t :=
      (hφ.fderiv_right (m := 1) le_rfl).differentiable one_ne_zero t
    have hcomp : HasFDerivAt (fun w => fderiv ℝ φ w v)
        ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ φ) t)) t :=
      (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp t hd.hasFDerivAt
    rw [hcomp.fderiv]; simp [iteratedFDeriv_two_apply]
  have hfn : (fun w => fderiv ℝ (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) w v) =
      (fun t => fderiv ℝ φ t v) ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g :=
    funext fun w => fderiv_convolution_lsmul_apply hcf (hφ.of_le (by norm_num)) hgloc v w
  rw [← h1, hfn]
  have hφv_c1 : ContDiff ℝ 1 (fun t => fderiv ℝ φ t v) :=
    (hφ.fderiv_right (m := 1) le_rfl).clm_apply contDiff_const
  rw [fderiv_convolution_lsmul_apply (hcf.fderiv_apply (𝕜 := ℝ) v) hφv_c1 hgloc v z]
  simp_rw [h2]

private lemma laplacian_convolution_lsmul {φ : ℂ → ℝ} (hcf : HasCompactSupport φ)
    (hφ : ContDiff ℝ 2 φ) {g : ℂ → ℂ} (hgloc : LocallyIntegrable g volume) (z : ℂ) :
    Δ (φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z = ∫ y, Δ φ (z - y) • g y := by
  rw [InnerProductSpace.laplacian_eq_iteratedFDeriv_complexPlane]
  dsimp only
  rw [iteratedFDeriv_two_convolution_lsmul hcf hφ hgloc 1 z,
    iteratedFDeriv_two_convolution_lsmul hcf hφ hgloc Complex.I z]
  have h1c : Continuous (fun t => iteratedFDeriv ℝ 2 φ t ![1, 1]) :=
    (hφ.continuous_iteratedFDeriv le_rfl).eval_const _
  have hIc : Continuous (fun t => iteratedFDeriv ℝ 2 φ t ![Complex.I, Complex.I]) :=
    (hφ.continuous_iteratedFDeriv le_rfl).eval_const _
  have h1s : HasCompactSupport (fun t => iteratedFDeriv ℝ 2 φ t ![1, 1]) :=
    (hcf.iteratedFDeriv (𝕜 := ℝ) 2).comp_left
      (g := fun L : ContinuousMultilinearMap ℝ (fun _ : Fin 2 => ℂ) ℝ => L ![1, 1]) rfl
  have hIs : HasCompactSupport (fun t => iteratedFDeriv ℝ 2 φ t ![Complex.I, Complex.I]) :=
    (hcf.iteratedFDeriv (𝕜 := ℝ) 2).comp_left
      (g := fun L : ContinuousMultilinearMap ℝ (fun _ : Fin 2 => ℂ) ℝ => L ![Complex.I, Complex.I])
      rfl
  have he1 := h1s.convolutionExists_left (ContinuousLinearMap.lsmul ℝ ℝ) h1c hgloc z
  have heI := hIs.convolutionExists_left (ContinuousLinearMap.lsmul ℝ ℝ) hIc hgloc z
  have hadd :
      ((fun t => iteratedFDeriv ℝ 2 φ t ![1, 1]) ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z +
      ((fun t => iteratedFDeriv ℝ 2 φ t ![Complex.I, Complex.I])
        ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z =
      (Δ φ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g) z := by
    rw [MeasureTheory.convolution_def, MeasureTheory.convolution_def, MeasureTheory.convolution_def,
      ← integral_add he1 heI]
    refine integral_congr_ae (Eventually.of_forall fun t => ?_)
    simp only [ContinuousLinearMap.lsmul_apply]
    rw [InnerProductSpace.laplacian_eq_iteratedFDeriv_complexPlane, add_smul]
  rw [hadd, convolution_lsmul_swap]

/-- **Exact Pointwise Laplacian of Mollification:**
`Δ (mollify ε hε g) z = ∫ y, Δ (moll ε hε) (z - y) * g y` for every `g ∈ L²(ℂ)`. -/
theorem laplacian_mollify {ε : ℝ} (hε : 0 < ε) {g : ℂ → ℂ} (hg : MemLp g 2 volume) (z : ℂ) :
    Δ (mollify ε hε g) z = ∫ y, Δ (moll ε hε) (z - y) * g y := by
  have hconv_eq : mollify ε hε g =
      ((bump ε hε).normed volume) ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] g :=
    funext (mollify_eq_convolution hε g)
  have hφ2 : ContDiff ℝ 2 ((bump ε hε).normed volume) := (bump ε hε).contDiff_normed
  rw [hconv_eq, laplacian_convolution_lsmul (bump ε hε).hasCompactSupport_normed hφ2
    (hg.locallyIntegrable one_le_two) z]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  have hΔm : Δ (moll ε hε) (z - y) = (Δ ((bump ε hε).normed volume) (z - y) : ℂ) := by
    have hcomp : moll ε hε = Complex.ofRealCLM ∘ ((bump ε hε).normed volume) := rfl
    rw [hcomp, hφ2.contDiffAt.laplacian_CLM_comp_left]; rfl
  dsimp only
  rw [hΔm, Complex.real_smul]

/-- **2D Caccioppoli Inequality on `box2C L`:**
for any `C²` real function `w : ℂ → ℝ` and continuous `g : ℂ → ℝ` in `L²(ℂ)` satisfying
`Δ w z = -g z` on `Metric.closedBall 0 (7 * L / 8)`, there is a uniform constant `C_L ≥ 0`
(depending ONLY on `L`) such that
`∫_{box2C L} (w² + (∂_x w)² + (∂_y w)²) ≤ C_L * (∫_ℂ w²) + ∫_ℂ g²`. -/
theorem caccioppoli_2D {L : ℝ} (hL : 0 < L) :
    ∃ C_L : ℝ, 0 ≤ C_L ∧
      ∀ {w g : ℂ → ℝ}, ContDiff ℝ 2 w → Continuous g →
        MemLp w 2 volume → MemLp g 2 volume →
        (∀ z ∈ Metric.closedBall (0 : ℂ) (7 * L / 8), Δ w z = -g z) →
        ∫ z in box2C L, (w z ^ 2 + d2C 0 w z ^ 2 + d2C 1 w z ^ 2) ≤
          C_L * (∫ z, w z ^ 2) + ∫ z, g z ^ 2 := by
  let η : ContDiffBump (0 : ℂ) := ⟨3 * L / 4, 7 * L / 8, by positivity, by linarith⟩
  have hη_c1 : ContDiff ℝ 1 (η : ℂ → ℝ) := η.contDiff
  have hη_supp : HasCompactSupport (η : ℂ → ℝ) := η.hasCompactSupport
  have hη_tsupp : tsupport (η : ℂ → ℝ) ⊆ Metric.closedBall (0 : ℂ) (7 * L / 8) := by
    rw [η.tsupport_eq]
  have hgrad_c : Continuous (fun z : ℂ => d2C 0 η z ^ 2 + d2C 1 η z ^ 2) :=
    ((continuous_d2C hη_c1 0).pow 2).add ((continuous_d2C hη_c1 1).pow 2)
  have hgrad_supp : HasCompactSupport (fun z : ℂ => d2C 0 η z ^ 2 + d2C 1 η z ^ 2) :=
    ((hη_supp.mono' ((subset_tsupport _).trans (tsupport_d2C_subset η 0))).comp_left
      (g := fun x : ℝ => x ^ 2) (by simp)).add
      ((hη_supp.mono' ((subset_tsupport _).trans (tsupport_d2C_subset η 1))).comp_left
        (g := fun x : ℝ => x ^ 2) (by simp))
  obtain ⟨M_η, hM_η⟩ := hgrad_c.bounded_above_of_compact_support hgrad_supp
  set M : ℝ := max M_η 0
  have hM_nn : 0 ≤ M := le_max_right _ _
  have hM_bd : ∀ z : ℂ, d2C 0 η z ^ 2 + d2C 1 η z ^ 2 ≤ M := fun z => by
    have h := hM_η z
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)] at h
    exact h.trans (le_max_left _ _)
  refine ⟨4 * M + 2, by positivity, fun {w g} hw hg hwm hgm hpde => ?_⟩
  have hw1 : ContDiff ℝ 1 w := hw.of_le (by norm_num)
  have hη2_c1 : ContDiff ℝ 1 (fun z => η z ^ 2 * w z) := (hη_c1.pow 2).mul hw1
  have hη2_sq_supp : HasCompactSupport (fun z => η z ^ 2) :=
    hη_supp.comp_left (g := fun x : ℝ => x ^ 2) (by simp)
  have hη2_supp : HasCompactSupport (fun z => η z ^ 2 * w z) := hη2_sq_supp.mul_right
  have hibp : ∀ j : Fin 2,
      ∫ z, (η z ^ 2 * w z) * d2C j (d2C j w) z =
        -∫ z, d2C j (fun t => η t ^ 2 * w t) z * d2C j w z := fun j => by
    have hdj : ContDiff ℝ 1 (d2C j w) := contDiff_d2C (n := 1) hw j
    have h1i : Integrable (fun z => fderiv ℝ (fun t => η t ^ 2 * w t) z (dir2C j) * d2C j w z)
        volume :=
      ((continuous_d2C hη2_c1 j).mul hdj.continuous).integrable_of_hasCompactSupport
        ((hη2_supp.mono' ((subset_tsupport _).trans (tsupport_d2C_subset _ j))).mul_right)
    have h2i : Integrable (fun z => (η z ^ 2 * w z) * fderiv ℝ (d2C j w) z (dir2C j)) volume :=
      ((hη2_c1.continuous).mul (continuous_d2C hdj j)).integrable_of_hasCompactSupport
        hη2_supp.mul_right
    have h3i : Integrable (fun z => (η z ^ 2 * w z) * d2C j w z) volume :=
      (hη2_c1.continuous.mul hdj.continuous).integrable_of_hasCompactSupport hη2_supp.mul_right
    exact integral_mul_fderiv_eq_neg_fderiv_mul_of_integrable (μ := volume)
      (f := fun t => η t ^ 2 * w t) (g := d2C j w) (v := dir2C j) h1i h2i h3i
      (fun z _ => hη2_c1.differentiable one_ne_zero z)
      (fun z _ => hdj.differentiable one_ne_zero z)
  have hΔ_id : ∫ z, η z ^ 2 * w z * g z =
      ∫ z, (d2C 0 (fun t => η t ^ 2 * w t) z * d2C 0 w z +
            d2C 1 (fun t => η t ^ 2 * w t) z * d2C 1 w z) := by
    have hlhs : ∫ z, η z ^ 2 * w z * g z = -∫ z, η z ^ 2 * w z * Δ w z := by
      rw [← integral_neg]
      refine integral_congr_ae (Eventually.of_forall fun z => ?_)
      by_cases hz : z ∈ Metric.closedBall (0 : ℂ) (7 * L / 8)
      · dsimp only; rw [hpde z hz]; ring
      · have h0 : η z = 0 := image_eq_zero_of_notMem_tsupport fun h => hz (hη_tsupp h)
        simp [h0]
    have hsplit : ∫ z, η z ^ 2 * w z * Δ w z =
        (∫ z, (η z ^ 2 * w z) * d2C 0 (d2C 0 w) z) +
        (∫ z, (η z ^ 2 * w z) * d2C 1 (d2C 1 w) z) := by
      have hi : ∀ j : Fin 2, Integrable (fun z => (η z ^ 2 * w z) * d2C j (d2C j w) z) volume :=
        fun j =>
          (hη2_c1.continuous.mul
            (continuous_d2C (contDiff_d2C (n := 1) hw j) j)).integrable_of_hasCompactSupport
            hη2_supp.mul_right
      rw [← integral_add (hi 0) (hi 1)]
      refine integral_congr_ae (Eventually.of_forall fun z => ?_)
      dsimp only; rw [laplacian_real_eq_sum_d2C hw z]; ring
    have hi_rhs : ∀ j : Fin 2,
        Integrable (fun z => d2C j (fun t => η t ^ 2 * w t) z * d2C j w z) volume := fun j =>
      ((continuous_d2C hη2_c1 j).mul (continuous_d2C hw1 j)).integrable_of_hasCompactSupport
        ((hη2_supp.mono' ((subset_tsupport _).trans (tsupport_d2C_subset _ j))).mul_right)
    rw [hlhs, hsplit, hibp 0, hibp 1, integral_add (hi_rhs 0) (hi_rhs 1)]; ring
  have hd_prod : ∀ (j : Fin 2) (z : ℂ),
      d2C j (fun t => η t ^ 2 * w t) z =
        η z ^ 2 * d2C j w z + 2 * η z * d2C j η z * w z := fun j z => by
    rw [d2C_mul ((hη_c1.pow 2).differentiable one_ne_zero z) (hw1.differentiable one_ne_zero z) j]
    have hsq : d2C j (fun t => η t ^ 2) z = 2 * η z * d2C j η z := by
      have hmul : (fun t => η t ^ 2) = fun t => η t * η t := funext fun t => sq (η t)
      rw [hmul, d2C_mul (hη_c1.differentiable one_ne_zero z)
        (hη_c1.differentiable one_ne_zero z) j]; ring
    rw [hsq]
  have hpt_alg : ∀ z : ℂ,
      (1 / 2 : ℝ) * (η z ^ 2 * (d2C 0 w z ^ 2 + d2C 1 w z ^ 2)) ≤
        (d2C 0 (fun t => η t ^ 2 * w t) z * d2C 0 w z +
         d2C 1 (fun t => η t ^ 2 * w t) z * d2C 1 w z) +
        2 * M * w z ^ 2 := fun z => by
    rw [hd_prod 0 z, hd_prod 1 z]
    have h0 : 0 ≤ ((1 / Real.sqrt 2) * (η z * d2C 0 w z) +
        Real.sqrt 2 * (d2C 0 η z * w z)) ^ 2 := sq_nonneg _
    have h1 : 0 ≤ ((1 / Real.sqrt 2) * (η z * d2C 1 w z) +
        Real.sqrt 2 * (d2C 1 η z * w z)) ^ 2 := sq_nonneg _
    have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hinv : (1 / Real.sqrt 2) ^ 2 = 1 / 2 := by rw [div_pow, one_pow, hs2]
    have hcr : (1 / Real.sqrt 2) * Real.sqrt 2 = 1 :=
      one_div_mul_cancel (Real.sqrt_pos.mpr (by norm_num)).ne'
    have h0' : (1 / 2 : ℝ) * (η z ^ 2 * d2C 0 w z ^ 2) - 2 * d2C 0 η z ^ 2 * w z ^ 2 ≤
        (η z ^ 2 * d2C 0 w z + 2 * η z * d2C 0 η z * w z) * d2C 0 w z := by
      have : ((1 / Real.sqrt 2) * (η z * d2C 0 w z) + Real.sqrt 2 * (d2C 0 η z * w z)) ^ 2 =
          (1 / 2) * (η z ^ 2 * d2C 0 w z ^ 2) + 2 * η z * d2C 0 η z * w z * d2C 0 w z +
          2 * d2C 0 η z ^ 2 * w z ^ 2 := by
        calc _ = (1 / Real.sqrt 2) ^ 2 * (η z ^ 2 * d2C 0 w z ^ 2) +
              2 * ((1 / Real.sqrt 2) * Real.sqrt 2) * (η z * d2C 0 η z * w z * d2C 0 w z) +
              Real.sqrt 2 ^ 2 * (d2C 0 η z ^ 2 * w z ^ 2) := by ring
          _ = _ := by rw [hinv, hcr, hs2]; ring
      linarith
    have h1' : (1 / 2 : ℝ) * (η z ^ 2 * d2C 1 w z ^ 2) - 2 * d2C 1 η z ^ 2 * w z ^ 2 ≤
        (η z ^ 2 * d2C 1 w z + 2 * η z * d2C 1 η z * w z) * d2C 1 w z := by
      have : ((1 / Real.sqrt 2) * (η z * d2C 1 w z) + Real.sqrt 2 * (d2C 1 η z * w z)) ^ 2 =
          (1 / 2) * (η z ^ 2 * d2C 1 w z ^ 2) + 2 * η z * d2C 1 η z * w z * d2C 1 w z +
          2 * d2C 1 η z ^ 2 * w z ^ 2 := by
        calc _ = (1 / Real.sqrt 2) ^ 2 * (η z ^ 2 * d2C 1 w z ^ 2) +
              2 * ((1 / Real.sqrt 2) * Real.sqrt 2) * (η z * d2C 1 η z * w z * d2C 1 w z) +
              Real.sqrt 2 ^ 2 * (d2C 1 η z ^ 2 * w z ^ 2) := by ring
          _ = _ := by rw [hinv, hcr, hs2]; ring
      linarith
    have hMz := mul_le_mul_of_nonneg_right (hM_bd z) (sq_nonneg (w z))
    linarith
  have hw2i : Integrable (fun z => w z ^ 2) volume := by
    simpa [Real.norm_eq_abs, sq_abs] using hwm.norm.integrable_sq
  have hg2i : Integrable (fun z => g z ^ 2) volume := by
    simpa [Real.norm_eq_abs, sq_abs] using hgm.norm.integrable_sq
  have hgrad_i : Integrable (fun z => η z ^ 2 * (d2C 0 w z ^ 2 + d2C 1 w z ^ 2)) volume :=
    ((hη_c1.continuous.pow 2).mul
      (((continuous_d2C hw1 0).pow 2).add ((continuous_d2C hw1 1).pow 2)))
      |>.integrable_of_hasCompactSupport hη2_sq_supp.mul_right
  have hmid_i : Integrable (fun z =>
      d2C 0 (fun t => η t ^ 2 * w t) z * d2C 0 w z +
      d2C 1 (fun t => η t ^ 2 * w t) z * d2C 1 w z) volume :=
    (((continuous_d2C hη2_c1 0).mul (continuous_d2C hw1 0)).integrable_of_hasCompactSupport
      ((hη2_supp.mono' ((subset_tsupport _).trans (tsupport_d2C_subset _ 0))).mul_right)).add
    (((continuous_d2C hη2_c1 1).mul (continuous_d2C hw1 1)).integrable_of_hasCompactSupport
      ((hη2_supp.mono' ((subset_tsupport _).trans (tsupport_d2C_subset _ 1))).mul_right))
  have hstep1 : (1 / 2 : ℝ) * (∫ z, η z ^ 2 * (d2C 0 w z ^ 2 + d2C 1 w z ^ 2)) ≤
      (∫ z, η z ^ 2 * w z * g z) + 2 * M * (∫ z, w z ^ 2) := by
    rw [hΔ_id, ← integral_const_mul, ← integral_const_mul,
      ← integral_add hmid_i (hw2i.const_mul _)]
    exact integral_mono (hgrad_i.const_mul _) (hmid_i.add (hw2i.const_mul _)) hpt_alg
  have hstep2 : ∫ z, η z ^ 2 * w z * g z ≤
      (1 / 2 : ℝ) * (∫ z, w z ^ 2) + (1 / 2 : ℝ) * (∫ z, g z ^ 2) := by
    have hηwg : Integrable (fun z => η z ^ 2 * w z * g z) volume :=
      (hη2_c1.continuous.mul hg).integrable_of_hasCompactSupport hη2_supp.mul_right
    rw [← integral_const_mul (1 / 2 : ℝ) (fun z => w z ^ 2),
      ← integral_const_mul (1 / 2 : ℝ) (fun z => g z ^ 2),
      ← integral_add (hw2i.const_mul _) (hg2i.const_mul _)]
    refine integral_mono hηwg ((hw2i.const_mul _).add (hg2i.const_mul _)) fun z => ?_
    have hηle : η z ^ 2 ≤ 1 := by
      have h0 := η.nonneg' z; have h1 := η.le_one (x := z)
      nlinarith
    have hab : w z * g z ≤ (1 / 2 : ℝ) * w z ^ 2 + (1 / 2 : ℝ) * g z ^ 2 := by
      nlinarith [sq_nonneg (w z - g z)]
    have hab' : -(w z * g z) ≤ (1 / 2 : ℝ) * w z ^ 2 + (1 / 2 : ℝ) * g z ^ 2 := by
      nlinarith [sq_nonneg (w z + g z)]
    have hnn : 0 ≤ (1 / 2 : ℝ) * w z ^ 2 + (1 / 2 : ℝ) * g z ^ 2 := by positivity
    nlinarith [sq_nonneg (η z)]
  have hgrad_box : ∫ z in box2C L, (d2C 0 w z ^ 2 + d2C 1 w z ^ 2) ≤
      ∫ z, η z ^ 2 * (d2C 0 w z ^ 2 + d2C 1 w z ^ 2) := by
    have heq : ∫ z in box2C L, (d2C 0 w z ^ 2 + d2C 1 w z ^ 2) =
        ∫ z in box2C L, η z ^ 2 * (d2C 0 w z ^ 2 + d2C 1 w z ^ 2) := by
      refine setIntegral_congr_fun (measurableSet_box2C L) fun z hz => ?_
      have h1 : η z = 1 := η.one_of_mem_closedBall
        (closedBox2C_subset_closedBall_three_fourths hL (box2C_subset_closedBox2C L hz))
      rw [h1, one_pow, one_mul]
    rw [heq]
    exact setIntegral_le_integral hgrad_i (Eventually.of_forall fun z => by positivity)
  have hw_box : ∫ z in box2C L, w z ^ 2 ≤ ∫ z, w z ^ 2 :=
    setIntegral_le_integral hw2i (Eventually.of_forall fun z => sq_nonneg _)
  have hi_b1 : IntegrableOn (fun z => w z ^ 2) (box2C L) volume :=
    (memLp_two_μBox2_of_continuous L (hw1.continuous.pow 2)).integrable one_le_two
  have hi_b2 : IntegrableOn (fun z => d2C 0 w z ^ 2 + d2C 1 w z ^ 2) (box2C L) volume :=
    (memLp_two_μBox2_of_continuous L
      (((continuous_d2C hw1 0).pow 2).add ((continuous_d2C hw1 1).pow 2))).integrable one_le_two
  have hsum_box : ∫ z in box2C L, (w z ^ 2 + d2C 0 w z ^ 2 + d2C 1 w z ^ 2) =
      (∫ z in box2C L, w z ^ 2) + ∫ z in box2C L, (d2C 0 w z ^ 2 + d2C 1 w z ^ 2) := by
    rw [← integral_add hi_b1 hi_b2]
    exact integral_congr_ae (Eventually.of_forall fun z => by ring)
  rw [hsum_box]
  linarith

/-- **Interior `L² → H¹` Regularity + Smooth Weak-* Cluster Property:**
for any bounded real-valued measurable potential `q z = (qR z : ℂ)` (`|qR z| ≤ Q`) and any
`L²(disc L)` distributional solution `hu : IsWeakSol L (fun z => (qR z : ℂ)) u`, there exist
`U_re, U_im : H1Box2 L` and `C²` sequences `w_re, w_im : ℕ → ℂ → ℝ` such that:
1. `(U_re.1 · 0) =ᵐ[μBox2 L] re u` and `(U_im.1 · 0) =ᵐ[μBox2 L] im u`,
2. every continuous linear functional `F : StrongDual ℝ (H1Box2 L)` vanishing on
   `embH1Box2 L hL (w_re n) _` for all `n` vanishes on `U_re` (and likewise for `U_im`). -/
theorem isWeakSol_mem_H1Box2_with_smooth_cluster {L Q : ℝ} (hL : 0 < L) (hQ : 0 ≤ Q)
    {qR : ℂ → ℝ} (hqm : Measurable qR) (hqb : ∀ z, |qR z| ≤ Q)
    {u : ℂ → ℂ} (hu : IsWeakSol L (fun z => (qR z : ℂ)) u) :
    ∃ (U_re U_im : H1Box2 L) (w_re w_im : ℕ → ℂ → ℝ)
      (hw_re : ∀ n, ContDiff ℝ 2 (w_re n)) (hw_im : ∀ n, ContDiff ℝ 2 (w_im n)),
      ((fun z => U_re.1 z 0) =ᵐ[μBox2 L] fun z => (u z).re) ∧
      ((fun z => U_im.1 z 0) =ᵐ[μBox2 L] fun z => (u z).im) ∧
      (∀ F : StrongDual ℝ (H1Box2 L),
        (∀ n, F (embH1Box2 L hL (w_re n) ((hw_re n).of_le (by norm_num))) = 0) →
        F U_re = 0) ∧
      (∀ F : StrongDual ℝ (H1Box2 L),
        (∀ n, F (embH1Box2 L hL (w_im n) ((hw_im n).of_le (by norm_num))) = 0) →
        F U_im = 0) := by
  have hmD : MeasurableSet (disc L) := Metric.isOpen_ball.measurableSet
  let uE : ℂ → ℂ := (disc L).indicator u
  let fE : ℂ → ℂ := (disc L).indicator (fun z => (qR z : ℂ) * u z)
  have huE : MemLp uE 2 volume := (memLp_indicator_iff_restrict hmD.nullMeasurableSet).mpr hu.1
  have hqu : MemLp (fun z => (qR z : ℂ) * u z) 2 (μD L) := by
    refine (hu.1.const_mul (Q : ℂ)).of_le
      ((Complex.continuous_ofReal.measurable.comp hqm).aestronglyMeasurable.mul
        hu.1.aestronglyMeasurable) (Eventually.of_forall fun z => ?_)
    rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
      Real.norm_eq_abs, abs_of_nonneg hQ]
    exact mul_le_mul_of_nonneg_right (hqb z) (norm_nonneg _)
  have hfE : MemLp fE 2 volume := (memLp_indicator_iff_restrict hmD.nullMeasurableSet).mpr hqu
  let ε : ℕ → ℝ := fun n => L / (16 * ((n : ℝ) + 2))
  have hε : ∀ n, 0 < ε n := fun n => by dsimp only [ε]; positivity
  have hε_lim : Tendsto ε atTop (𝓝 0) := by
    have h1 : Tendsto (fun n : ℕ => 16 * ((n : ℝ) + 2)) atTop atTop :=
      Tendsto.const_mul_atTop (by norm_num : (0 : ℝ) < 16)
        (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
    exact tendsto_const_nhds.div_atTop h1
  let uₙ : ℕ → ℂ → ℂ := fun n => mollify (ε n) (hε n) uE
  let fₙ : ℕ → ℂ → ℂ := fun n => mollify (ε n) (hε n) fE
  have huₙ_c2 : ∀ n, ContDiff ℝ 2 (uₙ n) := fun n => by
    have heq : uₙ n = ((bump (ε n) (hε n)).normed volume)
        ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] uE :=
      funext (mollify_eq_convolution (hε n) uE)
    rw [heq]
    exact (bump (ε n) (hε n)).hasCompactSupport_normed.contDiff_convolution_left
      (ContinuousLinearMap.lsmul ℝ ℝ) ((bump (ε n) (hε n)).contDiff_normed (n := 2))
      (huE.locallyIntegrable one_le_two)
  have hfₙ_c : ∀ n, Continuous (fₙ n) := fun n => by
    have heq : fₙ n = ((bump (ε n) (hε n)).normed volume)
        ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] fE :=
      funext (mollify_eq_convolution (hε n) fE)
    rw [heq]
    exact ((bump (ε n) (hε n)).hasCompactSupport_normed.contDiff_convolution_left
      (ContinuousLinearMap.lsmul ℝ ℝ) ((bump (ε n) (hε n)).contDiff_normed (n := 1))
      (hfE.locallyIntegrable one_le_two) : ContDiff ℝ 1 _).continuous
  have hpde_n : ∀ n, ∀ z ∈ Metric.closedBall (0 : ℂ) (7 * L / 8), Δ (uₙ n) z = -fₙ n z := by
    intro n z hz
    rw [Metric.mem_closedBall, dist_zero_right] at hz
    have hball : Metric.closedBall z (ε n) ⊆ disc L := fun w hw => by
      rw [Metric.mem_closedBall, dist_eq_norm] at hw
      rw [disc, Metric.mem_ball, dist_zero_right]
      have hε_le : ε n ≤ L / 32 := by
        dsimp only [ε]
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]
        have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
        nlinarith
      calc ‖w‖ = ‖(w - z) + z‖ := by congr 1; ring
        _ ≤ ‖w - z‖ + ‖z‖ := norm_add_le _ _
        _ < L := by linarith
    have htest := isTest_moll_sub (ρ := L) (hε n) z hball
    have hweak := hu.2 _ htest.contDiff htest.hasCompactSupport htest.tsupport_subset
    have hΔ_eq : Δ (uₙ n) z = ∫ y, Δ (moll (ε n) (hε n)) (z - y) * u y ∂μD L := by
      rw [laplacian_mollify (hε n) huE z]
      rw [← integral_indicator hmD]
      refine integral_congr_ae (Eventually.of_forall fun y => ?_)
      by_cases hy : y ∈ disc L <;> simp [uE, hy]
    have hf_eq : fₙ n z = ∫ y, moll (ε n) (hε n) (z - y) * ((qR y : ℂ) * u y) ∂μD L := by
      dsimp only [fₙ, mollify, kernelApply, mollKer]
      rw [← integral_indicator hmD]
      refine integral_congr_ae (Eventually.of_forall fun y => ?_)
      by_cases hy : y ∈ disc L <;> simp [fE, hy]
    obtain ⟨CΔ, hCΔ⟩ := exists_bound_laplacian_moll (hε n)
    obtain ⟨Cm, hCm⟩ := exists_bound_moll (hε n)
    have hi1 : Integrable (fun y => u y * Δ (moll (ε n) (hε n)) (z - y)) (μD L) :=
      integrable_mul_of_bound hu.1
        ((continuous_laplacian_moll (hε n)).comp
          (continuous_const.sub continuous_id)).aestronglyMeasurable
        fun y => hCΔ (z - y)
    have hi2 : Integrable (fun y => u y * ((qR y : ℂ) * moll (ε n) (hε n) (z - y))) (μD L) :=
      integrable_mul_of_bound hu.1
        ((Complex.continuous_ofReal.measurable.comp hqm).aestronglyMeasurable.mul
          ((continuous_moll (hε n)).comp
            (continuous_const.sub continuous_id)).aestronglyMeasurable)
        (C := Q * Cm) fun y => by
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
          exact mul_le_mul (hqb y) (hCm (z - y)) (norm_nonneg _) hQ
    have hweak' : ∫ y, (u y * Δ (moll (ε n) (hε n)) (z - y) +
        u y * ((qR y : ℂ) * moll (ε n) (hε n) (z - y))) ∂μD L = 0 := by
      rw [← hweak]
      refine integral_congr_ae (Eventually.of_forall fun y => ?_)
      dsimp only
      rw [laplacian_comp_sub, ← laplacian_moll_neg (hε n), neg_sub, moll_sub_comm (hε n) y z]
      ring
    rw [integral_add hi1 hi2] at hweak'
    rw [hΔ_eq, hf_eq]
    have h1 : ∫ y, Δ (moll (ε n) (hε n)) (z - y) * u y ∂μD L =
        ∫ y, u y * Δ (moll (ε n) (hε n)) (z - y) ∂μD L :=
      integral_congr_ae (Eventually.of_forall fun y => mul_comm _ _)
    have h2 : ∫ y, moll (ε n) (hε n) (z - y) * ((qR y : ℂ) * u y) ∂μD L =
        ∫ y, u y * ((qR y : ℂ) * moll (ε n) (hε n) (z - y)) ∂μD L :=
      integral_congr_ae (Eventually.of_forall fun y => by ring)
    rw [h1, h2]
    exact eq_neg_of_add_eq_zero_left hweak'
  obtain ⟨C_L, hCL_nn, hcacc⟩ := caccioppoli_2D hL
  -- Unified real-part / imag-part extraction via any ℝ-linear projection `P : ℂ →L[ℝ] ℝ`
  have hextract : ∀ (P : ℂ →L[ℝ] ℝ) (hP_norm : ∀ z : ℂ, |P z| ≤ ‖z‖),
      ∃ (U : H1Box2 L) (w : ℕ → ℂ → ℝ) (hw : ∀ n, ContDiff ℝ 2 (w n)),
        ((fun z => U.1 z 0) =ᵐ[μBox2 L] fun z => P (u z)) ∧
        (∀ F : StrongDual ℝ (H1Box2 L),
          (∀ n, F (embH1Box2 L hL (w n) ((hw n).of_le (by norm_num))) = 0) → F U = 0) := by
    intro P hP_norm
    let w : ℕ → ℂ → ℝ := fun n z => P (uₙ n z)
    let g : ℕ → ℂ → ℝ := fun n z => P (fₙ n z)
    have hw : ∀ n, ContDiff ℝ 2 (w n) := fun n => P.contDiff.comp (huₙ_c2 n)
    have hg : ∀ n, Continuous (g n) := fun n => P.continuous.comp (hfₙ_c n)
    have hwm : ∀ n, MemLp (w n) 2 volume := fun n =>
      ((memLp_mollify (hε n) huE).1.norm).mono'
        (P.continuous.comp_aestronglyMeasurable
          (memLp_mollify (hε n) huE).1.aestronglyMeasurable)
        (Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact hP_norm _)
    have hgm : ∀ n, MemLp (g n) 2 volume := fun n =>
      ((memLp_mollify (hε n) hfE).1.norm).mono'
        (P.continuous.comp_aestronglyMeasurable
          (memLp_mollify (hε n) hfE).1.aestronglyMeasurable)
        (Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact hP_norm _)
    have hwpde : ∀ n, ∀ z ∈ Metric.closedBall (0 : ℂ) (7 * L / 8), Δ (w n) z = -g n z := by
      intro n z hz
      have hcomp : w n = P ∘ uₙ n := rfl
      rw [hcomp, (huₙ_c2 n).contDiffAt.laplacian_CLM_comp_left, Function.comp_apply,
        hpde_n n z hz, map_neg]
    -- Uniform L² bounds on w n and g n
    let A_u : ℝ := (eLpNorm uE 2 volume).toReal
    let A_f : ℝ := (eLpNorm fE 2 volume).toReal
    have hw_L2 : ∀ n, ∫ z, w n z ^ 2 ≤ A_u ^ 2 := fun n => by
      have h1 : (eLpNorm (w n) 2 volume).toReal ≤ A_u := by
        have hle : eLpNorm (w n) 2 volume ≤ eLpNorm (uₙ n) 2 volume :=
          eLpNorm_mono_ae (hwm n).aestronglyMeasurable (Eventually.of_forall fun z => by
            rw [Real.norm_eq_abs]; exact hP_norm _)
        exact ENNReal.toReal_mono huE.eLpNorm_ne_top (hle.trans (memLp_mollify (hε n) huE).2)
      have hsq : ∫ z, w n z ^ 2 = (eLpNorm (w n) 2 volume).toReal ^ 2 := by
        have hn : ‖(hwm n).toLp (w n)‖ = (eLpNorm (w n) 2 volume).toReal := by
          rw [Lp.norm_def, eLpNorm_congr_ae (hwm n).coeFn_toLp]
        rw [← hn, ← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
        refine integral_congr_ae ?_
        filter_upwards [(hwm n).coeFn_toLp] with z hz
        rw [hz, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]
      rw [hsq]
      exact pow_le_pow_left₀ ENNReal.toReal_nonneg h1 2
    have hg_L2 : ∀ n, ∫ z, g n z ^ 2 ≤ A_f ^ 2 := fun n => by
      have h1 : (eLpNorm (g n) 2 volume).toReal ≤ A_f := by
        have hle : eLpNorm (g n) 2 volume ≤ eLpNorm (fₙ n) 2 volume :=
          eLpNorm_mono_ae (hgm n).aestronglyMeasurable (Eventually.of_forall fun z => by
            rw [Real.norm_eq_abs]; exact hP_norm _)
        exact ENNReal.toReal_mono hfE.eLpNorm_ne_top (hle.trans (memLp_mollify (hε n) hfE).2)
      have hsq : ∫ z, g n z ^ 2 = (eLpNorm (g n) 2 volume).toReal ^ 2 := by
        have hn : ‖(hgm n).toLp (g n)‖ = (eLpNorm (g n) 2 volume).toReal := by
          rw [Lp.norm_def, eLpNorm_congr_ae (hgm n).coeFn_toLp]
        rw [← hn, ← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
        refine integral_congr_ae ?_
        filter_upwards [(hgm n).coeFn_toLp] with z hz
        rw [hz, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]
      rw [hsq]
      exact pow_le_pow_left₀ ENNReal.toReal_nonneg h1 2
    -- Uniform H¹(box2C L) norm bound via Caccioppoli
    let x : ℕ → H1Box2 L := fun n => embH1Box2 L hL (w n) ((hw n).of_le (by norm_num))
    let R₀ : ℝ := Real.sqrt (C_L * A_u ^ 2 + A_f ^ 2)
    have hx_bd : ∀ n, ‖x n‖ ≤ R₀ := fun n => by
      have hnsq : ‖x n‖ ^ 2 =
          ∫ z in box2C L, (w n z ^ 2 + d2C 0 (w n) z ^ 2 + d2C 1 (w n) z ^ 2) := by
        change ‖(x n).1‖ ^ 2 = _
        rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
        refine integral_congr_ae ?_
        filter_upwards [embH1Box2_coeFn hL (w n) ((hw n).of_le (by norm_num))] with z hz
        dsimp only [x]
        rw [hz, real_inner_self_eq_norm_sq, EuclideanSpace.norm_sq_eq]
        simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs, jet3, WithLp.ofLp_toLp,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      have hle : ‖x n‖ ^ 2 ≤ C_L * A_u ^ 2 + A_f ^ 2 := by
        rw [hnsq]
        exact (hcacc (hw n) (hg n) (hwm n) (hgm n) (hwpde n)).trans
          (add_le_add (mul_le_mul_of_nonneg_left (hw_L2 n) hCL_nn) (hg_L2 n))
      exact (Real.le_sqrt (norm_nonneg _) (by positivity)).mpr hle
    -- Banach–Alaoglu weak-* cluster point in WeakDual ℝ (H1Box2 L)
    let toD := InnerProductSpace.toDual ℝ (H1Box2 L)
    let y : ℕ → WeakDual ℝ (H1Box2 L) := fun n => StrongDual.toWeakDual (toD (x n))
    let K : Set (WeakDual ℝ (H1Box2 L)) :=
      WeakDual.toStrongDual ⁻¹' Metric.closedBall (0 : StrongDual ℝ (H1Box2 L)) R₀
    have hK : IsCompact K := WeakDual.isCompact_closedBall (0 : StrongDual ℝ (H1Box2 L)) R₀
    have hyK : ∀ n, y n ∈ K := fun n => by
      change WeakDual.toStrongDual (StrongDual.toWeakDual (toD (x n))) ∈
        Metric.closedBall (0 : StrongDual ℝ (H1Box2 L)) R₀
      rw [Metric.mem_closedBall, dist_zero_right]
      change ‖toD (x n)‖ ≤ R₀
      rw [toD.norm_map]
      exact hx_bd n
    obtain ⟨ℓ, _, hcl⟩ := hK.exists_clusterPt (f := Filter.map y atTop)
      (Filter.le_principal_iff.mpr (Filter.mem_map.mpr (Filter.Eventually.of_forall hyK)))
    let U : H1Box2 L := toD.symm (WeakDual.toStrongDual ℓ)
    have hcl_eval : ∀ v : H1Box2 L,
        ClusterPt ⟪U, v⟫ (Filter.map (fun n => ⟪x n, v⟫) atTop) := fun v => by
      have hev := hcl.map (WeakDual.eval_continuous v).continuousAt tendsto_map
      have h1 : ℓ v = ⟪U, v⟫ := by
        change (WeakDual.toStrongDual ℓ) v = ⟪toD.symm (WeakDual.toStrongDual ℓ), v⟫
        have := toD.apply_symm_apply (WeakDual.toStrongDual ℓ)
        exact congrArg (fun f : StrongDual ℝ (H1Box2 L) => f v) this.symm
      have h2 : (fun f : WeakDual ℝ (H1Box2 L) => f v) ∘ y = fun n => ⟪x n, v⟫ :=
        funext fun n => rfl
      rwa [h1, Filter.map_map, h2] at hev
    have hF_zero : ∀ F : StrongDual ℝ (H1Box2 L),
        (∀ n, F (x n) = 0) → F U = 0 := fun F hFn => by
      let v : H1Box2 L := toD.symm F
      have hFv : ∀ z : H1Box2 L, F z = ⟪z, v⟫ := fun z => by
        rw [real_inner_comm]
        change F z = (toD (toD.symm F)) z
        rw [toD.apply_symm_apply]
      have hcl' := hcl_eval v
      have hconst : (fun n => ⟪x n, v⟫) = fun _ => (0 : ℝ) :=
        funext fun n => by rw [← hFv, hFn n]
      rw [hconst] at hcl'
      rw [hFv U]
      exact eq_of_nhds_neBot (hcl'.mono tendsto_const_nhds)
    -- Identify U₀ =ᵐ[μBox2 L] P ∘ u via C^∞_c(openBox2C L) tests + tendsto_integral_mul_mollify
    have hae_eq : (fun z => U.1 z 0) =ᵐ[μBox2 L] fun z => P (u z) := by
      have hloc : LocallyIntegrableOn (fun z => U.1 z 0 - P (u z)) (openBox2C L) volume := by
        have h1 : IntegrableOn (fun z => U.1 z 0) (box2C L) volume := by
          refine ((Lp.memLp (h1CoordLp2 L 0 U.1)).integrable one_le_two).congr ?_
          exact h1CoordLp2_coeFn L 0 U.1
        have h2 : IntegrableOn (fun z => P (u z)) (box2C L) volume := by
          have hm : MemLp (fun z => P (u z)) 2 (μD L) :=
            (hu.1.norm).mono' (P.continuous.comp_aestronglyMeasurable hu.1.aestronglyMeasurable)
              (Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact hP_norm _)
          exact (hm.integrable one_le_two).mono_measure
            (Measure.restrict_mono (box2C_subset_disc hL) le_rfl)
        exact ((h1.sub h2).mono_set (openBox2C_subset_box2C L)).locallyIntegrableOn
      have h0 := (isOpen_openBox2C L).ae_eq_zero_of_integral_contDiff_smul_eq_zero hloc
        fun φ hφ hc hs => by
          let vφVec : ℂ → EuclideanSpace ℝ (Fin 3) := fun z => WithLp.toLp 2 ![φ z, 0, 0]
          have hvφ_c : Continuous vφVec := by
            refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
            fin_cases k
            · exact hφ.continuous
            · exact continuous_const
            · exact continuous_const
          let vφLp : H1Ambient2 L := (memLp_two_μBox2_of_continuous L hvφ_c).toLp vφVec
          let Lφ_lin : H1Box2 L →ₗ[ℝ] ℝ :=
            { toFun := fun Z => ⟪Z.1, vφLp⟫
              map_add' := fun Z₁ Z₂ => inner_add_left _ _ _
              map_smul' := fun c Z => by rw [Submodule.coe_smul, inner_smul_left]; simp }
          let Lφ : StrongDual ℝ (H1Box2 L) :=
            LinearMap.mkContinuous Lφ_lin ‖vφLp‖ fun Z => by
              rw [Real.norm_eq_abs, mul_comm]; exact abs_real_inner_le_norm Z.1 vφLp
          let v : H1Box2 L := toD.symm Lφ
          have hLv : ∀ Z : H1Box2 L, ⟪Z, v⟫ = ∫ z in box2C L, Z.1 z 0 * φ z := fun Z => by
            have h1 : ⟪Z, v⟫ = Lφ Z := by
              rw [real_inner_comm]
              change (toD (toD.symm Lφ)) Z = Lφ Z
              rw [toD.apply_symm_apply]
            rw [h1]
            change ⟪Z.1, vφLp⟫ = _
            rw [MeasureTheory.L2.inner_def]
            refine integral_congr_ae ?_
            filter_upwards [(memLp_two_μBox2_of_continuous L hvφ_c).coeFn_toLp] with z hz
            dsimp only [vφLp]
            rw [hz, EuclideanSpace.inner_eq_star_dotProduct]
            simp only [star_trivial, dotProduct, Fin.sum_univ_three, vφVec,
              Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
            ring
          have hφC : MemLp (fun z : ℂ => (φ z : ℂ)) 2 volume :=
            (Complex.continuous_ofReal.comp hφ.continuous).memLp_of_hasCompactSupport
              (hc.comp_left Complex.ofReal_zero)
          have htendC := tendsto_integral_mul_mollify hφC huE hε hε_lim
          have htendP : Tendsto (fun n => P (∫ z, (φ z : ℂ) * uₙ n z)) atTop
              (𝓝 (P (∫ z, (φ z : ℂ) * uE z))) :=
            P.continuous.continuousAt.tendsto.comp htendC
          have hP_int_n : ∀ n, P (∫ z, (φ z : ℂ) * uₙ n z) = ⟪x n, v⟫ := fun n => by
            have hi : Integrable (fun z => (φ z : ℂ) * uₙ n z) volume :=
              hφC.integrable_mul (memLp_mollify (hε n) huE).1
            rw [← P.integral_comp_comm hi, hLv]
            have hsupp_b : ∀ z ∉ box2C L, P ((φ z : ℂ) * uₙ n z) = 0 := fun z hz => by
              have h0φ : φ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
                hz (openBox2C_subset_box2C L (hs h))
              simp [h0φ]
            rw [← setIntegral_eq_integral_of_forall_compl_eq_zero hsupp_b]
            refine integral_congr_ae ?_
            filter_upwards [embH1Box2_coeFn hL (w n) ((hw n).of_le (by norm_num))] with z hz
            dsimp only [x]
            rw [hz, show (φ z : ℂ) * uₙ n z = φ z • uₙ n z from (Complex.real_smul ..).symm,
              map_smul, smul_eq_mul]
            simp [jet3, w, mul_comm]
          have hP_int_lim : P (∫ z, (φ z : ℂ) * uE z) = ∫ z in box2C L, P (u z) * φ z := by
            have hi : Integrable (fun z => (φ z : ℂ) * uE z) volume := hφC.integrable_mul huE
            rw [← P.integral_comp_comm hi]
            have hsupp_b : ∀ z ∉ box2C L, P ((φ z : ℂ) * uE z) = 0 := fun z hz => by
              have h0φ : φ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
                hz (openBox2C_subset_box2C L (hs h))
              simp [h0φ]
            rw [← setIntegral_eq_integral_of_forall_compl_eq_zero hsupp_b]
            refine setIntegral_congr_fun (measurableSet_box2C L) fun z hz => ?_
            dsimp only [uE]
            rw [Set.indicator_of_mem (box2C_subset_disc hL hz),
              show (φ z : ℂ) * u z = φ z • u z from (Complex.real_smul ..).symm,
              map_smul, smul_eq_mul, mul_comm]
          simp_rw [hP_int_n, hP_int_lim] at htendP
          have heq_lim : ⟪U, v⟫ = ∫ z in box2C L, P (u z) * φ z :=
            eq_of_nhds_neBot ((hcl_eval v).mono htendP)
          rw [hLv U] at heq_lim
          have hsupp_sub : ∀ z ∉ box2C L, φ z • (U.1 z 0 - P (u z)) = 0 := fun z hz => by
            have h0φ : φ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
              hz (openBox2C_subset_box2C L (hs h))
            simp [h0φ]
          rw [← setIntegral_eq_integral_of_forall_compl_eq_zero hsupp_sub]
          have hi1 : IntegrableOn (fun z => U.1 z 0 * φ z) (box2C L) volume := by
            refine ((Lp.memLp (h1CoordLp2 L 0 U.1)).integrable_mul
              (memLp_two_μBox2_of_continuous L hφ.continuous)).congr ?_
            filter_upwards [h1CoordLp2_coeFn L 0 U.1] with z hz
            dsimp only [Pi.mul_apply]; rw [hz]
          have hi2 : IntegrableOn (fun z => P (u z) * φ z) (box2C L) volume := by
            have hm : MemLp (fun z => P (u z)) 2 (μBox2 L) :=
              ((hu.1.mono_measure (Measure.restrict_mono (box2C_subset_disc hL) le_rfl)).norm).mono'
                (P.continuous.comp_aestronglyMeasurable
                  (hu.1.mono_measure
                    (Measure.restrict_mono (box2C_subset_disc hL) le_rfl)).aestronglyMeasurable)
                (Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact hP_norm _)
            exact hm.integrable_mul (memLp_two_μBox2_of_continuous L hφ.continuous)
          have hrw : ∫ z in box2C L, φ z • (U.1 z 0 - P (u z)) =
              (∫ z in box2C L, U.1 z 0 * φ z) - ∫ z in box2C L, P (u z) * φ z := by
            rw [← integral_sub hi1 hi2]
            exact integral_congr_ae (Eventually.of_forall fun z => by simp [smul_eq_mul]; ring)
          rw [hrw, heq_lim, sub_self]
      have hae_open : (fun z => U.1 z 0) =ᵐ[volume.restrict (openBox2C L)] fun z => P (u z) := by
        filter_upwards [ae_restrict_of_ae h0, ae_restrict_mem (isOpen_openBox2C L).measurableSet]
          with z hz hzo
        exact sub_eq_zero.mp (hz hzo)
      rwa [restrict_openBox2C_eq_μBox2 L] at hae_open
    exact ⟨U, w, hw, hae_eq, hF_zero⟩
  obtain ⟨U_re, w_re, hw_re, hae_re, hF_re⟩ := hextract Complex.reCLM Complex.abs_re_le_norm
  obtain ⟨U_im, w_im, hw_im, hae_im, hF_im⟩ := hextract Complex.imCLM Complex.abs_im_le_norm
  exact ⟨U_re, U_im, w_re, w_im, hw_re, hw_im, hae_re, hae_im, hF_re, hF_im⟩

end InteriorH1Regularity2D

/-! ## Section 3: Exact `H¹` Liouville Gluing: `HasEqualWeakH1DtN2D → ExteriorDataSubset` -/

section LiouvilleGluing2D

/-- Real 2D Liouville potential `q_γ = -(Δ √γ) / √γ` (sign matching `(Δ + q_γ)(√γ u) = 0`). -/
noncomputable def liouvillePot2D (γ : ℂ → ℝ) (z : ℂ) : ℝ :=
  -(Δ (fun w => Real.sqrt (γ w)) z) / Real.sqrt (γ z)

/-- Complex-valued 2D Liouville potential `(q_γ : ℂ → ℂ)` for `BukhgeimBoundedUniqueness2D`. -/
noncomputable def liouvillePot2DC (γ : ℂ → ℝ) (z : ℂ) : ℂ :=
  (liouvillePot2D γ z : ℂ)

lemma contDiff_sqrt_cond {c_min C_max : ℝ} (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ContDiff ℝ 2 (fun z => Real.sqrt (γ z)) :=
  hγ.sqrt fun z => (lt_of_lt_of_le hc_min (hbnd z).1).ne'

lemma contDiff_inv_sqrt_cond {c_min C_max : ℝ} (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    ContDiff ℝ 2 (fun z => (Real.sqrt (γ z))⁻¹) :=
  (contDiff_sqrt_cond hc_min hγ hbnd).inv fun z =>
    (Real.sqrt_pos.mpr (lt_of_lt_of_le hc_min (hbnd z).1)).ne'

lemma tsupport_sqrt_sub_one_subset {L : ℝ} {γ : ℂ → ℝ}
    (hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C L) :
    tsupport (fun z => Real.sqrt (γ z) - 1) ⊆ openBox2C L := by
  refine (closure_minimal (fun z hz => ?_) (isClosed_tsupport (fun w => γ w - 1))).trans hsupp
  by_contra hnot
  have h1 : γ z - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun w => γ w - 1) hnot
  have hγ1 : γ z = 1 := sub_eq_zero.mp h1
  exact hz (by simp [hγ1])

lemma tsupport_inv_sqrt_sub_one_subset {L : ℝ} {γ : ℂ → ℝ}
    (hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C L) :
    tsupport (fun z => (Real.sqrt (γ z))⁻¹ - 1) ⊆ openBox2C L := by
  refine (closure_minimal (fun z hz => ?_) (isClosed_tsupport (fun w => γ w - 1))).trans hsupp
  by_contra hnot
  have h1 : γ z - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun w => γ w - 1) hnot
  have hγ1 : γ z = 1 := sub_eq_zero.mp h1
  exact hz (by simp [hγ1])

lemma tsupport_d2C_sqrt_subset {L : ℝ} {γ : ℂ → ℝ}
    (hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C L) (j : Fin 2) :
    tsupport (d2C j (fun z => Real.sqrt (γ z))) ⊆ openBox2C L := by
  have heq : d2C j (fun z => Real.sqrt (γ z)) = d2C j (fun z => Real.sqrt (γ z) - 1) := by
    funext z; unfold d2C
    have : (fun w => Real.sqrt (γ w) - 1) = fun w => Real.sqrt (γ w) + (-1 : ℝ) := by
      funext w; ring
    rw [this, fderiv_add_const]
  rw [heq]
  exact (tsupport_d2C_subset _ j).trans (tsupport_sqrt_sub_one_subset hsupp)

lemma continuous_liouvillePot2D {c_min C_max : ℝ} (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) :
    Continuous (liouvillePot2D γ) := by
  have hs := contDiff_sqrt_cond hc_min hγ hbnd
  have hΔc : Continuous (Δ (fun z => Real.sqrt (γ z))) := by
    have heq : Δ (fun z => Real.sqrt (γ z)) =
        fun z => d2C 0 (d2C 0 (fun w => Real.sqrt (γ w))) z +
                 d2C 1 (d2C 1 (fun w => Real.sqrt (γ w))) z :=
      funext (laplacian_real_eq_sum_d2C hs)
    rw [heq]
    exact (continuous_d2C (contDiff_d2C (n := 1) hs 0) 0).add
      (continuous_d2C (contDiff_d2C (n := 1) hs 1) 1)
  exact hΔc.neg.div hs.continuous fun z =>
    (Real.sqrt_pos.mpr (lt_of_lt_of_le hc_min (hbnd z).1)).ne'

lemma tsupport_liouvillePot2D_subset {L c_min C_max : ℝ} (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C L) :
    tsupport (liouvillePot2D γ) ⊆ openBox2C L := by
  have hs := contDiff_sqrt_cond hc_min hγ hbnd
  refine (closure_minimal (fun z hz => ?_)
    (isClosed_tsupport (fun w => Real.sqrt (γ w) - 1))).trans (tsupport_sqrt_sub_one_subset hsupp)
  by_contra hnot
  have hΔ0 : Δ (fun w => Real.sqrt (γ w)) z = 0 := by
    rw [laplacian_real_eq_sum_d2C hs z]
    have h0 : z ∉ tsupport (d2C 0 (fun w => Real.sqrt (γ w))) := fun h => by
      have : d2C 0 (fun w => Real.sqrt (γ w)) = d2C 0 (fun w => Real.sqrt (γ w) - 1) := by
        funext w; unfold d2C
        rw [show (fun t => Real.sqrt (γ t) - 1) = fun t => Real.sqrt (γ t) + (-1 : ℝ) by
          funext t; ring, fderiv_add_const]
      rw [this] at h; exact hnot (tsupport_d2C_subset _ 0 h)
    have h1 : z ∉ tsupport (d2C 1 (fun w => Real.sqrt (γ w))) := fun h => by
      have : d2C 1 (fun w => Real.sqrt (γ w)) = d2C 1 (fun w => Real.sqrt (γ w) - 1) := by
        funext w; unfold d2C
        rw [show (fun t => Real.sqrt (γ t) - 1) = fun t => Real.sqrt (γ t) + (-1 : ℝ) by
          funext t; ring, fderiv_add_const]
      rw [this] at h; exact hnot (tsupport_d2C_subset _ 1 h)
    rw [d2C_eq_zero_of_notMem_tsupport h0 0, d2C_eq_zero_of_notMem_tsupport h1 1, add_zero]
  exact hz (by simp [liouvillePot2D, hΔ0])

lemma exists_bound_liouvillePot2D {L c_min C_max : ℝ} (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C L) :
    ∃ Q : ℝ, 0 ≤ Q ∧ ∀ z : ℂ, |liouvillePot2D γ z| ≤ Q := by
  have hcomp : HasCompactSupport (liouvillePot2D γ) :=
    HasCompactSupport.intro (isCompact_closedBox2C L) fun z hz =>
      image_eq_zero_of_notMem_tsupport fun h =>
        hz (box2C_subset_closedBox2C L (openBox2C_subset_box2C L
          (tsupport_liouvillePot2D_subset hc_min hγ hbnd hsupp h)))
  obtain ⟨Q, hQ⟩ :=
    (continuous_liouvillePot2D hc_min hγ hbnd).bounded_above_of_compact_support hcomp
  refine ⟨max Q 0, le_max_right _ _, fun z => ?_⟩
  have h : ‖liouvillePot2D γ z‖ ≤ max Q 0 := (hQ z).trans (le_max_left Q 0)
  rwa [Real.norm_eq_abs] at h

lemma d2C_inv_sqrt {c_min C_max : ℝ} (hc_min : 0 < c_min) {γ : ℂ → ℝ}
    (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max) (j : Fin 2) (z : ℂ) :
    d2C j (fun w => (Real.sqrt (γ w))⁻¹) z =
      -d2C j (fun w => Real.sqrt (γ w)) z / γ z := by
  have hs := contDiff_sqrt_cond hc_min hγ hbnd
  have hpos : 0 < γ z := lt_of_lt_of_le hc_min (hbnd z).1
  have hspos : 0 < Real.sqrt (γ z) := Real.sqrt_pos.mpr hpos
  have hmul : (fun w => Real.sqrt (γ w) * (Real.sqrt (γ w))⁻¹) = fun _ => (1 : ℝ) :=
    funext fun w => mul_inv_cancel₀
      (Real.sqrt_pos.mpr (lt_of_lt_of_le hc_min (hbnd w).1)).ne'
  have hd0 : d2C j (fun w => Real.sqrt (γ w) * (Real.sqrt (γ w))⁻¹) z = 0 := by
    rw [hmul]; simp [d2C]
  rw [d2C_mul (hs.differentiable (by norm_num) z)
    ((contDiff_inv_sqrt_cond hc_min hγ hbnd).differentiable (by norm_num) z) j] at hd0
  have hsq : Real.sqrt (γ z) * Real.sqrt (γ z) = γ z := Real.mul_self_sqrt hpos.le
  have hinv : Real.sqrt (γ z) * (Real.sqrt (γ z))⁻¹ = 1 := mul_inv_cancel₀ hspos.ne'
  have hmul2 : Real.sqrt (γ z) * (Real.sqrt (γ z) * d2C j (fun w => (Real.sqrt (γ w))⁻¹) z +
      d2C j (fun w => Real.sqrt (γ w)) z * (Real.sqrt (γ z))⁻¹) = 0 := by
    rw [hd0, mul_zero]
  have hexp : Real.sqrt (γ z) * (Real.sqrt (γ z) * d2C j (fun w => (Real.sqrt (γ w))⁻¹) z +
      d2C j (fun w => Real.sqrt (γ w)) z * (Real.sqrt (γ z))⁻¹) =
      (Real.sqrt (γ z) * Real.sqrt (γ z)) * d2C j (fun w => (Real.sqrt (γ w))⁻¹) z +
      d2C j (fun w => Real.sqrt (γ w)) z * (Real.sqrt (γ z) * (Real.sqrt (γ z))⁻¹) := by ring
  rw [hexp, hsq, hinv, mul_one] at hmul2
  rw [eq_div_iff hpos.ne']
  linarith

/-- **Exact `H¹` Liouville Interior Identity (Identity A):**
for `s = √γ`, `U ∈ H1Box2 L`, `W = s⁻¹ · U`, and any `φ ∈ C²_c(openBox2C L)`:
`h1IsoBilin2 L γ W (embH1Box2 φ) = -∫_{box2C L} U₀ (Δ(s φ) + q_γ s φ)`. -/
theorem h1_liouville_interior_weak_eq {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (U : H1Box2 L) {φ : ℂ → ℝ} (hφ : ContDiff ℝ 2 φ) (hsφ : tsupport φ ⊆ openBox2C L) :
    h1IsoBilin2 L γ
        (h1MulSmooth2 (fun z => (Real.sqrt (γ z))⁻¹)
          ((contDiff_inv_sqrt_cond hc_min hγ hbnd).of_le (by norm_num)) U)
        (embH1Box2 L hL φ (hφ.of_le (by norm_num))) =
      -∫ z in box2C L, U.1 z 0 *
        (Δ (fun w => Real.sqrt (γ w) * φ w) z +
          liouvillePot2D γ z * (Real.sqrt (γ z) * φ z)) := by
  let s : ℂ → ℝ := fun z => Real.sqrt (γ z)
  have hs : ContDiff ℝ 2 s := contDiff_sqrt_cond hc_min hγ hbnd
  have hs_inv : ContDiff ℝ 2 (fun z => (s z)⁻¹) := contDiff_inv_sqrt_cond hc_min hγ hbnd
  have hsφ_c2 : ContDiff ℝ 2 (fun w => s w * φ w) := hs.mul hφ
  have hts_sφ : tsupport (fun w => s w * φ w) ⊆ openBox2C L :=
    (tsupport_mul_subset_right (f := s) (g := φ)).trans hsφ
  have hibp1 : ∀ j : Fin 2,
      ∫ z in box2C L, (U.1 z 0 * d2C j (d2C j (fun w => s w * φ w)) z +
        U.1 z j.succ * d2C j (fun w => s w * φ w) z) = 0 := fun j =>
    h1Box2_weak_deriv_integral U (contDiff_d2C (n := 1) hsφ_c2 j)
      (vanishesBoxBdry2_of_tsupport_subset ((tsupport_d2C_subset _ j).trans hts_sφ)) j
  have hibp2 : ∀ j : Fin 2,
      ∫ z in box2C L, (U.1 z 0 * d2C j (fun w => d2C j s w * φ w) z +
        U.1 z j.succ * (d2C j s z * φ z)) = 0 := fun j =>
    h1Box2_weak_deriv_integral U ((contDiff_d2C (n := 1) hs j).mul (hφ.of_le (by norm_num)))
      (vanishesBoxBdry2_mul_left _ (vanishesBoxBdry2_of_tsupport_subset hsφ)) j
  have hint_ibp : ∀ {ψ : ℂ → ℝ}, ContDiff ℝ 1 ψ → ∀ j : Fin 2,
      Integrable (fun z => U.1 z 0 * d2C j ψ z + U.1 z j.succ * ψ z) (μBox2 L) :=
    fun hψ j => integrable_ibpTest_pairing U hψ j
  have i1 : Integrable (fun z => U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z +
      U.1 z 1 * d2C 0 (fun w => s w * φ w) z) (μBox2 L) :=
    hint_ibp (contDiff_d2C (n := 1) hsφ_c2 0) 0
  have i2 : Integrable (fun z => U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z +
      U.1 z 2 * d2C 1 (fun w => s w * φ w) z) (μBox2 L) :=
    hint_ibp (contDiff_d2C (n := 1) hsφ_c2 1) 1
  have i3 : Integrable (fun z => U.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z +
      U.1 z 1 * (d2C 0 s z * φ z)) (μBox2 L) :=
    hint_ibp ((contDiff_d2C (n := 1) hs 0).mul (hφ.of_le (by norm_num))) 0
  have i4 : Integrable (fun z => U.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z +
      U.1 z 2 * (d2C 1 s z * φ z)) (μBox2 L) :=
    hint_ibp ((contDiff_d2C (n := 1) hs 1).mul (hφ.of_le (by norm_num))) 1
  have i12 : Integrable (fun z =>
      (U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z + U.1 z 1 * d2C 0 (fun w => s w * φ w) z) +
      (U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z + U.1 z 2 * d2C 1 (fun w => s w * φ w) z))
      (μBox2 L) := i1.add i2
  have i123 : Integrable (fun z =>
      (U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z + U.1 z 1 * d2C 0 (fun w => s w * φ w) z) +
      (U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z + U.1 z 2 * d2C 1 (fun w => s w * φ w) z) -
      (U.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + U.1 z 1 * (d2C 0 s z * φ z)))
      (μBox2 L) := i12.sub i3
  have hsum_zero : ∫ z in box2C L,
      ((U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z +
        U.1 z 1 * d2C 0 (fun w => s w * φ w) z) +
       (U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z +
        U.1 z 2 * d2C 1 (fun w => s w * φ w) z) -
       (U.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + U.1 z 1 * (d2C 0 s z * φ z)) -
       (U.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + U.1 z 2 * (d2C 1 s z * φ z))) = 0 := by
    have h1_0 : ∫ z in box2C L,
        (U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z +
          U.1 z 1 * d2C 0 (fun w => s w * φ w) z) = 0 := hibp1 0
    have h1_1 : ∫ z in box2C L,
        (U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z +
          U.1 z 2 * d2C 1 (fun w => s w * φ w) z) = 0 := hibp1 1
    have h2_0 : ∫ z in box2C L,
        (U.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + U.1 z 1 * (d2C 0 s z * φ z)) = 0 :=
      hibp2 0
    have h2_1 : ∫ z in box2C L,
        (U.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + U.1 z 2 * (d2C 1 s z * φ z)) = 0 :=
      hibp2 1
    rw [integral_sub i123 i4, integral_sub i12 i3, integral_add i1 i2,
      h1_0, h1_1, h2_0, h2_1]
    ring
  have hneg : -∫ z in box2C L, U.1 z 0 *
        (Δ (fun w => s w * φ w) z + liouvillePot2D γ z * (s z * φ z)) =
      ∫ z in box2C L, -(U.1 z 0 *
        (Δ (fun w => s w * φ w) z + liouvillePot2D γ z * (s z * φ z))) :=
    (integral_neg _).symm
  rw [hneg]
  have hi_rhs : Integrable (fun z => -(U.1 z 0 *
      (Δ (fun w => s w * φ w) z + liouvillePot2D γ z * (s z * φ z)))) (μBox2 L) := by
    have hΔsφ : Continuous (Δ (fun w => s w * φ w)) := by
      have heq : Δ (fun w => s w * φ w) = fun z =>
          d2C 0 (d2C 0 (fun w => s w * φ w)) z + d2C 1 (d2C 1 (fun w => s w * φ w)) z :=
        funext (laplacian_real_eq_sum_d2C hsφ_c2)
      rw [heq]
      exact (continuous_d2C (contDiff_d2C (n := 1) hsφ_c2 0) 0).add
        (continuous_d2C (contDiff_d2C (n := 1) hsφ_c2 1) 1)
    have hc : Continuous (fun z => Δ (fun w => s w * φ w) z +
        liouvillePot2D γ z * (s z * φ z)) :=
      hΔsφ.add ((continuous_liouvillePot2D hc_min hγ hbnd).mul (hs.continuous.mul hφ.continuous))
    refine (((Lp.memLp (h1CoordLp2 L 0 U.1)).integrable_mul
      (memLp_two_μBox2_of_continuous L hc)).neg).congr ?_
    filter_upwards [h1CoordLp2_coeFn L 0 U.1] with z hz
    dsimp only [Pi.neg_apply, Pi.mul_apply]; rw [hz]
  have hi_sum : Integrable (fun z =>
      ((U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z +
        U.1 z 1 * d2C 0 (fun w => s w * φ w) z) +
       (U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z +
        U.1 z 2 * d2C 1 (fun w => s w * φ w) z) -
       (U.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + U.1 z 1 * (d2C 0 s z * φ z)) -
       (U.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + U.1 z 2 * (d2C 1 s z * φ z))))
      (μBox2 L) := i123.sub i4
  have hadd0 : ∫ z in box2C L, -(U.1 z 0 *
        (Δ (fun w => s w * φ w) z + liouvillePot2D γ z * (s z * φ z))) =
      ∫ z in box2C L, (-(U.1 z 0 *
        (Δ (fun w => s w * φ w) z + liouvillePot2D γ z * (s z * φ z))) +
       ((U.1 z 0 * d2C 0 (d2C 0 (fun w => s w * φ w)) z +
         U.1 z 1 * d2C 0 (fun w => s w * φ w) z) +
        (U.1 z 0 * d2C 1 (d2C 1 (fun w => s w * φ w)) z +
         U.1 z 2 * d2C 1 (fun w => s w * φ w) z) -
        (U.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + U.1 z 1 * (d2C 0 s z * φ z)) -
        (U.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + U.1 z 2 * (d2C 1 s z * φ z)))) := by
    rw [integral_add hi_rhs hi_sum, hsum_zero, add_zero]
  rw [hadd0]
  unfold h1IsoBilin2
  refine integral_congr_ae ?_
  filter_upwards [h1MulSmooth2_coeFn (fun z => (s z)⁻¹) (hs_inv.of_le (by norm_num)) U,
    embH1Box2_coeFn hL φ (hφ.of_le (by norm_num))] with z hzW hzφ
  rw [hzW, hzφ]
  simp only [mulSmoothJet2, jet3, WithLp.ofLp_toLp, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val]
  rw [laplacian_real_eq_sum_d2C hsφ_c2 z, liouvillePot2D, laplacian_real_eq_sum_d2C hs z]
  dsimp only [s]
  rw [d2C_inv_sqrt hc_min hγ hbnd 0 z, d2C_inv_sqrt hc_min hγ hbnd 1 z,
    d2C_mul (hs.differentiable (by norm_num) z) (hφ.differentiable (by norm_num) z) 0,
    d2C_mul (hs.differentiable (by norm_num) z) (hφ.differentiable (by norm_num) z) 1,
    d2C_mul ((contDiff_d2C (n := 1) hs 0).differentiable one_ne_zero z)
      (hφ.differentiable (by norm_num) z) 0,
    d2C_mul ((contDiff_d2C (n := 1) hs 1).differentiable one_ne_zero z)
      (hφ.differentiable (by norm_num) z) 1]
  dsimp only [s]
  have hpos : 0 < γ z := lt_of_lt_of_le hc_min (hbnd z).1
  have hspos : 0 < Real.sqrt (γ z) := Real.sqrt_pos.mpr hpos
  have hsq : Real.sqrt (γ z) * Real.sqrt (γ z) = γ z := Real.mul_self_sqrt hpos.le
  field_simp [hpos.ne', hspos.ne']
  generalize Real.sqrt (γ z) = t at hsq ⊢
  rw [← hsq]
  ring

/-- **Exact `H¹` Liouville Conormal Identity (Identity B):**
for `s = √γ` with `tsupport (γ - 1) ⊆ openBox2C L`, ANY `W ∈ H1Box2 L`, `V = s · W`, and ANY
`φ ∈ C²` (NO boundary condition on `φ`!):
`h1IsoBilin2 L γ W (embH1Box2 (s⁻¹ φ)) = ∫_{box2C L} (V₁ ∂_x φ + V₂ ∂_y φ - V₀ q_γ φ)`. -/
theorem h1_liouville_conormal_eq {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ : ℂ → ℝ} (hγ : ContDiff ℝ 2 γ) (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max)
    (hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C L)
    (W : H1Box2 L) {φ : ℂ → ℝ} (hφ : ContDiff ℝ 2 φ) :
    h1IsoBilin2 L γ W
        (embH1Box2 L hL (fun w => (Real.sqrt (γ w))⁻¹ * φ w)
          (((contDiff_inv_sqrt_cond hc_min hγ hbnd).mul hφ).of_le (by norm_num))) =
      ∫ z in box2C L,
        ((h1MulSmooth2 (fun w => Real.sqrt (γ w))
            ((contDiff_sqrt_cond hc_min hγ hbnd).of_le (by norm_num)) W).1 z 1 * d2C 0 φ z +
         (h1MulSmooth2 (fun w => Real.sqrt (γ w))
            ((contDiff_sqrt_cond hc_min hγ hbnd).of_le (by norm_num)) W).1 z 2 * d2C 1 φ z -
         (h1MulSmooth2 (fun w => Real.sqrt (γ w))
            ((contDiff_sqrt_cond hc_min hγ hbnd).of_le (by norm_num)) W).1 z 0 *
            liouvillePot2D γ z * φ z) := by
  let s : ℂ → ℝ := fun z => Real.sqrt (γ z)
  have hs : ContDiff ℝ 2 s := contDiff_sqrt_cond hc_min hγ hbnd
  have hs_inv : ContDiff ℝ 2 (fun z => (s z)⁻¹) := contDiff_inv_sqrt_cond hc_min hγ hbnd
  let V : H1Box2 L := h1MulSmooth2 s (hs.of_le (by norm_num)) W
  have hibp : ∀ j : Fin 2,
      ∫ z in box2C L, (W.1 z 0 * d2C j (fun w => d2C j s w * φ w) z +
        W.1 z j.succ * (d2C j s z * φ z)) = 0 := fun j =>
    h1Box2_weak_deriv_integral W ((contDiff_d2C (n := 1) hs j).mul (hφ.of_le (by norm_num)))
      (vanishesBoxBdry2_of_tsupport_subset
        ((tsupport_mul_subset_left (f := d2C j s) (g := φ)).trans
          (tsupport_d2C_sqrt_subset hsupp j))) j
  have hi0 : Integrable (fun z => W.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z +
      W.1 z 1 * (d2C 0 s z * φ z)) (μBox2 L) :=
    integrable_ibpTest_pairing W ((contDiff_d2C (n := 1) hs 0).mul (hφ.of_le (by norm_num))) 0
  have hi1 : Integrable (fun z => W.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z +
      W.1 z 2 * (d2C 1 s z * φ z)) (μBox2 L) :=
    integrable_ibpTest_pairing W ((contDiff_d2C (n := 1) hs 1).mul (hφ.of_le (by norm_num))) 1
  have hi_ibp_sum : Integrable (fun z =>
      (W.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + W.1 z 1 * (d2C 0 s z * φ z)) +
      (W.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + W.1 z 2 * (d2C 1 s z * φ z)))
      (μBox2 L) := hi0.add hi1
  have hsum_zero : ∫ z in box2C L,
      ((W.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + W.1 z 1 * (d2C 0 s z * φ z)) +
       (W.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + W.1 z 2 * (d2C 1 s z * φ z))) = 0 := by
    have h0 : ∫ z in box2C L,
        (W.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + W.1 z 1 * (d2C 0 s z * φ z)) = 0 :=
      hibp 0
    have h1 : ∫ z in box2C L,
        (W.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + W.1 z 2 * (d2C 1 s z * φ z)) = 0 :=
      hibp 1
    rw [integral_add hi0 hi1, h0, h1, add_zero]
  have hi_rhs : Integrable (fun z =>
      V.1 z 1 * d2C 0 φ z + V.1 z 2 * d2C 1 φ z -
        V.1 z 0 * liouvillePot2D γ z * φ z) (μBox2 L) := by
    have h1 : Integrable (fun z => V.1 z 1 * d2C 0 φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 1 V.1)).integrable_mul
        (memLp_two_μBox2_of_continuous L (continuous_d2C (hφ.of_le (by norm_num)) 0))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 1 V.1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    have h2 : Integrable (fun z => V.1 z 2 * d2C 1 φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 2 V.1)).integrable_mul
        (memLp_two_μBox2_of_continuous L (continuous_d2C (hφ.of_le (by norm_num)) 1))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 2 V.1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    have h3 : Integrable (fun z => V.1 z 0 * (liouvillePot2D γ z * φ z)) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 0 V.1)).integrable_mul
        (memLp_two_μBox2_of_continuous L
          ((continuous_liouvillePot2D hc_min hγ hbnd).mul hφ.continuous))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 0 V.1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    refine ((h1.add h2).sub h3).congr
      (Eventually.of_forall fun z => by dsimp only [Pi.sub_apply, Pi.add_apply]; ring)
  have hsub0 : ∫ z in box2C L,
        (V.1 z 1 * d2C 0 φ z + V.1 z 2 * d2C 1 φ z - V.1 z 0 * liouvillePot2D γ z * φ z) =
      ∫ z in box2C L,
        ((V.1 z 1 * d2C 0 φ z + V.1 z 2 * d2C 1 φ z - V.1 z 0 * liouvillePot2D γ z * φ z) -
         ((W.1 z 0 * d2C 0 (fun w => d2C 0 s w * φ w) z + W.1 z 1 * (d2C 0 s z * φ z)) +
          (W.1 z 0 * d2C 1 (fun w => d2C 1 s w * φ w) z + W.1 z 2 * (d2C 1 s z * φ z)))) := by
    rw [integral_sub hi_rhs hi_ibp_sum, hsum_zero, sub_zero]
  change h1IsoBilin2 L γ W _ =
    ∫ z in box2C L, (V.1 z 1 * d2C 0 φ z + V.1 z 2 * d2C 1 φ z - V.1 z 0 * liouvillePot2D γ z * φ z)
  rw [hsub0]
  unfold h1IsoBilin2
  refine integral_congr_ae ?_
  filter_upwards [h1MulSmooth2_coeFn s (hs.of_le (by norm_num)) W,
    embH1Box2_coeFn hL (fun w => (Real.sqrt (γ w))⁻¹ * φ w)
      (((contDiff_inv_sqrt_cond hc_min hγ hbnd).mul hφ).of_le (by norm_num))] with z hzV hzψ
  have hV : V.1 z = mulSmoothJet2 s z (W.1 z) := hzV
  rw [hzψ, hV]
  simp only [mulSmoothJet2, jet3, WithLp.ofLp_toLp, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val]
  rw [liouvillePot2D, laplacian_real_eq_sum_d2C hs z]
  dsimp only [s]
  rw [d2C_mul (hs_inv.differentiable (by norm_num) z) (hφ.differentiable (by norm_num) z) 0,
    d2C_mul (hs_inv.differentiable (by norm_num) z) (hφ.differentiable (by norm_num) z) 1,
    d2C_inv_sqrt hc_min hγ hbnd 0 z, d2C_inv_sqrt hc_min hγ hbnd 1 z,
    d2C_mul ((contDiff_d2C (n := 1) hs 0).differentiable one_ne_zero z)
      (hφ.differentiable (by norm_num) z) 0,
    d2C_mul ((contDiff_d2C (n := 1) hs 1).differentiable one_ne_zero z)
      (hφ.differentiable (by norm_num) z) 1]
  dsimp only [s]
  have hpos : 0 < γ z := lt_of_lt_of_le hc_min (hbnd z).1
  have hspos : 0 < Real.sqrt (γ z) := Real.sqrt_pos.mpr hpos
  have hsq : Real.sqrt (γ z) * Real.sqrt (γ z) = γ z := Real.mul_self_sqrt hpos.le
  field_simp [hpos.ne', hspos.ne']
  generalize Real.sqrt (γ z) = t at hsq ⊢
  rw [← hsq]
  ring

/-- Helper for a single real component of the `H¹` Liouville DtN gluing step. -/
private lemma glue_real_component_2D {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hdtn : HasEqualWeakH1DtN2D hL hc_min hγ₁.continuous hγ₂.continuous hbnd₁ hbnd₂)
    (U : H1Box2 L) (w : ℕ → ℂ → ℝ) (hw : ∀ n, ContDiff ℝ 2 (w n))
    (hF_cl : ∀ F : StrongDual ℝ (H1Box2 L),
      (∀ n, F (embH1Box2 L hL (w n) ((hw n).of_le (by norm_num))) = 0) → F U = 0)
    (hU_weak : ∀ ψ : ℂ → ℝ, ContDiff ℝ 2 ψ → HasCompactSupport ψ → tsupport ψ ⊆ openBox2C L →
      ∫ z in box2C L, U.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z) = 0) :
    ∃ V : H1Box2 L, ∀ φ : ℂ → ℝ, ContDiff ℝ 2 φ →
      ∫ z in box2C L,
        (V.1 z 0 * (Δ φ z + liouvillePot2D γ₂ z * φ z) -
          U.1 z 0 * (Δ φ z + liouvillePot2D γ₁ z * φ z)) = 0 := by
  let s₁ : ℂ → ℝ := fun z => Real.sqrt (γ₁ z)
  let s₂ : ℂ → ℝ := fun z => Real.sqrt (γ₂ z)
  have hs₁ := contDiff_sqrt_cond hc_min hγ₁ hbnd₁
  have hs₂ := contDiff_sqrt_cond hc_min hγ₂ hbnd₂
  have hs₁_inv := contDiff_inv_sqrt_cond hc_min hγ₁ hbnd₁
  have hs₂_inv := contDiff_inv_sqrt_cond hc_min hγ₂ hbnd₂
  let W₁ : H1Box2 L := h1MulSmooth2 (fun z => (s₁ z)⁻¹) (hs₁_inv.of_le (by norm_num)) U
  -- Step 1: W₁ is weakly γ₁-harmonic in H1Box2 L
  have hW₁_harm : ∀ e ∈ H10Box2 L hL, h1IsoBilin2 L γ₁ W₁ e = 0 := by
    let S : Set (H1Box2 L) := { e : H1Box2 L | h1IsoBilin2 L γ₁ W₁ e = 0 }
    have hS_closed : IsClosed S := by
      have hc : Continuous (fun e : H1Box2 L => h1IsoBilin2 L γ₁ W₁ e) := by
        have heq : (fun e : H1Box2 L => h1IsoBilin2 L γ₁ W₁ e) =
            fun e => ⟪W₁.1, mulIsoGrad2 hc_min hγ₁.continuous hbnd₁ e.1⟫ :=
          funext fun e => h1IsoBilin2_eq_inner hc_min hγ₁.continuous hbnd₁ W₁ e
        rw [heq]
        exact continuous_const.inner
          ((mulIsoGrad2 hc_min hγ₁.continuous hbnd₁).continuous.comp continuous_subtype_val)
      exact isClosed_eq hc continuous_const
    have hsub : (H10Smooth2 L hL : Set (H1Box2 L)) ⊆ S := by
      rintro _ ⟨φ, hφ, hφc, hφs, rfl⟩
      change h1IsoBilin2 L γ₁ W₁ (embH1Box2 L hL φ (hφ.of_le (by norm_num))) = 0
      rw [h1_liouville_interior_weak_eq hL hc_min hγ₁ hbnd₁ U hφ hφs,
        hU_weak (fun w => s₁ w * φ w) (hs₁.mul hφ) hφc.mul_left
          ((tsupport_mul_subset_right (f := s₁) (g := φ)).trans hφs), neg_zero]
    exact fun e he => closure_minimal hsub hS_closed he
  have hW₁_lift : W₁ = weakIsoDirichletLift2D hL hc_min hγ₁.continuous hbnd₁ W₁ :=
    weakIsoDirichletLift2D_unique hL hc_min hγ₁.continuous hbnd₁
      (by rw [sub_self]; exact (H10Box2 L hL).zero_mem) hW₁_harm
  -- Step 2: Define W₂ := lift₂(W₁) and V := s₂ · W₂
  let W₂ : H1Box2 L := weakIsoDirichletLift2D hL hc_min hγ₂.continuous hbnd₂ W₁
  obtain ⟨hW₂_sub, hW₂_harm⟩ := weakIsoDirichletLift2D_spec hL hc_min hγ₂.continuous hbnd₂ W₁
  let V : H1Box2 L := h1MulSmooth2 s₂ (hs₂.of_le (by norm_num)) W₂
  refine ⟨V, fun φ hφ => ?_⟩
  -- Step 3: Equality of conormal pairings via H10 + weak-* cluster inheritance of DtN equality
  let ψ₁ : ℂ → ℝ := fun z => (s₁ z)⁻¹ * φ z
  let ψ₂ : ℂ → ℝ := fun z => (s₂ z)⁻¹ * φ z
  have hψ₁ : ContDiff ℝ 2 ψ₁ := hs₁_inv.mul hφ
  have hψ₂ : ContDiff ℝ 2 ψ₂ := hs₂_inv.mul hφ
  have hψ_diff_H10 :
      embH1Box2 L hL ψ₂ (hψ₂.of_le (by norm_num)) - embH1Box2 L hL ψ₁ (hψ₁.of_le (by norm_num)) ∈
        H10Box2 L hL := by
    rw [← embH1Box2_sub hL (hψ₂.of_le (by norm_num)) (hψ₁.of_le (by norm_num))]
    have hts : tsupport (fun z => ψ₂ z - ψ₁ z) ⊆ openBox2C L := by
      have heq : (fun z => ψ₂ z - ψ₁ z) =
          fun z => (((s₂ z)⁻¹ - 1) - ((s₁ z)⁻¹ - 1)) * φ z := by funext z; dsimp [ψ₁, ψ₂]; ring
      rw [heq]
      refine (tsupport_mul_subset_left
        (f := fun z => ((s₂ z)⁻¹ - 1) - ((s₁ z)⁻¹ - 1)) (g := φ)).trans
        ((tsupport_sub (f := fun z => (s₂ z)⁻¹ - 1) (g := fun z => (s₁ z)⁻¹ - 1)).trans
          (Set.union_subset ?_ ?_))
      · exact tsupport_inv_sqrt_sub_one_subset hsupp₂
      · exact tsupport_inv_sqrt_sub_one_subset hsupp₁
    have hcs : HasCompactSupport (fun z => ψ₂ z - ψ₁ z) :=
      HasCompactSupport.intro (isCompact_closedBox2C L) fun z hz =>
        image_eq_zero_of_notMem_tsupport (f := fun z => ψ₂ z - ψ₁ z) fun h =>
          hz (box2C_subset_closedBox2C L (openBox2C_subset_box2C L (hts h)))
    exact subset_closure ⟨fun z => ψ₂ z - ψ₁ z, hψ₂.sub hψ₁, hcs, hts, rfl⟩
  have hB2_eq : h1IsoBilin2 L γ₂ W₂ (embH1Box2 L hL ψ₂ (hψ₂.of_le (by norm_num))) =
      h1IsoBilin2 L γ₂ W₂ (embH1Box2 L hL ψ₁ (hψ₁.of_le (by norm_num))) := by
    have h0 := hW₂_harm _ hψ_diff_H10
    rw [h1IsoBilin2_sub_right hc_min hγ₂.continuous hbnd₂] at h0
    linarith
  have hB12_eq : h1IsoBilin2 L γ₂ W₂ (embH1Box2 L hL ψ₁ (hψ₁.of_le (by norm_num))) =
      h1IsoBilin2 L γ₁ W₁ (embH1Box2 L hL ψ₁ (hψ₁.of_le (by norm_num))) := by
    let hψ₁_H1 : H1Box2 L := embH1Box2 L hL ψ₁ (hψ₁.of_le (by norm_num))
    let mulInv : H1Box2 L →L[ℝ] H1Box2 L :=
      h1MulSmooth2 (fun z => (s₁ z)⁻¹) (hs₁_inv.of_le (by norm_num))
    let F : StrongDual ℝ (H1Box2 L) :=
      (weakIsoDtNPairing2D_clm_left hL hc_min hγ₂.continuous hbnd₂ hψ₁_H1 -
       weakIsoDtNPairing2D_clm_left hL hc_min hγ₁.continuous hbnd₁ hψ₁_H1).comp mulInv
    have hFU : F U = 0 := hF_cl F fun n => by
      change weakIsoDtNPairing2D hL hc_min hγ₂.continuous hbnd₂
          (mulInv (embH1Box2 L hL (w n) ((hw n).of_le (by norm_num)))) hψ₁_H1 -
        weakIsoDtNPairing2D hL hc_min hγ₁.continuous hbnd₁
          (mulInv (embH1Box2 L hL (w n) ((hw n).of_le (by norm_num)))) hψ₁_H1 = 0
      have hmn : mulInv (embH1Box2 L hL (w n) ((hw n).of_le (by norm_num))) =
          embH1Box2 L hL (fun z => (s₁ z)⁻¹ * w n z)
            ((hs₁_inv.mul (hw n)).of_le (by norm_num)) :=
        h1MulSmooth2_embH1Box2 hL (hs₁_inv.of_le (by norm_num)) ((hw n).of_le (by norm_num))
      rw [hmn]
      have heq := hdtn (fun z => (s₁ z)⁻¹ * w n z) ψ₁ (hs₁_inv.mul (hw n)) hψ₁
      dsimp only [hψ₁_H1]
      linarith
    have hFU' : h1IsoBilin2 L γ₂ W₂ hψ₁_H1 -
        h1IsoBilin2 L γ₁ (weakIsoDirichletLift2D hL hc_min hγ₁.continuous hbnd₁ W₁) hψ₁_H1 = 0 :=
      hFU
    rw [← hW₁_lift] at hFU'
    linarith
  have hconorm : h1IsoBilin2 L γ₂ W₂ (embH1Box2 L hL ψ₂ (hψ₂.of_le (by norm_num))) -
      h1IsoBilin2 L γ₁ W₁ (embH1Box2 L hL ψ₁ (hψ₁.of_le (by norm_num))) = 0 := by
    linarith
  -- Step 4: Zero-boundary Laplacian IBP on V - U = (W₂ - W₁) + (s₂ - 1) W₂ - (s₁ - 1) W₁
  have hU_eq : U = h1MulSmooth2 s₁ (hs₁.of_le (by norm_num)) W₁ := by
    dsimp only [W₁]
    rw [h1MulSmooth2_comp]
    have hone : (fun z => s₁ z * (s₁ z)⁻¹) = fun _ => (1 : ℝ) :=
      funext fun z => mul_inv_cancel₀
        (Real.sqrt_pos.mpr (lt_of_lt_of_le hc_min (hbnd₁ z).1)).ne'
    have hmul1 : ∀ (f : ℂ → ℝ) (hf : ContDiff ℝ 1 f), f = (fun _ => (1 : ℝ)) →
        h1MulSmooth2 f hf U = U := by
      rintro _ hf rfl; exact h1MulSmooth2_one U
    exact (hmul1 _ _ hone).symm
  have hVU_split : V - U =
      (W₂ - W₁) +
      h1MulSmooth2 (fun z => s₂ z - 1) ((hs₂.sub contDiff_const).of_le (by norm_num)) W₂ -
      h1MulSmooth2 (fun z => s₁ z - 1) ((hs₁.sub contDiff_const).of_le (by norm_num)) W₁ := by
    have hsplit_s : ∀ {s : ℂ → ℝ} (hs' : ContDiff ℝ 1 s) (W : H1Box2 L),
        h1MulSmooth2 s hs' W = W + h1MulSmooth2 (fun z => s z - 1) (hs'.sub contDiff_const) W :=
      fun {s} hs' W => by
        apply Subtype.ext; apply Lp.ext
        filter_upwards [h1MulSmooth2_coeFn s hs' W,
          Lp.coeFn_add W.1 (h1MulSmooth2 (fun z => s z - 1) (hs'.sub contDiff_const) W).1,
          h1MulSmooth2_coeFn (fun z => s z - 1) (hs'.sub contDiff_const) W] with z h1 h2 h3
        rw [h1, Submodule.coe_add, h2]; dsimp only [Pi.add_apply]; rw [h3]
        have hd0 : d2C 0 (fun w => s w - 1) z = d2C 0 s z := by
          unfold d2C
          rw [show (fun w => s w - 1) = fun w => s w + (-1 : ℝ) by funext w; ring,
            fderiv_add_const]
        have hd1 : d2C 1 (fun w => s w - 1) z = d2C 1 s z := by
          unfold d2C
          rw [show (fun w => s w - 1) = fun w => s w + (-1 : ℝ) by funext w; ring,
            fderiv_add_const]
        ext k; fin_cases k <;> simp [mulSmoothJet2, hd0, hd1] <;> ring
    dsimp only [V]
    conv_lhs => rw [hU_eq, hsplit_s (hs₂.of_le (by norm_num)) W₂,
      hsplit_s (hs₁.of_le (by norm_num)) W₁]
    abel
  have hibp_VU : ∫ z in box2C L,
      ((V - U).1 z 0 * Δ φ z + (V - U).1 z 1 * d2C 0 φ z + (V - U).1 z 2 * d2C 1 φ z) = 0 := by
    have hΔc : Continuous (Δ φ) := by
      have heq : Δ φ = fun z => d2C 0 (d2C 0 φ) z + d2C 1 (d2C 1 φ) z :=
        funext (laplacian_real_eq_sum_d2C hφ)
      rw [heq]
      exact (continuous_d2C (contDiff_d2C (n := 1) hφ 0) 0).add
        (continuous_d2C (contDiff_d2C (n := 1) hφ 1) 1)
    let tVec : ℂ → EuclideanSpace ℝ (Fin 3) := fun z =>
      WithLp.toLp 2 ![Δ φ z, d2C 0 φ z, d2C 1 φ z]
    have ht_c : Continuous tVec := by
      refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun k => ?_)
      fin_cases k
      · exact hΔc
      · exact continuous_d2C (hφ.of_le (by norm_num)) 0
      · exact continuous_d2C (hφ.of_le (by norm_num)) 1
    let tLp : H1Ambient2 L := (memLp_two_μBox2_of_continuous L ht_c).toLp tVec
    have hlin : ∀ Z : H1Box2 L,
        ∫ z in box2C L, (Z.1 z 0 * Δ φ z + Z.1 z 1 * d2C 0 φ z + Z.1 z 2 * d2C 1 φ z) =
          ⟪Z.1, tLp⟫ := fun Z => by
      rw [MeasureTheory.L2.inner_def]
      refine integral_congr_ae ?_
      filter_upwards [(memLp_two_μBox2_of_continuous L ht_c).coeFn_toLp] with z hz
      dsimp only [tLp]; rw [hz, EuclideanSpace.inner_eq_star_dotProduct]
      simp only [star_trivial, dotProduct, Fin.sum_univ_three, tVec,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring
    rw [hlin (V - U), hVU_split, Submodule.coe_sub, Submodule.coe_add, inner_sub_left,
      inner_add_left, ← hlin (W₂ - W₁), ← hlin (h1MulSmooth2 _ _ W₂), ← hlin (h1MulSmooth2 _ _ W₁),
      h10_ibp_laplacian_2D hL hW₂_sub hφ,
      h1MulSmooth2_vanish_ibp_laplacian _
        (vanishesBoxBdry2_of_tsupport_subset (tsupport_sqrt_sub_one_subset hsupp₂)) hφ W₂,
      h1MulSmooth2_vanish_ibp_laplacian _
        (vanishesBoxBdry2_of_tsupport_subset (tsupport_sqrt_sub_one_subset hsupp₁)) hφ W₁]
    ring
  -- Step 5: Combine Identity B (k = 1, 2) with hibp_VU!
  rw [h1_liouville_conormal_eq hL hc_min hγ₂ hbnd₂ hsupp₂ W₂ hφ,
      h1_liouville_conormal_eq hL hc_min hγ₁ hbnd₁ hsupp₁ W₁ hφ] at hconorm
  have hiB : ∀ (Z : H1Box2 L) {γ : ℂ → ℝ} (hγ : ContDiff ℝ 2 γ)
      (hbnd : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max),
      Integrable (fun z => Z.1 z 1 * d2C 0 φ z + Z.1 z 2 * d2C 1 φ z -
        Z.1 z 0 * liouvillePot2D γ z * φ z) (μBox2 L) := fun Z {γ} hγ hbnd => by
    have h1 : Integrable (fun z => Z.1 z 1 * d2C 0 φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 1 Z.1)).integrable_mul
        (memLp_two_μBox2_of_continuous L (continuous_d2C (hφ.of_le (by norm_num)) 0))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 1 Z.1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    have h2 : Integrable (fun z => Z.1 z 2 * d2C 1 φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 2 Z.1)).integrable_mul
        (memLp_two_μBox2_of_continuous L (continuous_d2C (hφ.of_le (by norm_num)) 1))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 2 Z.1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    have h3 : Integrable (fun z => Z.1 z 0 * (liouvillePot2D γ z * φ z)) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 0 Z.1)).integrable_mul
        (memLp_two_μBox2_of_continuous L
          ((continuous_liouvillePot2D hc_min hγ hbnd).mul hφ.continuous))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 0 Z.1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    exact ((h1.add h2).sub h3).congr
      (Eventually.of_forall fun z => by dsimp only [Pi.sub_apply, Pi.add_apply]; ring)
  have hi_VU : Integrable (fun z =>
      (V - U).1 z 0 * Δ φ z + (V - U).1 z 1 * d2C 0 φ z +
        (V - U).1 z 2 * d2C 1 φ z) (μBox2 L) := by
    have hΔc : Continuous (Δ φ) := by
      have heq : Δ φ = fun z => d2C 0 (d2C 0 φ) z + d2C 1 (d2C 1 φ) z :=
        funext (laplacian_real_eq_sum_d2C hφ)
      rw [heq]
      exact (continuous_d2C (contDiff_d2C (n := 1) hφ 0) 0).add
        (continuous_d2C (contDiff_d2C (n := 1) hφ 1) 1)
    have h0 : Integrable (fun z => (V - U).1 z 0 * Δ φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 0 (V - U).1)).integrable_mul
        (memLp_two_μBox2_of_continuous L hΔc)).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 0 (V - U).1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    have h1 : Integrable (fun z => (V - U).1 z 1 * d2C 0 φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 1 (V - U).1)).integrable_mul
        (memLp_two_μBox2_of_continuous L (continuous_d2C (hφ.of_le (by norm_num)) 0))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 1 (V - U).1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    have h2 : Integrable (fun z => (V - U).1 z 2 * d2C 1 φ z) (μBox2 L) := by
      refine ((Lp.memLp (h1CoordLp2 L 2 (V - U).1)).integrable_mul
        (memLp_two_μBox2_of_continuous L (continuous_d2C (hφ.of_le (by norm_num)) 1))).congr ?_
      filter_upwards [h1CoordLp2_coeFn L 2 (V - U).1] with z hz
      dsimp only [Pi.mul_apply]; rw [hz]
    exact (h0.add h1).add h2
  have hU_rep : h1MulSmooth2 s₁ (hs₁.of_le (by norm_num)) W₁ = U := hU_eq.symm
  rw [hU_rep] at hconorm
  have hcomb : ∫ z in box2C L,
      (((V - U).1 z 0 * Δ φ z + (V - U).1 z 1 * d2C 0 φ z + (V - U).1 z 2 * d2C 1 φ z) -
       ((V.1 z 1 * d2C 0 φ z + V.1 z 2 * d2C 1 φ z - V.1 z 0 * liouvillePot2D γ₂ z * φ z) -
        (U.1 z 1 * d2C 0 φ z + U.1 z 2 * d2C 1 φ z -
          U.1 z 0 * liouvillePot2D γ₁ z * φ z))) = 0 := by
    have hiB_sub : Integrable (fun z =>
        (V.1 z 1 * d2C 0 φ z + V.1 z 2 * d2C 1 φ z - V.1 z 0 * liouvillePot2D γ₂ z * φ z) -
        (U.1 z 1 * d2C 0 φ z + U.1 z 2 * d2C 1 φ z - U.1 z 0 * liouvillePot2D γ₁ z * φ z))
        (μBox2 L) := (hiB V hγ₂ hbnd₂).sub (hiB U hγ₁ hbnd₁)
    rw [integral_sub hi_VU hiB_sub,
      integral_sub (hiB V hγ₂ hbnd₂) (hiB U hγ₁ hbnd₁), hibp_VU, hconorm, sub_self]
  rw [← hcomb]
  refine integral_congr_ae ?_
  filter_upwards [Lp.coeFn_sub V.1 U.1] with z hz
  change V.1 z 0 * (Δ φ z + liouvillePot2D γ₂ z * φ z) -
      U.1 z 0 * (Δ φ z + liouvillePot2D γ₁ z * φ z) = _
  have hsub_z : (V - U).1 z = V.1 z - U.1 z := hz
  rw [hsub_z]
  simp only [PiLp.sub_apply]
  ring

/-- **Main Gluing Theorem (`HasEqualWeakH1DtN2D → ExteriorDataSubset`):**
equal weak `H¹(box2C L)` conormal DtN maps on `C²` traces imply Bukhgeim's `ExteriorDataSubset`
condition for the Liouville potentials `liouvillePot2DC γ₁, liouvillePot2DC γ₂` on `disc L`! -/
theorem hasEqualWeakH1DtN2D_implies_exteriorDataSubset {L c_min C_max : ℝ} (hL : 0 < L)
    (hc_min : 0 < c_min) {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hdtn : HasEqualWeakH1DtN2D hL hc_min hγ₁.continuous hγ₂.continuous hbnd₁ hbnd₂) :
    ExteriorDataSubset L (liouvillePot2DC γ₁) (liouvillePot2DC γ₂) := by
  intro u₁ hu₁
  obtain ⟨Q₁, hQ₁_nn, hQ₁⟩ := exists_bound_liouvillePot2D hc_min hγ₁ hbnd₁ hsupp₁
  obtain ⟨U_re, U_im, w_re, w_im, hw_re, hw_im, hae_re, hae_im, hF_re, hF_im⟩ :=
    isWeakSol_mem_H1Box2_with_smooth_cluster hL hQ₁_nn
      (continuous_liouvillePot2D hc_min hγ₁ hbnd₁).measurable hQ₁ hu₁
  -- Check U_re and U_im solve (Δ + q₁) U = 0 weakly on openBox2C L
  have hU_weak : ∀ (P : ℂ →L[ℝ] ℝ) (U : H1Box2 L),
      ((fun z => U.1 z 0) =ᵐ[μBox2 L] fun z => P (u₁ z)) →
      ∀ ψ : ℂ → ℝ, ContDiff ℝ 2 ψ → HasCompactSupport ψ → tsupport ψ ⊆ openBox2C L →
        ∫ z in box2C L, U.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z) = 0 := by
    intro P U hae ψ hψ hψc hψs
    let ψC : ℂ → ℂ := fun z => (ψ z : ℂ)
    have hψC : ContDiff ℝ 2 ψC := Complex.ofRealCLM.contDiff.comp hψ
    have hψCc : HasCompactSupport ψC := hψc.comp_left Complex.ofReal_zero
    have hψCs : tsupport ψC ⊆ disc L :=
      ((tsupport_comp_subset Complex.ofReal_zero ψ).trans hψs).trans
        ((openBox2C_subset_box2C L).trans (box2C_subset_disc hL))
    have h0 := hu₁.2 ψC hψC hψCc hψCs
    have hΔψ : ∀ z, Δ ψC z = (Δ ψ z : ℂ) := fun z => by
      have hc : ψC = Complex.ofRealCLM ∘ ψ := rfl
      rw [hc, hψ.contDiffAt.laplacian_CLM_comp_left]; rfl
    have hΔψ_c : Continuous (Δ ψ) := by
      have heq : Δ ψ = fun z => d2C 0 (d2C 0 ψ) z + d2C 1 (d2C 1 ψ) z :=
        funext (laplacian_real_eq_sum_d2C hψ)
      rw [heq]
      exact (continuous_d2C (contDiff_d2C (n := 1) hψ 0) 0).add
        (continuous_d2C (contDiff_d2C (n := 1) hψ 1) 1)
    have hsupp_in : ∀ z ∉ box2C L, u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z) = 0 := by
      intro z hz
      have hnot : z ∉ tsupport ψ := fun h => hz (openBox2C_subset_box2C L (hψs h))
      have hnotC : z ∉ tsupport ψC := fun h => hnot (tsupport_comp_subset Complex.ofReal_zero ψ h)
      rw [laplacian_eq_zero_of_notMem_tsupport hnotC, image_eq_zero_of_notMem_tsupport hnotC]
      simp
    have hint_D : Integrable (fun z => u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) (μD L) := by
      have htest : IsTest L ψC := ⟨hψC, hψCc, hψCs, by
        have heq : Δ ψC = fun z => (Δ ψ z : ℂ) := funext hΔψ
        rw [heq]; exact Complex.continuous_ofReal.comp hΔψ_c⟩
      obtain ⟨Cψ, hCψ⟩ := htest.exists_bound
      obtain ⟨CΔ, hCΔ⟩ := htest.exists_bound_laplacian
      exact integrable_mul_of_bound hu₁.1
        ((htest.continuous_laplacian.add
          ((Complex.continuous_ofReal.comp (continuous_liouvillePot2D hc_min hγ₁ hbnd₁)).mul
            hψC.continuous)).aestronglyMeasurable)
        (C := CΔ + Q₁ * Cψ) fun z => (norm_add_le _ _).trans
          (add_le_add (hCΔ z) (by
            rw [norm_mul, liouvillePot2DC, Complex.norm_real, Real.norm_eq_abs]
            exact mul_le_mul (hQ₁ z) (hCψ z) (norm_nonneg _) hQ₁_nn))
    have hP0 := congrArg P h0
    rw [map_zero, ← P.integral_comp_comm hint_D] at hP0
    have hbox_eq : ∫ z in box2C L, P (u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) =
        ∫ z in disc L, P (u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) := by
      rw [setIntegral_eq_integral_of_forall_compl_eq_zero
          (fun z hz => by rw [hsupp_in z hz, map_zero]),
        setIntegral_eq_integral_of_forall_compl_eq_zero (fun z hz => by
          rw [hsupp_in z (fun hb => hz (box2C_subset_disc hL hb)), map_zero])]
    have hcongr : ∫ z in box2C L, U.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z) =
        ∫ z in box2C L, P (u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) := by
      refine integral_congr_ae ?_
      filter_upwards [hae] with z hz
      rw [hz, hΔψ z]
      have hsc : u₁ z * ((Δ ψ z : ℂ) + liouvillePot2DC γ₁ z * ψC z) =
          (Δ ψ z + liouvillePot2D γ₁ z * ψ z) • u₁ z := by
        dsimp only [liouvillePot2DC, ψC]; rw [Complex.real_smul]; push_cast; ring
      rw [hsc, map_smul, smul_eq_mul, mul_comm]
    rw [hcongr, hbox_eq]; exact hP0
  obtain ⟨V_re, hV_re⟩ := glue_real_component_2D hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂ hsupp₁ hsupp₂
    hdtn U_re w_re hw_re hF_re (hU_weak Complex.reCLM U_re hae_re)
  obtain ⟨V_im, hV_im⟩ := glue_real_component_2D hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂ hsupp₁ hsupp₂
    hdtn U_im w_im hw_im hF_im (hU_weak Complex.imCLM U_im hae_im)
  -- Glue v on disc L
  classical
  let v : ℂ → ℂ := fun z =>
    if z ∈ box2C L then (V_re.1 z 0 : ℂ) + Complex.I * (V_im.1 z 0 : ℂ) else u₁ z
  have hv_memLp : MemLp v 2 (μD L) := by
    have hV_box : MemLp (fun z => (V_re.1 z 0 : ℂ) + Complex.I * (V_im.1 z 0 : ℂ)) 2 (μBox2 L) := by
      have hre : MemLp (fun z => (V_re.1 z 0 : ℂ)) 2 (μBox2 L) := by
        have h1 : MemLp (fun z => V_re.1 z 0) 2 (μBox2 L) :=
          (Lp.memLp (h1CoordLp2 L 0 V_re.1)).ae_eq (h1CoordLp2_coeFn L 0 V_re.1)
        exact Complex.ofRealCLM.comp_memLp' h1
      have him : MemLp (fun z => (V_im.1 z 0 : ℂ)) 2 (μBox2 L) := by
        have h1 : MemLp (fun z => V_im.1 z 0) 2 (μBox2 L) :=
          (Lp.memLp (h1CoordLp2 L 0 V_im.1)).ae_eq (h1CoordLp2_coeFn L 0 V_im.1)
        exact Complex.ofRealCLM.comp_memLp' h1
      exact hre.add (him.const_mul Complex.I)
    have h1 : MemLp ((box2C L).indicator
        (fun z => (V_re.1 z 0 : ℂ) + Complex.I * (V_im.1 z 0 : ℂ))) 2 (μD L) := by
      rw [memLp_indicator_iff_restrict (measurableSet_box2C L).nullMeasurableSet,
        Measure.restrict_restrict (measurableSet_box2C L),
        Set.inter_eq_left.mpr (box2C_subset_disc hL)]
      exact hV_box
    have h2 : MemLp ((box2C L)ᶜ.indicator u₁) 2 (μD L) :=
      hu₁.1.indicator (measurableSet_box2C L).compl.nullMeasurableSet
    refine (h1.add h2).ae_eq (Eventually.of_forall fun z => ?_)
    by_cases hz : z ∈ box2C L <;> simp [v, hz]
  -- Verify IsWeakSol L (liouvillePot2DC γ₂) v
  have hv_weak : IsWeakSol L (liouvillePot2DC γ₂) v := by
    refine ⟨hv_memLp, fun φ hφ hφc hφs => ?_⟩
    -- Reduce to real test functions φ_r = re φ, φ_i = im φ
    have hreal_test : ∀ (ψ : ℂ → ℝ) (hψ : ContDiff ℝ 2 ψ),
        HasCompactSupport ψ → tsupport ψ ⊆ disc L →
        ∫ z, v z * (Δ (fun w => (ψ w : ℂ)) z + liouvillePot2DC γ₂ z * (ψ z : ℂ)) ∂μD L = 0 := by
      intro ψ hψ hψc hψs
      let ψC : ℂ → ℂ := fun z => (ψ z : ℂ)
      have hψC : ContDiff ℝ 2 ψC := Complex.ofRealCLM.contDiff.comp hψ
      have hψCc : HasCompactSupport ψC := hψc.comp_left Complex.ofReal_zero
      have hψCs : tsupport ψC ⊆ disc L :=
        (tsupport_comp_subset Complex.ofReal_zero ψ).trans hψs
      have hΔψ : ∀ z, Δ ψC z = (Δ ψ z : ℂ) := fun z => by
        have hc : ψC = Complex.ofRealCLM ∘ ψ := rfl
        rw [hc, hψ.contDiffAt.laplacian_CLM_comp_left]; rfl
      have hΔψ_c : Continuous (Δ ψ) := by
        have heq : Δ ψ = fun z => d2C 0 (d2C 0 ψ) z + d2C 1 (d2C 1 ψ) z :=
          funext (laplacian_real_eq_sum_d2C hψ)
        rw [heq]
        exact (continuous_d2C (contDiff_d2C (n := 1) hψ 0) 0).add
          (continuous_d2C (contDiff_d2C (n := 1) hψ 1) 1)
      obtain ⟨Q₂, hQ₂_nn, hQ₂⟩ := exists_bound_liouvillePot2D hc_min hγ₂ hbnd₂ hsupp₂
      have hint_u1 :
          Integrable (fun z => u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) (μD L) := by
        have htest : IsTest L ψC := ⟨hψC, hψCc, hψCs, by
          have heq : Δ ψC = fun z => (Δ ψ z : ℂ) := funext hΔψ
          rw [heq]; exact Complex.continuous_ofReal.comp hΔψ_c⟩
        obtain ⟨Cψ, hCψ⟩ := htest.exists_bound
        obtain ⟨CΔ, hCΔ⟩ := htest.exists_bound_laplacian
        exact integrable_mul_of_bound hu₁.1
          ((htest.continuous_laplacian.add
            ((Complex.continuous_ofReal.comp (continuous_liouvillePot2D hc_min hγ₁ hbnd₁)).mul
              hψC.continuous)).aestronglyMeasurable)
          (C := CΔ + Q₁ * Cψ) fun z => (norm_add_le _ _).trans
            (add_le_add (hCΔ z) (by
              rw [norm_mul, liouvillePot2DC, Complex.norm_real, Real.norm_eq_abs]
              exact mul_le_mul (hQ₁ z) (hCψ z) (norm_nonneg _) hQ₁_nn))
      have hint_v :
          Integrable (fun z => v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z)) (μD L) := by
        have htest : IsTest L ψC := ⟨hψC, hψCc, hψCs, by
          have heq : Δ ψC = fun z => (Δ ψ z : ℂ) := funext hΔψ
          rw [heq]; exact Complex.continuous_ofReal.comp hΔψ_c⟩
        obtain ⟨Cψ, hCψ⟩ := htest.exists_bound
        obtain ⟨CΔ, hCΔ⟩ := htest.exists_bound_laplacian
        exact integrable_mul_of_bound hv_memLp
          ((htest.continuous_laplacian.add
            ((Complex.continuous_ofReal.comp (continuous_liouvillePot2D hc_min hγ₂ hbnd₂)).mul
              hψC.continuous)).aestronglyMeasurable)
          (C := CΔ + Q₂ * Cψ) fun z => (norm_add_le _ _).trans
            (add_le_add (hCΔ z) (by
              rw [norm_mul, liouvillePot2DC, Complex.norm_real, Real.norm_eq_abs]
              exact mul_le_mul (hQ₂ z) (hCψ z) (norm_nonneg _) hQ₂_nn))
      have hsub_D : ∫ z, v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z) ∂μD L =
          ∫ z, (v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z) -
                u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) ∂μD L := by
        rw [integral_sub hint_v hint_u1, hu₁.2 ψC hψC hψCc hψCs, sub_zero]
      rw [hsub_D]
      have hout : ∀ z ∉ box2C L,
          v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z) -
            u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z) = 0 := fun z hz => by
        have hq1 : liouvillePot2D γ₁ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
          hz (openBox2C_subset_box2C L (tsupport_liouvillePot2D_subset hc_min hγ₁ hbnd₁ hsupp₁ h))
        have hq2 : liouvillePot2D γ₂ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
          hz (openBox2C_subset_box2C L (tsupport_liouvillePot2D_subset hc_min hγ₂ hbnd₂ hsupp₂ h))
        simp [v, hz, liouvillePot2DC, hq1, hq2]
      have hrestrict : ∫ z in disc L,
            (v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z) -
              u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) =
          ∫ z in box2C L,
            (v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z) -
              u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) := by
        rw [setIntegral_eq_integral_of_forall_compl_eq_zero (fun z hz =>
              hout z fun hb => hz (box2C_subset_disc hL hb)),
            setIntegral_eq_integral_of_forall_compl_eq_zero hout]
      change ∫ z in disc L, _ = 0
      rw [hrestrict]
      have hae_box : (fun z => v z * (Δ ψC z + liouvillePot2DC γ₂ z * ψC z) -
            u₁ z * (Δ ψC z + liouvillePot2DC γ₁ z * ψC z)) =ᵐ[μBox2 L]
          fun z =>
            (((V_re.1 z 0 * (Δ ψ z + liouvillePot2D γ₂ z * ψ z) -
               U_re.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z)) : ℝ) : ℂ) +
            Complex.I *
            (((V_im.1 z 0 * (Δ ψ z + liouvillePot2D γ₂ z * ψ z) -
               U_im.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z)) : ℝ) : ℂ) := by
        filter_upwards [ae_restrict_mem (measurableSet_box2C L), hae_re, hae_im]
          with z hz hre him
        have hu1_eq : u₁ z = (U_re.1 z 0 : ℂ) + Complex.I * (U_im.1 z 0 : ℂ) := by
          rw [hre, him]; apply Complex.ext <;> simp
        simp only [v, hz, ↓reduceIte, hΔψ z, liouvillePot2DC, ψC]
        rw [hu1_eq]; push_cast; ring
      rw [integral_congr_ae hae_box]
      have hi_comp : ∀ (V U : H1Box2 L),
          Integrable (fun z =>
            V.1 z 0 * (Δ ψ z + liouvillePot2D γ₂ z * ψ z) -
            U.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z)) (μBox2 L) := fun V U => by
        have h1 :
            Integrable (fun z => V.1 z 0 * (Δ ψ z + liouvillePot2D γ₂ z * ψ z)) (μBox2 L) := by
          refine ((Lp.memLp (h1CoordLp2 L 0 V.1)).integrable_mul
            (memLp_two_μBox2_of_continuous L
              (hΔψ_c.add ((continuous_liouvillePot2D hc_min hγ₂ hbnd₂).mul
                hψ.continuous)))).congr ?_
          filter_upwards [h1CoordLp2_coeFn L 0 V.1] with z hz
          dsimp only [Pi.mul_apply, Pi.add_apply]; rw [hz]
        have h2 :
            Integrable (fun z => U.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z)) (μBox2 L) := by
          refine ((Lp.memLp (h1CoordLp2 L 0 U.1)).integrable_mul
            (memLp_two_μBox2_of_continuous L
              (hΔψ_c.add ((continuous_liouvillePot2D hc_min hγ₁ hbnd₁).mul
                hψ.continuous)))).congr ?_
          filter_upwards [h1CoordLp2_coeFn L 0 U.1] with z hz
          dsimp only [Pi.mul_apply, Pi.add_apply]; rw [hz]
        exact h1.sub h2
      have hi1C : Integrable (fun z =>
          (((V_re.1 z 0 * (Δ ψ z + liouvillePot2D γ₂ z * ψ z) -
             U_re.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z)) : ℝ) : ℂ)) (μBox2 L) :=
        Complex.ofRealCLM.integrable_comp (hi_comp V_re U_re)
      have hi2C : Integrable (fun z => Complex.I *
          (((V_im.1 z 0 * (Δ ψ z + liouvillePot2D γ₂ z * ψ z) -
             U_im.1 z 0 * (Δ ψ z + liouvillePot2D γ₁ z * ψ z)) : ℝ) : ℂ)) (μBox2 L) :=
        (Complex.ofRealCLM.integrable_comp (hi_comp V_im U_im)).const_mul Complex.I
      rw [integral_add hi1C hi2C, integral_const_mul, integral_complex_ofReal,
        integral_complex_ofReal, hV_re ψ hψ, hV_im ψ hψ]
      simp
    -- Combine real and imaginary parts of complex test function φ
    let φ_re : ℂ → ℝ := fun z => (φ z).re
    let φ_im : ℂ → ℝ := fun z => (φ z).im
    have hφ_re : ContDiff ℝ 2 φ_re := Complex.reCLM.contDiff.comp hφ
    have hφ_im : ContDiff ℝ 2 φ_im := Complex.imCLM.contDiff.comp hφ
    have hφ_rec : HasCompactSupport φ_re := hφc.comp_left Complex.zero_re
    have hφ_imc : HasCompactSupport φ_im := hφc.comp_left Complex.zero_im
    have hφ_res : tsupport φ_re ⊆ disc L := (tsupport_comp_subset Complex.zero_re φ).trans hφs
    have hφ_ims : tsupport φ_im ⊆ disc L := (tsupport_comp_subset Complex.zero_im φ).trans hφs
    have h1 := hreal_test φ_re hφ_re hφ_rec hφ_res
    have h2 := hreal_test φ_im hφ_im hφ_imc hφ_ims
    have hΔφ : ∀ z, Δ φ z =
        Δ (fun w => (φ_re w : ℂ)) z + Complex.I * Δ (fun w => (φ_im w : ℂ)) z := fun z => by
      have hre : Δ (fun w => (φ_re w : ℂ)) z = ((Δ φ z).re : ℂ) := by
        have hc1 : (fun w => (φ_re w : ℂ)) = (Complex.ofRealCLM.comp Complex.reCLM) ∘ φ := rfl
        rw [hc1, hφ.contDiffAt.laplacian_CLM_comp_left]; rfl
      have him : Δ (fun w => (φ_im w : ℂ)) z = ((Δ φ z).im : ℂ) := by
        have hc2 : (fun w => (φ_im w : ℂ)) = (Complex.ofRealCLM.comp Complex.imCLM) ∘ φ := rfl
        rw [hc2, hφ.contDiffAt.laplacian_CLM_comp_left]; rfl
      rw [hre, him]; apply Complex.ext <;> simp
    obtain ⟨Q₂, hQ₂_nn, hQ₂⟩ := exists_bound_liouvillePot2D hc_min hγ₂ hbnd₂ hsupp₂
    have hi_part : ∀ (ψ : ℂ → ℝ) (hψ : ContDiff ℝ 2 ψ),
        HasCompactSupport ψ → tsupport ψ ⊆ disc L →
        Integrable (fun z => v z * (Δ (fun w => (ψ w : ℂ)) z + liouvillePot2DC γ₂ z * (ψ z : ℂ)))
          (μD L) := fun ψ hψ hψc hψs => by
      have hΔψ_c : Continuous (Δ ψ) := by
        have heq : Δ ψ = fun z => d2C 0 (d2C 0 ψ) z + d2C 1 (d2C 1 ψ) z :=
          funext (laplacian_real_eq_sum_d2C hψ)
        rw [heq]
        exact (continuous_d2C (contDiff_d2C (n := 1) hψ 0) 0).add
          (continuous_d2C (contDiff_d2C (n := 1) hψ 1) 1)
      have hΔψC : ∀ z, Δ (fun w => (ψ w : ℂ)) z = (Δ ψ z : ℂ) := fun z => by
        have hc : (fun w => (ψ w : ℂ)) = Complex.ofRealCLM ∘ ψ := rfl
        rw [hc, hψ.contDiffAt.laplacian_CLM_comp_left]; rfl
      have htest : IsTest L (fun w => (ψ w : ℂ)) :=
        ⟨Complex.ofRealCLM.contDiff.comp hψ, hψc.comp_left Complex.ofReal_zero,
          (tsupport_comp_subset Complex.ofReal_zero ψ).trans hψs, by
            have heq : Δ (fun w => (ψ w : ℂ)) = fun z => (Δ ψ z : ℂ) := funext hΔψC
            rw [heq]; exact Complex.continuous_ofReal.comp hΔψ_c⟩
      obtain ⟨Cψ, hCψ⟩ := htest.exists_bound
      obtain ⟨CΔ, hCΔ⟩ := htest.exists_bound_laplacian
      exact integrable_mul_of_bound hv_memLp
        ((htest.continuous_laplacian.add
          ((Complex.continuous_ofReal.comp (continuous_liouvillePot2D hc_min hγ₂ hbnd₂)).mul
            htest.contDiff.continuous)).aestronglyMeasurable)
        (C := CΔ + Q₂ * Cψ) fun z => (norm_add_le _ _).trans
          (add_le_add (hCΔ z) (by
            rw [norm_mul, liouvillePot2DC, Complex.norm_real, Real.norm_eq_abs]
            exact mul_le_mul (hQ₂ z) (hCψ z) (norm_nonneg _) hQ₂_nn))
    have hsplit : ∫ z, v z * (Δ φ z + liouvillePot2DC γ₂ z * φ z) ∂μD L =
        (∫ z, v z * (Δ (fun w => (φ_re w : ℂ)) z + liouvillePot2DC γ₂ z * (φ_re z : ℂ)) ∂μD L) +
        Complex.I *
        (∫ z, v z * (Δ (fun w => (φ_im w : ℂ)) z + liouvillePot2DC γ₂ z * (φ_im z : ℂ)) ∂μD L) := by
      rw [← integral_const_mul, ← integral_add (hi_part φ_re hφ_re hφ_rec hφ_res)
        ((hi_part φ_im hφ_im hφ_imc hφ_ims).const_mul Complex.I)]
      refine integral_congr_ae (Eventually.of_forall fun z => ?_)
      have hφz : φ z = (φ_re z : ℂ) + Complex.I * (φ_im z : ℂ) := by
        apply Complex.ext <;> simp [φ_re, φ_im]
      dsimp only; rw [hΔφ z, hφz]; ring
    rw [hsplit, h1, h2]; simp
  refine ⟨v, hv_weak, closedBox2C L, isCompact_closedBox2C L, closedBox2C_subset_disc hL,
    Eventually.of_forall fun z hz => ?_⟩
  have hnb : z ∉ box2C L := fun h => hz (box2C_subset_closedBox2C L h)
  simp [v, hnb]

end LiouvilleGluing2D

/-! ## Section 4: End-to-End 2D Calderón Uniqueness, Non-Constant Witness & Capstone -/

section EndToEnd2DCalderon

/-- **2D Liouville Conductivity Uniqueness (`q₁ = q₂ → γ₁ = γ₂`):**
if two positive `C²` conductivities `γ₁, γ₂` equal `1` outside `openBox2C L` and have the same
Liouville potential `liouvillePot2D γ₁ = liouvillePot2D γ₂`, then `γ₁ = γ₂`. -/
theorem liouville_2d_uniqueness {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hq : liouvillePot2D γ₁ = liouvillePot2D γ₂) : γ₁ = γ₂ := by
  let s₁ : ℂ → ℝ := fun z => Real.sqrt (γ₁ z)
  let s₂ : ℂ → ℝ := fun z => Real.sqrt (γ₂ z)
  have hs₁ := contDiff_sqrt_cond hc_min hγ₁ hbnd₁
  have hs₂ := contDiff_sqrt_cond hc_min hγ₂ hbnd₂
  have hs₂_inv := contDiff_inv_sqrt_cond hc_min hγ₂ hbnd₂
  have hs₁_pos : ∀ z, 0 < s₁ z := fun z => Real.sqrt_pos.mpr (lt_of_lt_of_le hc_min (hbnd₁ z).1)
  have hs₂_pos : ∀ z, 0 < s₂ z := fun z => Real.sqrt_pos.mpr (lt_of_lt_of_le hc_min (hbnd₂ z).1)
  let r : ℂ → ℝ := fun z => s₁ z * (s₂ z)⁻¹ - 1
  have hr : ContDiff ℝ 2 r := (hs₁.mul hs₂_inv).sub contDiff_const
  have hr1 : ContDiff ℝ 1 r := hr.of_le (by norm_num)
  have hr_tsupp : tsupport r ⊆ openBox2C L := by
    have heq : r = fun z => ((s₁ z - 1) - (s₂ z - 1)) * (s₂ z)⁻¹ := funext fun z => by
      dsimp only [r]; field_simp [(hs₂_pos z).ne']; ring
    rw [heq]
    exact (tsupport_mul_subset_left (f := fun z => (s₁ z - 1) - (s₂ z - 1))
      (g := fun z => (s₂ z)⁻¹)).trans
      ((tsupport_sub (f := fun z => s₁ z - 1) (g := fun z => s₂ z - 1)).trans
        (Set.union_subset (tsupport_sqrt_sub_one_subset hsupp₁)
          (tsupport_sqrt_sub_one_subset hsupp₂)))
  have hr_cs : HasCompactSupport r :=
    HasCompactSupport.intro (isCompact_closedBox2C L) fun z hz =>
      image_eq_zero_of_notMem_tsupport (f := r) fun h =>
        hz (box2C_subset_closedBox2C L (openBox2C_subset_box2C L (hr_tsupp h)))
  -- Key identity: γ₂ * ∂_j r = s₂ * ∂_j s₁ - s₁ * ∂_j s₂
  have hflux : ∀ j : Fin 2, ∀ z : ℂ,
      γ₂ z * d2C j r z = s₂ z * d2C j s₁ z - s₁ z * d2C j s₂ z := by
    intro j z
    have hmul : (fun w => s₂ w * (r w + 1)) = s₁ := funext fun w => by
      dsimp only [r]; field_simp [(hs₂_pos w).ne']; ring
    have hd : d2C j (fun w => s₂ w * (r w + 1)) z = d2C j s₁ z := by rw [hmul]
    rw [d2C_mul (hs₂.differentiable (by norm_num) z)
      ((hr1.add contDiff_const).differentiable one_ne_zero z) j] at hd
    have hdr : d2C j (fun w => r w + 1) z = d2C j r z := by unfold d2C; rw [fderiv_add_const]
    rw [hdr] at hd
    have hr1z : r z + 1 = s₁ z * (s₂ z)⁻¹ := by dsimp only [r]; ring
    have hsq : s₂ z * s₂ z = γ₂ z := Real.mul_self_sqrt (lt_of_lt_of_le hc_min (hbnd₂ z).1).le
    have hinv : s₂ z * (s₂ z)⁻¹ = 1 := mul_inv_cancel₀ (hs₂_pos z).ne'
    rw [hr1z] at hd
    have hmul2 : s₂ z * (s₂ z * d2C j r z + d2C j s₂ z * (s₁ z * (s₂ z)⁻¹)) =
        s₂ z * d2C j s₁ z := congrArg (s₂ z * ·) hd
    have hexp : s₂ z * (s₂ z * d2C j r z + d2C j s₂ z * (s₁ z * (s₂ z)⁻¹)) =
        (s₂ z * s₂ z) * d2C j r z + d2C j s₂ z * s₁ z * (s₂ z * (s₂ z)⁻¹) := by ring
    rw [hexp, hsq, hinv, mul_one] at hmul2
    linarith
  -- Divergence identity: ∂₀(γ₂ ∂₀ r) + ∂₁(γ₂ ∂₁ r) = s₂ Δ s₁ - s₁ Δ s₂ = 0
  have hdiv : ∀ z : ℂ,
      d2C 0 (fun w => γ₂ w * d2C 0 r w) z + d2C 1 (fun w => γ₂ w * d2C 1 r w) z = 0 := by
    intro z
    have hd_j : ∀ j : Fin 2, d2C j (fun w => γ₂ w * d2C j r w) z =
        s₂ z * d2C j (d2C j s₁) z - s₁ z * d2C j (d2C j s₂) z := fun j => by
      have heq : (fun w => γ₂ w * d2C j r w) =
          fun w => s₂ w * d2C j s₁ w - s₁ w * d2C j s₂ w := funext (hflux j)
      rw [heq, d2C_sub
        (((hs₂.of_le (by norm_num)).mul (contDiff_d2C (n := 1) hs₁ j)).differentiable one_ne_zero z)
        (((hs₁.of_le (by norm_num)).mul (contDiff_d2C (n := 1) hs₂ j)).differentiable one_ne_zero z)
        j,
        d2C_mul (hs₂.differentiable (by norm_num) z)
          ((contDiff_d2C (n := 1) hs₁ j).differentiable one_ne_zero z) j,
        d2C_mul (hs₁.differentiable (by norm_num) z)
          ((contDiff_d2C (n := 1) hs₂ j).differentiable one_ne_zero z) j]
      ring
    rw [hd_j 0, hd_j 1]
    have hq_z := congrFun hq z
    dsimp only [liouvillePot2D] at hq_z
    rw [laplacian_real_eq_sum_d2C hs₁ z, laplacian_real_eq_sum_d2C hs₂ z] at hq_z
    change -(d2C 0 (d2C 0 s₁) z + d2C 1 (d2C 1 s₁) z) / s₁ z =
      -(d2C 0 (d2C 0 s₂) z + d2C 1 (d2C 1 s₂) z) / s₂ z at hq_z
    field_simp [(hs₁_pos z).ne', (hs₂_pos z).ne'] at hq_z
    linarith
  -- IBP on ℂ: ∫ γ₂ ((∂₀ r)² + (∂₁ r)²) = 0
  have hibp : ∀ j : Fin 2,
      ∫ z, γ₂ z * d2C j r z ^ 2 = -∫ z, r z * d2C j (fun w => γ₂ w * d2C j r w) z := fun j => by
    have hgj : ContDiff ℝ 1 (fun w => γ₂ w * d2C j r w) :=
      (hγ₂.of_le (by norm_num)).mul (contDiff_d2C (n := 1) hr j)
    have hsupp_dr : HasCompactSupport (d2C j r) :=
      hr_cs.mono' ((subset_tsupport _).trans (tsupport_d2C_subset r j))
    have h1i : Integrable (fun z => fderiv ℝ r z (dir2C j) * (γ₂ z * d2C j r z)) volume :=
      ((continuous_d2C hr1 j).mul hgj.continuous).integrable_of_hasCompactSupport
        hsupp_dr.mul_right
    have h2i : Integrable (fun z => r z * fderiv ℝ (fun w => γ₂ w * d2C j r w) z (dir2C j))
        volume :=
      (hr1.continuous.mul (continuous_d2C hgj j)).integrable_of_hasCompactSupport hr_cs.mul_right
    have h3i : Integrable (fun z => r z * (γ₂ z * d2C j r z)) volume :=
      (hr1.continuous.mul hgj.continuous).integrable_of_hasCompactSupport hr_cs.mul_right
    have h := integral_mul_fderiv_eq_neg_fderiv_mul_of_integrable (μ := volume)
      (f := r) (g := fun w => γ₂ w * d2C j r w) (v := dir2C j) h1i h2i h3i
      (fun z _ => hr1.differentiable one_ne_zero z) (fun z _ => hgj.differentiable one_ne_zero z)
    have h' : ∫ z, r z * d2C j (fun w => γ₂ w * d2C j r w) z =
        -∫ z, fderiv ℝ r z (dir2C j) * (γ₂ z * d2C j r z) := h
    have hlhs : ∫ z, γ₂ z * d2C j r z ^ 2 =
        ∫ z, fderiv ℝ r z (dir2C j) * (γ₂ z * d2C j r z) :=
      integral_congr_ae (Eventually.of_forall fun z => by dsimp only [d2C]; ring)
    rw [hlhs]; linarith
  have hE0 : ∫ z, γ₂ z * (d2C 0 r z ^ 2 + d2C 1 r z ^ 2) = 0 := by
    have hsupp_d0 : HasCompactSupport (fun z => d2C 0 r z ^ 2) :=
      (hr_cs.mono' ((subset_tsupport _).trans (tsupport_d2C_subset r 0))).comp_left
        (g := fun x : ℝ => x ^ 2) (by simp)
    have hsupp_d1 : HasCompactSupport (fun z => d2C 1 r z ^ 2) :=
      (hr_cs.mono' ((subset_tsupport _).trans (tsupport_d2C_subset r 1))).comp_left
        (g := fun x : ℝ => x ^ 2) (by simp)
    have hi0 : Integrable (fun z => γ₂ z * d2C 0 r z ^ 2) volume :=
      (hγ₂.continuous.mul ((continuous_d2C hr1 0).pow 2)).integrable_of_hasCompactSupport
        hsupp_d0.mul_left
    have hi1 : Integrable (fun z => γ₂ z * d2C 1 r z ^ 2) volume :=
      (hγ₂.continuous.mul ((continuous_d2C hr1 1).pow 2)).integrable_of_hasCompactSupport
        hsupp_d1.mul_left
    have hgj0 : ContDiff ℝ 1 (fun w => γ₂ w * d2C 0 r w) :=
      (hγ₂.of_le (by norm_num)).mul (contDiff_d2C (n := 1) hr 0)
    have hgj1 : ContDiff ℝ 1 (fun w => γ₂ w * d2C 1 r w) :=
      (hγ₂.of_le (by norm_num)).mul (contDiff_d2C (n := 1) hr 1)
    have hi20 : Integrable (fun z => r z * d2C 0 (fun w => γ₂ w * d2C 0 r w) z) volume :=
      (hr1.continuous.mul (continuous_d2C hgj0 0)).integrable_of_hasCompactSupport hr_cs.mul_right
    have hi21 : Integrable (fun z => r z * d2C 1 (fun w => γ₂ w * d2C 1 r w) z) volume :=
      (hr1.continuous.mul (continuous_d2C hgj1 1)).integrable_of_hasCompactSupport hr_cs.mul_right
    have hsum_e : ∫ z, γ₂ z * (d2C 0 r z ^ 2 + d2C 1 r z ^ 2) =
        (∫ z, γ₂ z * d2C 0 r z ^ 2) + ∫ z, γ₂ z * d2C 1 r z ^ 2 := by
      rw [← integral_add hi0 hi1]
      exact integral_congr_ae (Eventually.of_forall fun z => by ring)
    rw [hsum_e, hibp 0, hibp 1, ← neg_add, ← integral_add hi20 hi21]
    have hzero : ∫ z, (r z * d2C 0 (fun w => γ₂ w * d2C 0 r w) z +
        r z * d2C 1 (fun w => γ₂ w * d2C 1 r w) z) = 0 := by
      refine integral_eq_zero_of_ae (Eventually.of_forall fun z => ?_)
      have := hdiv z
      calc r z * d2C 0 (fun w => γ₂ w * d2C 0 r w) z +
            r z * d2C 1 (fun w => γ₂ w * d2C 1 r w) z
          = r z * (d2C 0 (fun w => γ₂ w * d2C 0 r w) z +
              d2C 1 (fun w => γ₂ w * d2C 1 r w) z) := by ring
        _ = 0 := by rw [this, mul_zero]
    rw [hzero, neg_zero]
  -- Nonnegative continuous integrand with zero integral vanishes identically
  have hgrad0 : ∀ z : ℂ, d2C 0 r z = 0 ∧ d2C 1 r z = 0 := by
    have hcont : Continuous (fun z : ℂ => γ₂ z * (d2C 0 r z ^ 2 + d2C 1 r z ^ 2)) :=
      hγ₂.continuous.mul (((continuous_d2C hr1 0).pow 2).add ((continuous_d2C hr1 1).pow 2))
    have hsupp_e : HasCompactSupport (fun z : ℂ => γ₂ z * (d2C 0 r z ^ 2 + d2C 1 r z ^ 2)) :=
      (((hr_cs.mono' ((subset_tsupport _).trans (tsupport_d2C_subset r 0))).comp_left
          (g := fun x : ℝ => x ^ 2) (by simp)).add
        ((hr_cs.mono' ((subset_tsupport _).trans (tsupport_d2C_subset r 1))).comp_left
          (g := fun x : ℝ => x ^ 2) (by simp))).mul_left
    have hzero_all := (integral_eq_zero_iff_of_nonneg (fun z =>
      mul_nonneg (hc_min.le.trans (hbnd₂ z).1) (by positivity))
      (hcont.integrable_of_hasCompactSupport hsupp_e)).mp hE0
    have hpt0 : ∀ z, γ₂ z * (d2C 0 r z ^ 2 + d2C 1 r z ^ 2) = 0 := fun z =>
      congrFun ((hcont.ae_eq_iff_eq volume continuous_const).mp hzero_all) z
    intro z
    have hz := hpt0 z
    have hpos : 0 < γ₂ z := lt_of_lt_of_le hc_min (hbnd₂ z).1
    have hsum0 : d2C 0 r z ^ 2 + d2C 1 r z ^ 2 = 0 :=
      (mul_eq_zero.mp hz).resolve_left hpos.ne'
    exact ⟨sq_eq_zero_iff.mp (by nlinarith [sq_nonneg (d2C 0 r z), sq_nonneg (d2C 1 r z)]),
           sq_eq_zero_iff.mp (by nlinarith [sq_nonneg (d2C 0 r z), sq_nonneg (d2C 1 r z)])⟩
  have hfderiv0 : ∀ z : ℂ, fderiv ℝ r z = 0 := fun z => by
    ext v
    have hv : v = v.re • (1 : ℂ) + v.im • Complex.I := by apply Complex.ext <;> simp
    rw [hv, map_add, map_smul, map_smul]
    have h0 : fderiv ℝ r z 1 = 0 := (hgrad0 z).1
    have h1 : fderiv ℝ r z Complex.I = 0 := (hgrad0 z).2
    simp [h0, h1]
  have hr_const : ∀ z : ℂ, r z = r (L : ℂ) := fun z =>
    is_const_of_fderiv_eq_zero (hr1.differentiable one_ne_zero) hfderiv0 z (L : ℂ)
  have hrL : r (L : ℂ) = 0 := image_eq_zero_of_notMem_tsupport (f := r) fun h => by
    have hmem := hr_tsupp h
    have hre : (L : ℂ).re < L / 2 := hmem.2.1
    simp only [Complex.ofReal_re] at hre
    linarith
  funext z
  have hrz : r z = 0 := (hr_const z).trans hrL
  have hs_eq : s₁ z = s₂ z := by
    dsimp only [r] at hrz
    have h1 : s₁ z * (s₂ z)⁻¹ = 1 := sub_eq_zero.mp hrz
    calc s₁ z = s₁ z * (s₂ z)⁻¹ * s₂ z := by field_simp [(hs₂_pos z).ne']
      _ = s₂ z := by rw [h1, one_mul]
  calc γ₁ z = s₁ z ^ 2 := (Real.sq_sqrt (lt_of_lt_of_le hc_min (hbnd₁ z).1).le).symm
    _ = s₂ z ^ 2 := by rw [hs_eq]
    _ = γ₂ z := Real.sq_sqrt (lt_of_lt_of_le hc_min (hbnd₂ z).1).le

/-- **END-TO-END 2D CALDERÓN UNIQUENESS DIRECTLY FROM WEAK `H¹(box2C L)` DtN DATA (AH59):**
for any positive `C²` conductivities `γ₁, γ₂ : ℂ → ℝ` with `c_min ≤ γ_k ≤ C_max` and
`tsupport (γ_k - 1) ⊆ openBox2C L`, equality of their non-vacuous weak `H¹(box2C L)` conormal
Dirichlet-to-Neumann maps on `C²` boundary traces (`HasEqualWeakH1DtN2D`) forces `γ₁ = γ₂` —
with ZERO `ExteriorDataSubset` hypothesis, ZERO `C²` Dirichlet solver hypothesis, and ZERO assumed
`H¹` regularity on Bukhgeim's `L²` weak solutions! -/
theorem calderon_2d_end_to_end_dtn_H1 {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
    (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max)
    (hsupp₁ : tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L)
    (hsupp₂ : tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L)
    (hdtn : HasEqualWeakH1DtN2D hL hc_min hγ₁.continuous hγ₂.continuous hbnd₁ hbnd₂) :
    γ₁ = γ₂ := by
  have hdata := hasEqualWeakH1DtN2D_implies_exteriorDataSubset hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂
    hsupp₁ hsupp₂ hdtn
  obtain ⟨Q₁, hQ₁_nn, hQ₁⟩ := exists_bound_liouvillePot2D hc_min hγ₁ hbnd₁ hsupp₁
  obtain ⟨Q₂, hQ₂_nn, hQ₂⟩ := exists_bound_liouvillePot2D hc_min hγ₂ hbnd₂ hsupp₂
  let Q : ℝ≥0 := ⟨max Q₁ Q₂, le_trans hQ₁_nn (le_max_left _ _)⟩
  have hq₁_bd : ∀ z, ‖liouvillePot2DC γ₁ z‖ ≤ Q := fun z => by
    rw [liouvillePot2DC, Complex.norm_real, Real.norm_eq_abs]
    exact (hQ₁ z).trans (le_max_left _ _)
  have hq₂_bd : ∀ z, ‖liouvillePot2DC γ₂ z‖ ≤ Q := fun z => by
    rw [liouvillePot2DC, Complex.norm_real, Real.norm_eq_abs]
    exact (hQ₂ z).trans (le_max_right _ _)
  have hq₁_c : Continuous (liouvillePot2DC γ₁) :=
    Complex.continuous_ofReal.comp (continuous_liouvillePot2D hc_min hγ₁ hbnd₁)
  have hq₂_c : Continuous (liouvillePot2DC γ₂) :=
    Complex.continuous_ofReal.comp (continuous_liouvillePot2D hc_min hγ₂ hbnd₂)
  have hoff : ∀ z ∉ disc L, liouvillePot2DC γ₁ z = liouvillePot2DC γ₂ z := fun z hz => by
    have h1 : liouvillePot2D γ₁ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
      hz (box2C_subset_disc hL (openBox2C_subset_box2C L
        (tsupport_liouvillePot2D_subset hc_min hγ₁ hbnd₁ hsupp₁ h)))
    have h2 : liouvillePot2D γ₂ z = 0 := image_eq_zero_of_notMem_tsupport fun h =>
      hz (box2C_subset_disc hL (openBox2C_subset_box2C L
        (tsupport_liouvillePot2D_subset hc_min hγ₂ hbnd₂ hsupp₂ h)))
    simp [liouvillePot2DC, h1, h2]
  have hae := ae_eq_of_exteriorDataSubset_of_bounded hL hq₁_c.measurable hq₂_c.measurable
    hq₁_bd hq₂_bd hoff hdata
  have hqC_eq : liouvillePot2DC γ₁ = liouvillePot2DC γ₂ :=
    (hq₁_c.ae_eq_iff_eq volume hq₂_c).mp hae
  have hq_eq : liouvillePot2D γ₁ = liouvillePot2D γ₂ := funext fun z =>
    Complex.ofReal_injective (congrFun hqC_eq z)
  exact liouville_2d_uniqueness hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂ hsupp₁ hsupp₂ hq_eq

/-- Explicit non-constant 2D bump conductivity on `box2C 1`. -/
noncomputable def witnessCond2D : ℂ → ℝ :=
  let η : ContDiffBump (0 : ℂ) := ⟨1 / 8, 1 / 4, by norm_num, by norm_num⟩
  fun z => 1 + (1 / 2 : ℝ) * η z

/-- **Non-Vacuous 2D Witness Theorem:**
`witnessCond2D` is a non-constant `C²` conductivity on `box2C 1` with `1 ≤ γ ≤ 3/2`,
`tsupport (γ - 1) ⊆ openBox2C 1`, self-consistent weak `H¹` DtN data, and a unique weak `H¹`
Dirichlet solution for the non-`C²`-solvable corner trace `cornerSqTrace2D 1`. -/
theorem calderon_2d_nonvacuous_witness :
    ∃ (γ : ℂ → ℝ) (hγ : ContDiff ℝ 2 γ)
      (hbnd : ∀ z, (1 : ℝ) ≤ γ z ∧ γ z ≤ 3 / 2),
      tsupport (fun z => γ z - 1) ⊆ openBox2C 1 ∧
      γ 0 ≠ γ (1 / 2 : ℂ) ∧
      HasEqualWeakH1DtN2D zero_lt_one zero_lt_one hγ.continuous hγ.continuous hbnd hbnd ∧
      ∃! u : H1Box2 1,
        u - embH1Box2 1 zero_lt_one (cornerSqTrace2D 1)
            ((contDiff_cornerSqTrace2D 1).of_le (by norm_num)) ∈ H10Box2 1 zero_lt_one ∧
        ∀ e ∈ H10Box2 1 zero_lt_one, h1IsoBilin2 1 γ u e = 0 := by
  let η : ContDiffBump (0 : ℂ) := ⟨1 / 8, 1 / 4, by norm_num, by norm_num⟩
  let γ : ℂ → ℝ := fun z => 1 + (1 / 2 : ℝ) * η z
  have hγ : ContDiff ℝ 2 γ := contDiff_const.add (contDiff_const.mul (η.contDiff (n := 2)))
  have hbnd : ∀ z, (1 : ℝ) ≤ γ z ∧ γ z ≤ 3 / 2 := fun z => by
    dsimp only [γ]
    have h0 := η.nonneg' z
    have h1 := η.le_one (x := z)
    constructor <;> linarith
  have hsupp : tsupport (fun z => γ z - 1) ⊆ openBox2C 1 := by
    have heq : (fun z => γ z - 1) = fun z => (1 / 2 : ℝ) * η z := funext fun z => by
      dsimp only [γ]; ring
    rw [heq]
    refine (tsupport_mul_subset_right (f := fun _ => (1 / 2 : ℝ)) (g := η)).trans ?_
    rw [η.tsupport_eq]
    intro z hz
    rw [Metric.mem_closedBall, dist_zero_right] at hz
    have hre : |z.re| ≤ 1 / 4 := (Complex.abs_re_le_norm z).trans hz
    have him : |z.im| ≤ 1 / 4 := (Complex.abs_im_le_norm z).trans hz
    have hr := abs_le.mp hre
    have hi := abs_le.mp him
    exact ⟨by linarith, by linarith, by linarith, by linarith⟩
  have hne : γ 0 ≠ γ (1 / 2 : ℂ) := by
    have h0 : η 0 = 1 := η.one_of_mem_closedBall (Metric.mem_closedBall_self (by norm_num))
    have h1 : η (1 / 2 : ℂ) = 0 := η.zero_of_le_dist (by
      rw [dist_zero_right, show (1 / 2 : ℂ) = ((1 / 2 : ℝ) : ℂ) by norm_num,
        Complex.norm_real, Real.norm_eq_abs]; norm_num)
    dsimp only [γ]; rw [h0, h1]; norm_num
  exact ⟨γ, hγ, hbnd, hsupp, hne,
    hasEqualWeakH1DtN2D_refl zero_lt_one zero_lt_one hγ.continuous hbnd,
    corner_trace_dirichlet_solvable_2D zero_lt_one zero_lt_one hγ.continuous hbnd⟩

/-- **END-TO-END 2D CALDERÓN UNIQUENESS FROM WEAK `H¹` DtN CAPSTONE (AH59):**
bundles (1) proved Lax–Milgram corner-trace non-vacuity on `H¹(box2C L)`, (2) interior `L² → H¹`
regularity via mollification, Caccioppoli & Banach–Alaoglu, (3) weak `H¹` DtN gluing into
Bukhgeim's `ExteriorDataSubset`, (4) global 2D Calderón uniqueness `γ₁ = γ₂` directly from
`HasEqualWeakH1DtN2D`, and (5) explicit non-constant `C²` witness on `box2C 1`. -/
theorem calderon_2d_end_to_end_dtn_capstone :
    (∀ {L c_min C_max : ℝ} (hL : 0 < L) (_ : 0 < c_min)
      {γ : ℂ → ℝ} (_ : Continuous γ) (_ : ∀ z, c_min ≤ γ z ∧ γ z ≤ C_max),
      ∃! u : H1Box2 L,
        u - embH1Box2 L hL (cornerSqTrace2D L)
            ((contDiff_cornerSqTrace2D L).of_le (by norm_num)) ∈ H10Box2 L hL ∧
        ∀ e ∈ H10Box2 L hL, h1IsoBilin2 L γ u e = 0) ∧
    (∀ {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
      {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
      (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max),
      tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L →
      tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L →
      HasEqualWeakH1DtN2D hL hc_min hγ₁.continuous hγ₂.continuous hbnd₁ hbnd₂ →
      ExteriorDataSubset L (liouvillePot2DC γ₁) (liouvillePot2DC γ₂)) ∧
    (∀ {L c_min C_max : ℝ} (hL : 0 < L) (hc_min : 0 < c_min)
      {γ₁ γ₂ : ℂ → ℝ} (hγ₁ : ContDiff ℝ 2 γ₁) (hγ₂ : ContDiff ℝ 2 γ₂)
      (hbnd₁ : ∀ z, c_min ≤ γ₁ z ∧ γ₁ z ≤ C_max) (hbnd₂ : ∀ z, c_min ≤ γ₂ z ∧ γ₂ z ≤ C_max),
      tsupport (fun z => γ₁ z - 1) ⊆ openBox2C L →
      tsupport (fun z => γ₂ z - 1) ⊆ openBox2C L →
      HasEqualWeakH1DtN2D hL hc_min hγ₁.continuous hγ₂.continuous hbnd₁ hbnd₂ →
      γ₁ = γ₂) ∧
    (∃ (γ : ℂ → ℝ) (hγ : ContDiff ℝ 2 γ)
      (hbnd : ∀ z, (1 : ℝ) ≤ γ z ∧ γ z ≤ 3 / 2),
      tsupport (fun z => γ z - 1) ⊆ openBox2C 1 ∧
      γ 0 ≠ γ (1 / 2 : ℂ) ∧
      HasEqualWeakH1DtN2D zero_lt_one zero_lt_one hγ.continuous hγ.continuous hbnd hbnd ∧
      ∃! u : H1Box2 1,
        u - embH1Box2 1 zero_lt_one (cornerSqTrace2D 1)
            ((contDiff_cornerSqTrace2D 1).of_le (by norm_num)) ∈ H10Box2 1 zero_lt_one ∧
        ∀ e ∈ H10Box2 1 zero_lt_one, h1IsoBilin2 1 γ u e = 0) := by
  refine ⟨?_, ?_, ?_, calderon_2d_nonvacuous_witness⟩
  · intro L c_min C_max hL hc_min γ hγ hbnd
    exact corner_trace_dirichlet_solvable_2D hL hc_min hγ hbnd
  · intro L c_min C_max hL hc_min γ₁ γ₂ hγ₁ hγ₂ hbnd₁ hbnd₂ hs₁ hs₂ hdtn
    exact hasEqualWeakH1DtN2D_implies_exteriorDataSubset hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂
      hs₁ hs₂ hdtn
  · intro L c_min C_max hL hc_min γ₁ γ₂ hγ₁ hγ₂ hbnd₁ hbnd₂ hs₁ hs₂ hdtn
    exact calderon_2d_end_to_end_dtn_H1 hL hc_min hγ₁ hγ₂ hbnd₁ hbnd₂ hs₁ hs₂ hdtn

end EndToEnd2DCalderon

end MathlibExt.Analysis.Scattering.Calderon2DEndToEndDtN
