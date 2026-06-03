# Calibration for unknown real-world DGPs — research notes, 2026-05-29

Notes for the open question articulated this session: **when the true
generative model is unobservable (the deployment setting for pytyche),
how do we know our SBC-trained calibration is correct?**

This doc captures (a) the literature map from a web-search pass, (b)
DEEP-read summaries from per-paper subagents, and (c) a synthesis of
what the literature actually has to say about the unknown-DGP problem.

It is research notes, not a concept doc. When the project commits to a
path the relevant pieces should migrate to `docs/concepts/`.

## The question being researched

The pytyche calibration architecture (R(p) + scale-family inflation,
shipped via `LayeredCalibrationCorrection`) works **within** a DGP family
— SBC sweep on simulated DGPs, isotonic recalibration, deploy. The
empirical pilot validated this within-family at n=250k.

The OPEN question is the **deployment-time transfer problem**: at
deployment we have user data X, we want calibrated BCF posteriors, but
we do NOT have access to the true generative process. So we can't run
SBC on the real DGP. The choices are:

1. Train SBC on a population of plausible DGPs and hope the real DGP
   falls inside that population (or at least near it).
2. Use a distribution-free calibration method that doesn't require
   knowing the DGP (conformal CATE, etc.).
3. Use observable features of the user's data to predict the
   calibration shift (observable-conditioned R(p)).
4. Use a meta-learner / amortized network trained across simulated DGPs
   to map (observables, posterior summary) → calibration adjustment.
5. Use a safety-net layer (conformal back-stop) that activates when an
   in-distribution check fails.

Each has different theoretical guarantees and failure modes. The
literature has more to say than I initially gave it credit for.

## Literature map (from web-search pass 2026-05-29)

### SBC family

- **Talts, Betancourt, Simpson, Vehtari, Gelman (2018)** — "Validating
  Bayesian Inference Algorithms with Simulation-Based Calibration"
  ([arXiv:1804.06788](https://arxiv.org/abs/1804.06788)). The
  foundational SBC paper. Assumes you can sample from the true
  prior+likelihood; checks whether the posterior is calibrated against
  the prior-implied marginal.
- **Modrák, Moon, Kim, Bürkner, Huber, Faulkenberry, Carpenter, Vehtari
  (2025)** — "Simulation-Based Calibration Checking for Bayesian
  Computation: The Choice of Test Quantities Shapes Sensitivity"
  ([Bayesian Analysis advance](https://projecteuclid.org/journals/bayesian-analysis/advance-publication/Simulation-Based-Calibration-Checking-for-Bayesian/10.1214/23-BA1404.full)).
  Extends SBC with the notion that *what you check* matters as much as
  *that you check*; selecting test quantities determines what
  miscalibration you'd catch.
- **Posterior SBC (arxiv 2502.03279, Feb 2025)** — "Simulation-Based
  Calibration Checking Conditional on Data"
  ([arXiv:2502.03279](https://arxiv.org/abs/2502.03279)). Directly
  addresses the conditional-on-data question — what does SBC look like
  when we condition on observed data rather than averaging over the
  prior-predictive? Most directly relevant to our unknown-DGP question.

### Conformal CATE / counterfactuals

- **Lei & Candès (2021)** — "Conformal Inference of Counterfactuals
  and Individual Treatment Effects", JRSS-B 83(5)
  ([arXiv:2006.06138](https://arxiv.org/abs/2006.06138)). Foundational
  conformal-for-CATE work. Two-stage framework for counterfactual
  prediction intervals under covariate shift via weighted conformal.
- **Alaa, Ahmad, van der Schaar (2023)** — "Conformal Meta-Learners
  for Predictive Inference of Individual Treatment Effects", NeurIPS
  ([arXiv:2308.14895](https://arxiv.org/abs/2308.14895)). Conformal
  meta-learner approach using imputed pseudo-outcomes; widely cited
  but flagged as "conservative" (over-covers in practice). The
  back-stop candidate for pytyche.
- **Schweisthal, Hess, Frauen, Feuerriegel (2024)** — "Conformal
  Convolution and Monte Carlo Meta-learners for Predictive Inference
  of Individual Treatment Effects"
  ([arXiv:2402.04906](https://arxiv.org/abs/2402.04906)). Newer
  conformal CATE method; may have tighter intervals than Alaa.
- **Conformal Inference of ITE via Conditional Density Estimates**
  (AAAI 2025) ([arXiv:2501.14933](https://arxiv.org/abs/2501.14933)).
  2025 extension that integrates deep generative models with
  conformal inference for ITE.

### Causal calibration

- **van der Laan, Ulloa-Pérez, Carone, Luedtke (2023)** — "Causal
  Isotonic Calibration for Heterogeneous Treatment Effects", ICML
  ([arXiv:2302.14011](https://arxiv.org/abs/2302.14011),
  [github](https://github.com/Larsvanderlaan/causalCalibration)). The
  paper explicitly flagged in `large-n-calibration-literature-2026-05-26.md`
  as "closest published analogue to SBC+R(p); unexplored in
  pytyche." Cross-fit doubly-robust calibration of CATE
  predictors via isotonic regression on pseudo-outcomes.
- **Orthogonal Causal Calibration (2024)**
  ([arXiv:2406.01933](https://arxiv.org/abs/2406.01933)). 2024
  extension generalizing van der Laan's framework. Worth reading
  alongside the 2023 paper.

### Robust / shift-aware Bayesian causal

- **On Robust Bayesian Causal Inference (Nov 2025)**
  ([arXiv:2511.13895](https://arxiv.org/abs/2511.13895)). Uses a
  proper scoring rule to favor posteriors whose summaries are
  correctly calibrated under the true DGP; adaptively adjusts
  prior/likelihood influence based on misspecification degree.
- **Robust Bayesian Inference of Causal Effects via Randomization
  Distributions (Nov 2025)**
  ([arXiv:2511.00676](https://arxiv.org/abs/2511.00676)).
  Design-based randomization rather than superpopulation Bayes; weaker
  assumptions.
- **Bayesian Doubly Robust Causal Inference via Posterior Coupling
  (June 2025)** ([arXiv:2506.04868](https://arxiv.org/abs/2506.04868)).
  Resolves feedback problem in Bayesian DR via entropic tilting.
- **Gradient Rectification for Robust Calibration under Distribution
  Shift (2025)** ([arXiv:2508.19830](https://arxiv.org/abs/2508.19830)).
  Deep-learning oriented; less directly relevant but addresses
  distribution-shift-aware calibration in general.
- **Generalized Bayes for Causal Inference (March 2026)**
  ([arXiv:2603.03035](https://arxiv.org/abs/2603.03035)). Generalized
  Bayes (posterior is exp(-loss)) for causal effects.

### Amortized / meta-learning

- **Habermann, Bürkner et al. (2024)** — "Amortized Bayesian
  Multilevel Models" ([arXiv:2408.13230](https://arxiv.org/abs/2408.13230)).
  Neural flows for amortized hierarchical Bayes; replicates Stan HMC
  for multilevel models at inference time.
- **Mittal et al. (Feb 2025)** — Transformer-based amortized inference
  generalizing across unseen variable dimensions, OOD tasks,
  misspecified DGPs.
- **Amortized In-Context Bayesian Posterior Estimation (2025)**
  ([arXiv:2502.06601](https://arxiv.org/abs/2502.06601)). Recent
  amortized BNP work.

## Deep reads

### Deep read: causal isotonic calibration (van der Laan 2023)

**Paper:** van der Laan, Ulloa-Pérez, Carone, Luedtke (ICML 2023).
[arXiv:2302.14011](https://arxiv.org/abs/2302.14011) / PMC10416780.
Reference impl: [github.com/Larsvanderlaan/causalCalibration](https://github.com/Larsvanderlaan/causalCalibration).

**Mechanism.** Inputs: a learned CATE predictor τ̂: W→ℝ (model-agnostic), nuisances π̂ (propensity), μ̂ (outcome regression). Pseudo-outcome (Eq. 4): `χ(O) = τ̂(W) + [A − π̂(W)]/[π̂(W)(1−π̂(W))] · [Y − μ̂(A,W)]` (AIPW influence function pointwise). Algorithm 1: PAV isotonic regression of χ(O_i) on τ̂(W_i) on a held-out fold. Cross-calibration via k-fold with pointwise median. Isotonic is used as a tool, not a model assumption — does NOT require monotone calibration function.

**Assumptions (Sec. 4, C4.1–4.5).** Bounded outcome support (**hurdle RPV violates this**); strict positivity ε<π₀<1−ε; sample-splitting independence; bounded variation of the best monotone transform. Doubly-robust rate (Thm 4.6): `CAL(τ̂*) = O_p(ℓ^(−2/3) + ‖(π̂−π₀)(μ̂−μ₀)‖²)`. AIPW product rate — if either nuisance converges fast, the parametric rate ℓ^(−2/3) holds.

**Guarantee.** Calibrates the **point estimate** of CATE — `γ₀(τ̂, w) = E[Y¹−Y⁰ | τ̂(W)=τ̂(w)]` — at the standard isotonic rate ℓ^(−2/3) plus doubly-robust remainder. **Not** a CI-coverage guarantee. Paper explicitly defers interval calibration to future work.

**Failure modes.** Unbounded/heavy-tailed Y (violates C4.1); poor nuisances on both sides (DR remainder dominates); near-violation of overlap (IPW weight in χ explodes — the same failure mode that killed Yiu-style EIF on hurdle RPV); curse of dimensionality on nuisances if smoothness α<d/4. Isotonic is 1-D in τ̂(w) — pools across w with similar score, can't reorder.

**Comparison to SBC + R(p).** **Different objects.** R(p) calibrates posterior credible-interval coverage on simulated DGPs (oracle truth). Causal isotonic calibrates the point estimate on the user's observed (W, A, Y) (no oracle, AIPW as oracle-substitute). R(p) is about uncertainty; causal isotonic is about score-conditional bias. Same problem? No — adjacent. Could in principle compose.

**Deployment relevance.** Runs on real data (no oracle, no simulated DGP) — that's the headline upside. BUT it addresses the *point estimate*, not the posterior or the intervals. Paper itself flags "conformal + causal isotonic for ITE intervals" as future work. Necessary-not-sufficient: a real tool for unknown-DGP regime but patches a different hole than SBC R(p). Hurdle RPV is out of scope (bounded-support violated, IPW noise amplification on zero-inflation).

**Implementation cost.** ~1-2 days raw for a working v0 wrapping sklearn + LightGBM behind a `pytyche.calibrate.causal_isotonic` module. Reference impl exposes `fit_calibrator(predictions, treatment, outcome, mu0, mu1, propensity, method="isotonic", loss="dr")`.

**Verdict.** Adopt as opt-in for point-CATE bias correction on bounded outcomes — not as a replacement for SBC R(p), and not directly for hurdle RPV. Causal isotonic and SBC+R(p) are complements not substitutes. Causal isotonic corrects score-conditional bias on real data; SBC+R(p) corrects interval coverage on simulated DGPs. Pytyche should offer both, clearly delimited, and be explicit that neither alone solves the unknown-DGP uncertainty-calibration problem in full.

### Deep read: Posterior SBC (Säilynoja, Schmitt, Bürkner, Vehtari 2025)

**Paper:** "Posterior SBC: Simulation-Based Calibration Checking Conditional on Data,"
[arXiv:2502.03279](https://arxiv.org/abs/2502.03279) v2 (10 Mar 2025).
Reference impl: [github.com/TeemuSailynoja/posterior-sbc](https://github.com/TeemuSailynoja/posterior-sbc).

**Mechanism.** Standard prior-predictive SBC (Talts 2018) exploits `π(y', θ', θ'') = π(θ''|y') π(θ'|y') π(y')`. Posterior SBC (Sec. 3, Eq. 3) does sequential Bayesian updating: (a) fit model once on `y_obs` → draws `θ'_i ~ π(θ|y_obs)`; (b) simulate pseudo-data `y_i ~ π(y|θ'_i)`; (c) run inference on augmented dataset `(y_obs, y_i)` → `θ''_i ~ π(θ|y_i, y_obs)`; (d) compute PIT `u_i = P(θ'' < θ' | y_i, y_obs)`. Uniformity holds iff inference is calibrated INSIDE the region of parameter space the posterior actually occupies.

**What it diagnoses.** Standard SBC: "is the algorithm calibrated averaged over the prior?" Posterior SBC: "is the algorithm calibrated averaged over the posterior given y_obs?" — i.e., faithful in the region of θ-space that matters for THIS dataset. Fig. 1: cancelling-bias regions average out under prior SBC but get exposed when y_obs lands inside one.

**Inputs/outputs.** Requires generative model (likelihood you can sample from), inference algorithm under test, observed dataset y_obs. **Does NOT need access to "true DGP"** — the simulator IS the model. Outputs: PIT-ECDF-difference plots + 95% simultaneous bands per parameter, plus joint log-likelihood test quantity (recommended).

**Relationship to unknown-DGP problem.** **Partial answer.** Still requires the MODEL's own generative process can be simulated; doesn't require knowing the true DGP. Cannot detect model misspecification per se (Sec. 3 contrasts with PPC). So it addresses one half: "given my model class, is inference faithful for the posterior implied by THIS y_obs?" Doesn't address: "is my model the right one for this y_obs?" Discussion explicit: "passing posterior SBC checking is a necessary but not sufficient condition to trust the posterior inference."

**Failure modes.** Augmented-posterior drift (paper suggests using a subset of y_obs for the first fit); model misspecification not detected; multiple comparisons (use joint log-likelihood test quantity); computational cost = N + 1 fits, each on 2× data.

**Deployment relevance for pytyche.** Concretely: at fit time, sample θ'_i from BCF posterior chains, simulate y_i via existing generators, refit BCF on doubled dataset, score PIT-ECDF. Would tell user "the BCF MCMC is faithful (or not) for the posterior region your data implies" — useful for hurdle outcomes where funnel-like geometry can hide. **However**, does NOT answer "is my isotonic R(p) correct at deployment when I don't know the true DGP." Posterior SBC certifies the inference engine, not the calibration map.

**Implementation cost.** ~300-500 LOC for orchestrator + plotting + 2-3 test quantities. Reuses existing PIT-ECDF infrastructure. Cost driver: N augmented BCF fits, each ~2× dataset; at n=10k current per-fit ~minutes, N=200 → hours per deployment check. Tractable per-user; nontrivial as CI gate.

**Verdict.** Adopt as deployment-time diagnostic, but do not market it as solving the unknown-DGP calibration problem. Strong fit for validating BCF MCMC faithfulness on user's actual posterior geometry. Strong fit for amortized neural calibrator if ever added (cost is negligible there). Weak fit for the stated open question — it assumes the model class is correct and tests the inference engine. Orthogonal to isotonic R(p) validity. Add as `pytyche.calibrate.posterior_sbc` once architecture work lands. Don't replace the prior-predictive SBC sweep regression gate.

### Deep read: Conformal meta-learners (Alaa, Ahmad, van der Laan 2023)

**Paper:** Alaa, Ahmad, van der Laan (NeurIPS 2023).
[arXiv:2308.14895](https://arxiv.org/abs/2308.14895).
**Note:** project carry-forward doc incorrectly attributes to "van der Schaar"; actual third author is **van der Laan** (same as the causal isotonic paper).

**Mechanism.** Wrapping pattern. (1) Nuisance fit on D_φ: φ̂ = (π, μ̂₀, μ̂₁); propensity assumed known. (2) Pseudo-outcome regression on D_t (Table 1): IPW-, X-, or DR-learner pseudo-outcome `Ỹ_φ`; fit `τ̂(x) = E[Ỹ_φ|X=x]`. (3) Conformal calibration on D_c (Eq. 9-10): compute conformity scores `V_φ,k = |τ̂(X_k) − Ỹ_φ,k|`, interval `Ĉ_φ(x) = [τ̂(x) ± Q_{V_φ}(1−α)(1+1/|D_c|)]`. Key trick: conformity scores are computed against pseudo-outcome Ỹ_φ, not unobservable Y(1)−Y(0).

**Distribution-free guarantee.** Theorem 1: marginal coverage `P(Y(1) − Y(0) ∈ Ĉ_φ(x)) ≥ 1−α` for `α < α*` if V_φ stochastically dominates V*. Theorem 2: IPW and DR satisfy MCX ordering for *any* data distribution provided π known. X-learner has no distribution-free order.

**Does NOT guarantee.** Conditional coverage — never claimed. Interval width is CONSTANT in x under absolute-residual scoring. Informativeness — proof requires V_φ MORE variable than V*, so intervals are wider than oracle by construction. Unconfoundedness still required (it's an assumption, not relaxed).

**The conservativeness problem.** Substantial and empirical. Synthetic Setup A (target 0.9): IPW achieves **0.99**, DR **0.96**. Setup B: IPW **0.99**, DR **0.99**. NLSM: "DR-learner performance deteriorates when conformity scores have very strong dominance over oracle." Across 77 ACIC settings: "all models achieving target coverage displayed conservative intervals." Typically **9pp over-coverage at 0.9 target for DR**, often more for IPW. Worse on low-overlap regions where IPW weights blow up.

**Zero-inflated/hurdle relevance.** Not addressed. DR pseudo-outcome `Ỹ_φ` involves IPW-reweighted residual + μ̂₁−μ̂₀. For zero-inflated outcomes the conformity-score distribution will be bimodal/spike-and-slab; (1−α) empirical quantile dominated by non-zero arm. Not formally broken (conformal guarantee survives any score distribution) but resulting interval far wider than necessary on all-zero population, possibly still under-warns on heavy tail. MCX argument goes through but α* could shrink with spike size. **Paper provides no tools to diagnose this for hurdle outcomes.**

**Deployment (sequential targeting).** Needs exchangeable calibration set. Pytyche batched sequential targeting: allocation depends on past data → exchangeability breaks across rounds; even within a round, next round's test points come from different covariate distribution. Pushes toward adaptive CP (Gibbs & Candès 2021) or covariate-shift CP (Tibshirani) — Alaa doesn't solve this.

**BCF vs conformal (the conditional-vs-marginal issue).** BCF posterior CI at x is CONDITIONAL — width adapts to local uncertainty. Thompson sampling needs this. Conformal absolute-residual interval is constant-width in x — can over-cover at low-uncertainty regions and under-cover at high-uncertainty regions; only marginal coverage works out. BCF gives the right SHAPE for Thompson; conformal gives the wrong shape with the right WORST-CASE guarantee. Different purposes.

**Implementation cost.** ~1-2 days for prototype + tests (reference impl exists as ~150 LOC Python). Calibration set is held-out split; pseudo-outcome wiring through existing nuisance+BCF infrastructure. Calibration-log uncalibrated.

**Verdict.** Skip as primary, downgrade from "safety-net wrapper" to "research direction — investigate score distribution under zero-inflation before committing implementation budget." Reasons: BCF+SBC+R(p) gives x-conditional intervals matching Thompson needs; conformal replaces those with marginal frequentist bands (strictly worse for target use case). 9-10pp empirical over-coverage real and material. Zero-inflation conformity-score distribution unstudied. Sequential exchangeability breakage requires adaptive CP (extra work). Also fix author attribution in carry-forward doc.

### Deep read: SBC test quantities (Modrák et al. 2025)

**Paper:** Modrák, Moon, Kim, Bürkner, Huber, Faulkenberry, Carpenter, Vehtari, "Simulation-Based Calibration Checking for Bayesian Computation: The Choice of Test Quantities Shapes Sensitivity," *Bayesian Analysis* 20(2), 2025, pp. 461–488. PMC mirror: [PMC12490788](https://pmc.ncbi.nlm.nih.gov/articles/PMC12490788/).

**Core claim.** SBC is a *family* of checks parameterized by a test quantity `f(θ, y)` — a scalar function of parameters AND data — not a single rank statistic on parameters alone. Sec 1.4 (p. 465): "Choice of test quantities greatly influences usefulness and sensitivity"; data-dependent quantities enable detection of "any conceivable mismatch."

**Theoretical core.** Theorem 6 (p. 471): for the density-ratio `g(θ,y) = π_post(θ|y)/φ(θ|y)`, SBC w.r.t. g passes iff `π_post = φ` almost everywhere — **completeness**. Theorem 7 (p. 471): any posterior that ignores a portion of data via a reduction map `t: Y → Y'` STILL PASSES SBC for any test quantity that doesn't depend on the discarded data — **parameter-only SBC has a giant blind spot**. Conclusion: parameter-only SBC is necessary but insufficient; some data-dependent quantity always exists to plug the blind spot.

**Standard Talts (2018) limitations.** (1) Data ignorance: posterior=prior passes parameter SBC trivially (Theorem 7, Case 2). (2) Wrong correlations: gets each marginal right while discarding correlations — passes (Case 5, Fig. 7). (3) Canceling discrepancies: opposing biases that cancel in expectation leave parameter ranks uniform (Theorem 8, Case 6). (4) Small biases: modest bias takes far longer to detect via marginals than via likelihood or parameter differences (Case 7).

**Proposed alternatives.** Joint log-likelihood `log π_obs(y|θ)` (top recommendation — "first to show serious issues" in nearly every case); pointwise log-likelihood (selective ignorance); parameter products/differences (correlation); non-monotonic transforms (canceling regional); log prior density (prior bugs); problem-specific predictions (whatever user cares about).

**Connection to functionals/causal quantities.** Paper does NOT explicitly discuss ATE/CATE/coverage but Sec 6.1: "It also makes sense to add test quantities tailored to the specific inferential goals" (predictions, etc.). The recipe: if you care about functional `τ(θ,y)`, use it as a test quantity. Theorem 5 (p. 470): uniform ranks for f imply marginal of f under approximation = marginal of f under true posterior. **Coverage at a fixed α is just one (very lossy) projection of that distribution.**

**Power analysis (Sec 4, γ statistic Eq. 7).** Posterior=prior: joint-likelihood detects at **S≈10**, parameter ranks **never** detect. Ignore 1 of 3 points: joint-likelihood at S≈20, pointwise more sensitive. Ignore 1 of 20: joint barely detects at S=1000, pointwise stays sensitive. Wrong correlation: products/joint at S≈30-50, parameters never. Small bias: likelihood + parameter-differences much earlier than marginals.

**Practical recommendations (Sec 6.1).** Default set: (1) Each individual model parameter; (2) **Joint log-likelihood `log π_obs(y|θ)`** (top); (3) Problem-specific functionals; (4) Pairwise products/differences if correlation matters; (5) Log prior density if prior correctness uncertain. Caveat (Sec 6.2): more quantities → more chances of false positives; Bonferroni hurts power; multiplicity structure "poorly understood; future work needed."

**Relevance to pytyche's cov90 problem.** Pytyche currently scores BCF calibration via empirical coverage at fixed nominal levels {0.5, 0.8, 0.9, 0.95, 0.99} on parameters/CATEs. In Modrák's framework that's **ONE projection of ONE rank distribution on ONE class of test quantity (parameter-only, threshold-collapsed).** What the paper says: (a) cov90 is a lossy projection — full rank-CDF carries strictly more information; (b) it's parameter-only — by Theorem 7, if BCF sampler ignores a slice of y, cov90 of CATE can stay correct. **Per-config achieved coverage IS already approximately the right thing, but only at one α.** Better: report full rank-ECDF + γ statistic for an integrated mis-uniformity signal. For decision-relevant quantities (Thompson regret, GATE RMSE, width-to-spread): use them DIRECTLY as test quantities.

**Implementation cost.** ~0.5-1 day for test-quantity hook + joint-likelihood + γ stat + plumbing; ~0.5 day to refactor calibration report. Total raw ≈ 1-1.5 days. Calibration-log uncalibrated.

**Verdict.** YES, adopt narrowly. Concrete upgrade: (1) Stop collapsing to cov90 — report rank-ECDF + γ statistic for every test quantity, per-config (keep cov as summary, not score); (2) Add joint log-likelihood as a test quantity (Sec 6.1 #1 recommendation, catches data-ignorance failures parameter/CATE marginals miss); (3) Add inferential-goal test quantities matching pytyche's downstream use (CATE at query points, GATE within quintile, Thompson-regret functional); (4) Keep per-parameter/per-CATE marginal ranks for individual-parameter bugs; (5) Use ECDF-difference plots, not single-α coverage tables, as primary visual diagnostic. Avoid multiple-comparison trap: pick small principled default set, don't shotgun.

### Deep read: Robust Bayesian Causal Inference (Alexopoulos & Demiris, Nov 2025)

**Paper:** Alexopoulos & Demiris, "On robust Bayesian causal inference,"
[arXiv:2511.13895](https://arxiv.org/abs/2511.13895) v2 (Nov 2025).

**Mechanism.** Generalized Bayesian inference (Bissiri-Holmes-Walker 2016) with likelihood-based loss. Generalized posterior (Eq. 1): `π_ω(θ|y) ∝ π(θ) · exp(-ω · L(θ,y))` — tempered/power posterior. Scoring rule (Eq. 2): `S(F, τ) = (τ̂_ω - τ)² + S_int(l_ω, u_ω; τ)` where S_int is the Gneiting-Raftery interval score. Proposition 1: propriety (mean + interval). Proposition 2: under correctly-specified Gaussian, expected score uniquely minimized at ω=1. ω selected by literal **grid search** over `{ω_1, ..., ω_B}` (Algorithm 1).

**The crucial wrinkle.** Scoring rule needs ground-truth τ. In practice they don't have it. Actual procedure: **mask never-treated cells / construct placebo pseudo-treated units (where τ_it ≡ 0)**, fit on unmasked panel, score predictions on masked cells, pick (ω, K) minimizing average score over placebo cells. So ω is tuned not on the true causal estimand but on **counterfactual prediction error on held-out controls treated as placebo**.

**What's calibrated.** Both **point estimate and central (1-α) credible interval** of the causal estimand. Estimand is unit-time-specific τ_it (panel) or regression coefficient τ (cross-section). One ω per panel (or per district when stratifying). **No per-individual recalibration in BCF/CATE sense.**

**Robustness scope.** Robust to likelihood/structural misspecification of the working model (omitted confounders, wrong K factors, wrong functional form). NOT robust to prior shift, nuisance-model misspecification in DR sense, or identification failure.

**Assumptions.** SUTVA + conditional unconfoundedness; parametric working likelihood with tractable log-likelihood; **existence of never-treated controls with long pre-periods** for placebo validation (structural); overlap implicit. The score function assumes effect surface similar on treated vs control (transportability of misspecification).

**Theoretical guarantees.** Minimal. Proposition 1 (propriety, mean+interval not strict). Proposition 2 (correct-spec gives ω*=1). **No consistency theorem for ω̂, no coverage guarantee, no BvM-style results, no finite-sample bounds.** Compare to Syring-Martin (2019) (cited) which derives ω calibration that asymptotically achieves nominal coverage — paper explicitly positions itself as non-asymptotic and focused-estimand instead.

**Failure modes.** No never-treated controls → ω̂ undefined. Treated-vs-control differ in misspecification structure → ω from controls doesn't transport. Flat score surface in (K, ω) acknowledged (Discussion iv). **Heavy-tailed outcomes / zero-inflation not addressed** — Gaussian working likelihood is wrong for hurdle revenue. Strong heterogeneity: single ω can't deliver per-individual CATE calibration. High n with B grid points → cost is O(B × MCMC).

**Applicability to pytyche.** Direct application awkward. ω-tempering of BCF posterior mechanically simple (one floating-point multiply in MH ratio). But scoring rule needs ground-truth τ — paper manufactures via placebo never-treated cells. **Pytyche is cross-sectional, not panel.** Cross-sectional translation: hold out subset of untreated individuals, score predicted Y(0) against observed Y on holdout — this scores the outcome regression, **not τ itself**. To score τ requires placebo treatment indicator (D=1 fictionally with τ=0), essentially equivalent to scoring outcome-model fit. The calibration target shifts from "calibrated τ" to "calibrated Y(0) prediction on controls" — much weaker guarantee.

**Comparison to SBC + R(p) and Yiu/RoBART/Breunig.** Fundamentally different paradigm. SBC+R(p) requires simulated DGPs; recalibrates posterior quantiles post-hoc via isotonic on simulated ranks; works on any posterior summary. Alexopoulos-Demiris requires real held-out controls (placebo cells), not simulated DGPs; re-fits posterior with tempered likelihood; addresses miscalibration assumed to stem from **likelihood misspecification only**. Complementary not substitutes — could be stacked. Does NOT cite RoBART/Breunig; sibling to Yiu-style general-Bayes lineage (Bissiri-Holmes-Walker, Holmes-Walker 2017, Lyddon 2019, Syring-Martin 2019) but explicitly **non-asymptotic and estimand-focused** rather than coverage-asymptotic.

**Implementation cost.** ~4-5 days raw: tempered MH ratio (~0.5d), interval-score + holdout scaffolding (~0.5d), grid driver (~1d), hurdle variant w/ two-stage tempering (~1-2d), tests + integration (~1d). Calibration-log uncalibrated; range 3-7 days.

**Verdict.** Skip as primary; possibly worth one prototype branch in `research/` as opt-in misspecification diagnostic. Reasons: (1) Method's headline guarantee depends on placebo-cell validation — panel-data-specific; cross-sectional analogue only validates Y(0) prediction not τ. (2) Estimand is single scalar τ — pytyche's value proposition is per-individual CATE; single ω can't deliver per-individual recalibration. (3) Zero-inflation unaddressed. (4) Theory thin. (5) HOWEVER: underlying idea (tune one scalar via proper score on held-out data) is cheap to implement and orthogonal to SBC+R(p). Diagnostic value alone (number saying "your model is X% misspecified") probably worth ~1 week of work even if you never expose the tempered posterior as production output. Recommended posture: not in main calibration pipeline; possibly worth one prototype branch in `research/` exposing ω-tempering + interval-score-on-controls as a diagnostic, gated behind a flag, with results logged but not used to mutate user-facing posterior.

## Synthesis

### What the literature actually says about the unknown-DGP problem

**No single approach solves it.** Each paper has its own limited theoretical guarantee, and the assumptions don't compose freely:

| Method | Needs simulated DGPs? | Calibrates what? | Per-individual? | Hurdle RPV OK? | Sequential OK? |
|---|---|---|---|---|---|
| SBC + isotonic R(p) (current) | Yes (training-time) | Coverage of intervals | Yes (per-fit) | Bounded with care | Per-round refit |
| Causal isotonic (vdL 2023) | **No** (uses user's real data) | Point estimate bias | Yes (score-conditional) | **No** (bounded Y) | Per-round refit |
| Posterior SBC (Säilynoja 2025) | No (uses model+y_obs) | Inference faithfulness for THIS y_obs | Implicit (joint) | Independent of Y dist | Per-round refit |
| Conformal CATE (Alaa 2023) | **No** (uses calibration set) | Marginal coverage (frequentist) | No (constant width) | Untested, score bimodal | Exchangeability breaks |
| SBC test quantities (Modrák 2025) | Yes (training-time) | What you ask it to | Yes (per-quantity) | Yes (no Y-distrib assumptions) | Per-round refit |
| Robust Bayes ω-tempering (Alex-Dem 2025) | **No** (uses held-out controls) | Single estimand (point + interval) | **No** | No (Gaussian wkg likelihood) | Untested |

**Key cross-cutting observations:**

1. **The methods address DIFFERENT problems.** Causal isotonic: point-bias calibration (where the prediction sits). SBC+R(p): coverage calibration (whether intervals contain truth). Posterior SBC: inference faithfulness in the data-implied region. Conformal: marginal frequentist safety net. Modrák: which test quantities catch which miscalibration types. Robust Bayes: tempering for likelihood misspecification. Some compose; none substitute for each other.

2. **The genuine unknown-DGP-friendly methods (no simulated training DGPs needed) are causal isotonic, conformal CATE, and ω-tempering.** All three have *separate* failure modes on hurdle RPV (bounded outcome, IPW noise on zero-inflation, single-scalar single-estimand). None solves the per-individual CATE interval problem on its own.

3. **Posterior SBC closes a different gap.** It addresses "is inference faithful for THIS y_obs given my model class?" — orthogonal to "is my model class right for this y_obs?" Useful as a deployment-time MCMC diagnostic, NOT a model-misspecification check.

4. **Modrák's blind-spot result (Theorem 7) is the most important single finding for pytyche's current state.** Parameter-only / CATE-only SBC has a giant blind spot for data-ignorance failures. Pytyche's existing SBC pipeline + cov90 scoring sits in exactly that blind spot. The fix is cheap (add joint log-likelihood + inferential-goal test quantities + ECDF plots) and uniformly improves diagnostic power regardless of which calibration method we use downstream.

5. **The "safety net" framing for conformal looks weaker after deep reading.** The empirical over-coverage is 9-10pp (real and material). Sequential exchangeability is broken. Zero-inflation conformity-score distribution unstudied. Worth investigating before committing implementation budget.

6. **Composition opportunities ranked by promise:**
   - **Modrák test quantities + everything**: orthogonal improvement; better diagnostic power regardless of what calibration method runs underneath.
   - **Causal isotonic + SBC R(p)**: causal isotonic for point-bias on real data, SBC R(p) for interval coverage on simulated DGPs. Adjacent corrections that could stack. **But causal isotonic doesn't directly work on hurdle RPV.**
   - **Posterior SBC + standard SBC sweep**: development-time (prior SBC sweep) + deployment-time (posterior SBC on user data). Diagnostic stack, doesn't change the underlying calibration.
   - **Robust ω-tempering as opt-in diagnostic only**: not the primary path but cheap, gives a "how misspecified is your model" scalar at deployment.

### Concrete actionable findings for pytyche

In rough order of impact-to-cost:

1. **Update SBC test quantities (Modrák, ~1-1.5 days).** Add joint log-likelihood as default. Add inferential-goal test quantities (CATE at query points, GATE in quintile, Thompson-regret functional). Switch primary diagnostic from cov-at-fixed-α to ECDF-difference plots + γ statistic. Keep coverage as summary line. This is the highest-leverage single change in the deep-read pile — it improves diagnostic power regardless of which calibration method runs underneath.

2. **Causal isotonic for point-CATE bias correction on bounded outcomes (~1-2 days).** Adopt as `pytyche.calibrate.causal_isotonic` opt-in. Doesn't apply to hurdle RPV directly (bounded-support violated, IPW noise on zero-inflation). Could apply to the conversion (binary) component cleanly; intensity component with truncation. Stacks with SBC+R(p) — corrects point bias before R(p) corrects coverage. This is the closest published analogue to "calibrate on user's real data."

3. **Posterior SBC as deployment-time MCMC diagnostic (~2-3 days + N fit budget).** Validates BCF MCMC faithfulness on user's actual posterior geometry. Strong fit; especially useful for hurdle outcomes where geometry can hide. Does NOT solve unknown-DGP problem but plugs a different gap (deployment-time inference validation).

4. **Conformal CATE — investigate before committing (~research note, no code).** Specifically: simulate the DR conformity-score distribution on a hurdle DGP. If it stays sane, conformal-as-safety-net is viable. If it explodes (bimodal, heavy-tail), conformal drops out and we look at weighted CP / adaptive CP instead. Avoid the trap of building it without checking.

5. **Robust Bayes ω-tempering as research mode (~3-5 days, low priority).** Diagnostic value as "how misspecified is your model" scalar. Don't expose tempered posterior as production output. Defer until after #1-3.

### What the literature does NOT solve

These remain genuinely open:

- **Per-individual CATE interval calibration on unknown real-world DGPs.** Causal isotonic does point not intervals. Conformal does marginal not conditional. SBC+R(p) needs simulated DGPs we don't have. Robust Bayes does single scalar not per-individual.
- **Calibration when the simulated-DGP training set doesn't match the real DGP.** This is the deployment-shift problem. None of these papers address it directly; their substitutes (use real data instead of simulated DGPs) have other limitations.
- **Calibration for zero-inflated / hurdle outcomes.** Three of five methods explicitly fail on bounded-support / heavy-tail / IPW assumptions. Pytyche is operating in literature whitespace here.
- **Sequential-targeting calibration with broken exchangeability.** Adaptive CP, online SBC, posterior-update calibration — directions exist but none are deployed in pytyche.
- **The "what is a DGP class" question.** The user asked this directly. None of the literature defines it operationally. Agentic DGP simulation is one approach. Observable-conditioned R(p) is another. Robust optimization over a plausible-set is a third. The literature doesn't pick among these.

### What this re-grounds in the project docs

The bullet from `large-n-calibration-literature-2026-05-26.md` §9d ("most defensible calibration architecture, subagent's read") still holds approximately:
- Small n (1k-30k): BCF native intervals well-calibrated.
- Mid n (30k-250k): scale-conditioned isotonic R(p).
- Large n (250k+): no clean published solution.
- All scales: conformal back-stop wrapper.

What the deep reads sharpen:
- The "all scales: conformal back-stop" is weaker than that doc suggested. Investigate score distribution under zero-inflation before building.
- "Causal isotonic = closest published analogue to SBC+R(p)" is HALF right — it's a point-bias analogue, not a coverage analogue. The two are complementary not redundant.
- The "EIF for p·m closed" finding survives. None of the five papers re-opens that path.
- The "scale-conditioned R(p) at mid n" is what we just built as the kernel-weighted layered fitter. Empirically it works.

### What pytyche needs from the literature it doesn't have

- A coverage-calibration analogue of causal isotonic (regression-based, on user's data, distribution-free for intervals). Doesn't exist; Alaa's conformal is the closest but with the limitations above.
- A principled definition of "DGP-class similarity" that's deployable. Doesn't exist in the calibration literature; possibly adjacent in distributional robustness / out-of-distribution detection literature (not surveyed here).
- A calibration method designed for zero-inflated hurdle outcomes. Doesn't exist.
- A meta-learning / amortized calibrator that maps observable data features to calibration corrections. The amortized-Bayes literature gestures at this but doesn't focus on CATE coverage; this is genuine research whitespace.

### Suggested next-step posture

**Do not propose another small experiment as the next thing.** The right next thing is one or both of:

1. **Update the concept doc** (`docs/concepts/bcf-calibration-at-scale.md`) using the deep-read material above to replace the stale binary-mechanism framing with the three-mechanism picture, the test-quantity reframe of the calibration objective, and the genuine open-problem catalog (none of which is "we just need T=200"). This is 1-2 sessions of writing on top of this scratch doc.

2. **Pick ONE concrete library upgrade from the actionable list** above (most likely Modrák test quantities, since it's the cheapest highest-leverage improvement) and OpenSpec/implement it. Don't try to do all five at once.

The unknown-DGP problem itself remains unsolved by the literature. Pytyche sits at the cutting edge of a genuinely novel problem — that's not failure, it's the position the project documents itself as occupying. The deep reads confirm there's no shortcut.

