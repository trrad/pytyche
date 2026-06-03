# Large-n BART/BCF calibration — literature and practice survey, 2026-05-26

Companion to `perturb-investigation-2026-05-26.md`. Captures two subagent
literature surveys fired this session: (1) the empirical and theoretical
literature on BART/BCF posterior under-coverage at scale, and (2) a
focused comparison of BCF vs GRF/DML/conformal for mid-market n with
sequential targeting as the downstream use case.

Both surveys went deep and produced material the project should retain
independent of the perturb investigation outcome. This doc consolidates
the headline findings, the citations, and the project-relevant
interpretations. It is research notes, not a concept doc — when the
project commits to a path the relevant pieces should migrate to
`docs/concepts/`.

## 1. Phenomenon framing in the literature

The pattern the project observes — credible intervals that contract
faster than the bias vanishes, so coverage decays monotonically as n
grows — is **documented but underspecified** in the BART literature.
The community has not converged on a single name. The cleanest framing
from the recent literature (RoBART 2025, Yiu 2025, Tan 2024 collectively):

> **Posterior over-concentration of a plug-in functional under
> non-Donsker / slowly mixing tree priors.**

Three intersecting mechanisms in the literature:

### 1a. Function-class approximation bias (the "Donsker / RoBART" mechanism)

- Classical Bayesian CLT gives `O(1/√n)` concentration, but the
  piecewise-constant BART class has approximation error that does NOT
  vanish at `n^{-1/2}` for multivariate smooth targets.
- Breunig, Liu & Yu (2025), "Adaptive Bayesian Inference on the Average
  Treatment Effect Using Robust Bayesian Adjustment" (RoBART,
  arXiv:2509.24634): establishes a Bernstein-von-Mises theorem with an
  explicit non-vanishing bias term in the limit law. The standard
  Donsker condition "is difficult to justify for piecewise-constant
  BART with multivariate covariates" because Hölder smoothness α <
  q₀/2 (q₀ = covariate dimension).
- Empirical evidence (RoBART simulation Design IV, n=500): standard
  BART CP=0.607 vs RoBART CP=0.930.
- Breunig, Liu & Yu (2025) Econometrica 93:539-568, "Double Robust
  Bayesian Inference on Average Treatment Effects" (arXiv:2211.16298):
  the ATE-focused predecessor. Pilot estimators correct both prior and
  posterior; achieves asymptotically exact coverage.

### 1b. MCMC mixing failure (the "Tan/Petrillo/Kim-Rockova" mechanism)

- Tan, Ronen, Saarinen & Yu (2024), "The Computational Curse of Big
  Data for Bayesian Additive Regression Trees: A Hitting Time
  Analysis" (arXiv:2406.19958): proves mixing penalty Ω(n^{1/2}) for
  the additive case and *exponentially* in n for Bayesian-CART with
  root dependence. Empirically: Gelman-Rubin R̂ across six datasets
  shows "an increasing trend with n, indicating mixing performance
  degrades as n increases." Modifications that dampen multimodality
  "often yield improvements to coverage of credible intervals."
- Ronen, Saarinen, Tan & Yu (2022), arXiv:2210.09352: first lower-bound
  result — exponential in n for a one-tree BART subset.
- Kim & Ročková (2025), "On Mixing Rates for Bayesian CART", EJS 19(2)
  / arXiv:2306.00126: polynomial mixing under "hierarchical
  connectivity" of the signal; without connectivity (the common case
  for localized treatment effect modifiers in causal DGPs), mixing
  can be exponential. **Proposes Twiggy BART** — attach/detach entire
  subtrees rather than single leaves — and shows it recovers
  polynomial mixing in much broader regimes.
- Petrillo (2024), "Very Fast BART on GPU" (arXiv:2410.23244), bartz
  paper: the library author concedes — "this MCMC is quite complex,
  and moves the tree structures slowly. In practice in most problems
  it will not reach convergence, i.e., it won't sample the tree
  structures from their actual posterior."

### 1c. Plug-in bias bleeding into derived functionals

- BART contracts at minimax rates *for the regression function*
  (Ročková & van der Pas 2020, Annals of Statistics, arXiv:1708.08734;
  Saha & Ročková 2019 arXiv:1905.03735). But contraction in L²
  ≠ coverage of credible intervals on plug-in functionals like CATE
  or ATE.
- Yiu, Fong, Holmes & Rousseau (2025), JRSS-B 87(4):1025+
  (arXiv:2306.06059): general theory of semiparametric posterior
  corrections via one-step EIF terms + Bayesian bootstrap. On ACIC
  2016 simulations: uncorrected posterior coverage 64.9% → 93.7%
  (n=1000), 67.4% → 95.8% (n=2000). Direct evidence the
  uncorrected-Bayes-posterior under-covers at small-to-moderate n in
  ATE settings.

### 1d. Increasingly viewed as a false dichotomy

The 2024-2025 literature converges on: **all three mechanisms are
present and additive.** Kim & Ročková: mixing penalty depends on
signal smoothness. Tan: mixing penalty grows with n in ways that look
like bias. Breunig (RoBART): bias depends on smoothness in ways that
look like a sampler problem. The project's empirical observation
(perturb partially closes the cov90 gap; the residual is structural)
is exactly consistent with this — both mixing and bias contribute,
and addressing one leaves the other.

## 2. The empirical gap the project's own work fills

**No paper appears to publish a fixed-DGP scan of (n, coverage) for
BART/BCF spanning 10k → 1M.** Closest things:

- Tan et al. 2024: fixed n at several values, varies *other* knobs,
  plots mixing diagnostics not coverage.
- Deshpande, Kang, Kokandakar (2023), "BCF and the 2022 ACIC Data
  Challenge" (arXiv:2211.02020): reports 33-82.5% coverage (median
  49%) for overall ATT, 26.5-81% for subgroup ATTs, at the challenge's
  ~500 practices × 4 years × multiple beneficiaries scale. Diagnosis:
  "the rather low coverages are likely driven by the combination of
  [model] bias and the extremely large sample size." Mitigation tried:
  flexible (GBM) propensity scores → longer intervals with better
  coverage; sparsity-inducing splitting priors → not much help. But
  Deshpande can't decompose what would happen at smaller n on the same
  DGP.
- RoBART / Yiu: small n only.

**The project's own scaling table (Friedman, n=5k → 500k+, monotone
cov90 decay) appears to be the most direct empirical demonstration of
the n-scaling pattern in the literature.** This is a real publishable
contribution.

## 3. ACIC and practitioner BCF results

ACIC 2016 (Dorie, Hill, Shalit, Scott & Cervone 2019,
*Statistical Science*, arXiv:1707.02641):

| Method | SATT cov90 | Interval width | CATE point estimation |
|---|---|---|---|
| ps-BART | 88% | reference | top performer |
| BCF | 82% | ~45% shorter than ps-BART | **best CATE point** |
| vanilla BART | similar to BCF | ~55% wider than BCF | — |
| GRF / causal-RF | "far below nominal" | — | worse than BART/BCF |

ACIC 2017 (Hahn, Murray & Carvalho 2020, Bayesian Analysis,
re-evaluation; the targeted-selection benchmark): BCF dominates GRF
and vanilla BART on bias, RMSE, PEHE. The "targeted selection" regime
— treatment assigned based on expected outcome — is exactly the
sequential-targeting use case.

Künzel, Sekhon, Bickel & Yu (2019), PNAS
(https://www.pnas.org/doi/10.1073/pnas.1804597116): across 300+
scenarios, BART most reliable on average. Driven primarily by
*stability* (low variance) → lowest average RMSE at fixed n.

Wendling et al. (2018), Statistics in Medicine,
https://onlinelibrary.wiley.com/doi/10.1002/sim.7820: observational
EHR data. "BART-based methods appear to be a strong default choice for
heterogeneous effect modeling... frequently outperforming competitors
and never lagging far behind."

**Across all these comparisons, BCF dominates GRF / causal-forest /
meta-learners on CATE in the project's target n range (1k-100k).**
The advantage is sample efficiency: BCF achieves comparable or better
coverage with materially shorter intervals.

## 4. Why BCF is more sample-efficient than GRF (mechanisms)

1. **Bayesian shrinkage to homogeneity.** BCF's tau prior (α=0.25,
   β=3) puts substantial mass on the constant-CATE function. When data
   don't support heterogeneity, the posterior pulls toward the ATE.
   GRF has no such shrinkage — splits driven purely by gradient
   criteria, creating spurious splits from noise at small n.

2. **Separate regularization of mu and tau (the BCF innovation).** GRF
   uses the same forest structure for both nuisances and treatment
   effect. BCF's two-forest structure with prognostic forest carrying
   propensity-score information prevents regularization-induced
   confounding (RIC).

3. **Honest splitting (GRF) costs sample efficiency.** GRF's honesty
   requirement splits the sample into split-set and estimation-set,
   halving effective n. At n=10k this is non-trivial. The "Honest
   Truth About Causal Trees" (2025, arXiv:2509.11381) shows the
   penalty is √log log n asymptotically (vanishing slowly), but in
   finite samples in the project's regime it's real.

4. **GRF's asymptotic-Gaussian inference is a large-n promise.**
   Wager & Athey's bootstrap-of-little-bags variance estimator has
   documented small-n issues (negative variances). EconML applies a
   Bayesian non-informative-prior correction — so even GRF in practice
   does quasi-Bayesian shrinkage at mid-market n.

## 5. Practitioner state of the art

Reviewed Netflix, Uber, Spotify, Microsoft, Lyft, Airbnb tech
blogs/papers. **None deploy BART/BCF at scale for CATE.** They use:

- **GRF / causal_forest** (Athey, Tibshirani, Wager 2019,
  arXiv:1610.01271) — dominant production CATE method.
- **DoubleML** (Chernozhukov et al.) — ATE/GATE with orthogonalization;
  semiparametric efficient.
- **Conformal causal inference** (Lei & Candès 2021 JRSS-B; Alaa et al.
  2023 NeurIPS arXiv:2308.14895) — distribution-free marginal coverage.

The negative finding is informative: Petrillo (bartz paper) notes
"the largest BART analysis I know of had n ≈ 500,000 observations
(Pratola et al. 2020)" — the empirical ceiling of published BART
practice. The reason BART/BCF is rare in production at the project's
target scale: **partly speed (now solved by bartz/XBCF/stochtree) and
partly that the coverage-at-scale story has never been compellingly
demonstrated by anyone.**

The "industry uses GRF" pattern reflects production teams operating
at scale where they can afford statistical inefficiency, optimizing
for engineering simplicity and ATE rather than CATE+sequential
decision-making. **Not a methodological judgment that BCF is wrong
for the mid-market CATE+sequential use case.**

## 6. Why the BCF choice is right for pytyche specifically

Three points the subagent surfaced that aren't in the project docs:

### 6a. Conditional vs marginal coverage matters for Thompson allocation

GRF's confidence intervals are about *sampling variability*: averaged
over the forest's randomization and hypothetical resamples of the
data, the point estimate falls in the CI with frequency 1-α. They are
hypothesis-testing / confidence objects.

BCF's credible intervals are about *posterior belief*: given THIS
dataset, the credible interval summarizes the posterior distribution
of the unknown τ(x). They are belief objects.

For Thompson sampling — drawing a posterior sample at each decision
step and allocating as if that draw were truth — **you need a
posterior to draw from**. BCF gives you one directly. GRF gives you a
frequentist CI you can't cleanly Thompson-sample from (you can treat
the point estimate ± variance as a pseudo-posterior, but that's not
what the CI actually represents).

Caveat: if the downstream task is hypothesis-testing or producing a
CI that contains truth across DGPs, GRF's frequentist object is
appropriate. The conditional-coverage-matters claim is specific to
Bayesian decision-making where the posterior IS the deliverable.

Rarely articulated in head-to-head papers because they compare RMSE
and coverage as if those were the only metrics; the downstream
Bayesian-decision use case is treated as secondary.

### 6b. Thompson regret is asymmetric in calibration direction

Russo, Van Roy et al. 2018 Tutorial on Thompson Sampling: regret
guarantees degrade gracefully under posterior miscalibration, but
asymmetrically:

- **Over-confident** posteriors → under-exploration → locked-in
  suboptimal allocations. This is the welfare-loss pattern the
  project's concept doc quantifies (1-3% of oracle lift, concentrated
  in 50k-250k).
- **Under-confident** posteriors → over-exploration → wasted variance
  budget but recoverable.

**For sequential targeting, leaning toward overcoverage at the
calibration step is the safer error.** This affects how the project
should tune R(p) — bias toward pessimism on interval width when in
doubt.

### 6c. GRF doesn't actually solve the large-n problem

GRF's asymptotic-Gaussian inference assumes nuisance convergence rates
that don't hold uniformly across DGPs. Robins, Mukherjee & Rotnitzky
(2020, arXiv:1904.04276) show even GRF's CIs undercover at large n in
high dimensions — just with wider intervals that mask the failure.
Conformal CATE gives *marginal* not conditional coverage.

The bias-variance-coverage trilemma in causal ML: you get any two of
{sample-efficient, point-accurate, well-calibrated} cleanly. BCF
picks the first two and tries to patch the third; GRF/conformal pick
the third by sacrificing the first.

## 7. Calibration approach taxonomy

| Method | Mechanism | Published evidence | Verdict for pytyche |
|---|---|---|---|
| **More trees + soft regularization** | Reduces approximation bias | T³ theory (Rockova & van der Pas); diminishing returns above ~200 trees | Symptomatic partial; doesn't reach nominal at 500k |
| **SoftBART / ridgeBART smoother bases** | Lifts function class above Donsker threshold | Linero & Yang 2018; Yee/Ghosh/Deshpande 2024 (ridgeBART, arXiv:2411.07984) | Theoretically right per RoBART framing, but project's oracle-bias experiment didn't close the gap. Unclear evidence. |
| **Pratola perturb + rotation moves** | Tree-structure mixing | Pratola 2016 (Friedman: cov90 0.54→0.91 at σ²=0.01); project n=5000 reproduction (cov90 0.64→0.88) | Works at small n; partial at large n; **rotation is a no-op per Pratola Fig 12 — perturb does all the work** |
| **Twiggy BART (Kim & Rockova 2025)** | Subtree-level moves; polynomial mixing without signal connectivity | Theory only, not yet empirically benchmarked | **Unexplored in project**; complements perturb; addresses different mixing pathology |
| **Particle Gibbs BART (Lakshminarayanan et al. 2015)** | Global tree proposals via SMC | Original paper shows outperformance on standard benchmarks | Underused; complement to bartz |
| **XBART/XBCF warm-start (GFR)** | MCMC init from greedy fit | He & Hahn 2021 JCGS Table 4: coverage 0.73 → 0.87+ | Already in pytyche; doesn't close the gap at large n alone |
| **One-step EIF correction (Yiu 2025)** | EIF stochastic term + Bayesian bootstrap | ACIC 2016: 65% → 95% at n=2000 (continuous outcomes) | **Project tested four per-channel variants for hurdle RPV** (Naive RPV / Ratio EIF / Log-space / gate_dp per `bcf-calibration-at-scale.md:297-300`); all fail under zero-inflation — IPW-noise blowup near gate=0 or composition-amplification of residual bias. Confirmed failure mode the literature does not document. |
| **Cross-channel EIF for `p·m`** | EIF for the product functional directly, not as composition of per-channel pieces | Not in literature | **Open — has NOT been tried.** Per `bcf-calibration-at-scale.md:770-773` this is "the most important open research question" in the project's hurdle EIF investigation. The per-channel formulations leave cross-channel coupling unaccounted for; a correction handling product covariance directly might work. Same IPW-noise risk is unverified. |
| **RoBART double debiasing** | Prior-shift + posterior EIF | Breunig-Liu-Yu 2025: 0.61 → 0.93 at n=500 | Same IPW-noise risk as Yiu under hurdle outcomes |
| **Causal isotonic calibration (van der Laan 2023)** | Regression-based pseudo-outcomes; doubly-robust | ICML 2023: decreased calibration error across base learners | **Avoids IPW failure mode** — uses regression residuals not IPW. **Closest published analogue to SBC+R(p); unexplored in pytyche.** |
| **Conformal CATE (Lei-Candès, Alaa)** | Distribution-free marginal coverage | Near-exact marginal coverage in benchmarks | **Safety-net wrapper**; gives marginal not conditional but doesn't fail silently |
| **SBC + isotonic R(p) recalibration** | Empirical calibration mapping | Industrial practice analogue (Kuleshov 2018 calibrated regression for DL); van der Laan causal isotonic for the CATE case | **The project's existing primary path.** Needs scale conditioning. |

## 8. Conformal CATE — what it is, clarified

Conformal prediction is a specific statistical procedure (Vovk et al.
2005, "Algorithmic Learning in a Random World"; for CATE Lei & Candès
2021 JRSS-B, Alaa et al. 2023 NeurIPS).

**Mechanism**:

1. Hold out a calibration set (or use cross-fitting).
2. Fit a base predictor (BCF, GRF, anything) on training data.
3. Compute conformity scores on calibration set — e.g., `|y_i − ŷ_i|`
   for regression, or for CATE the absolute deviation from a
   doubly-robust pseudo-outcome.
4. Take the empirical (1−α)-quantile `q_α` of those scores.
5. At prediction time, return `ŷ(x) ± q_α`.

**Guarantee**: under exchangeability of test points with calibration
set, marginal coverage is exactly 1−α — distribution-free,
finite-sample, no asymptotic or model-correctness assumptions. Base
predictor quality only affects interval *width*.

**"Conformal back-stop"** (not standard terminology — project shorthand):
not "use conformal as the primary calibration method", but **use it as
a safety net layer underneath BCF + SBC + R(p)**. If deployment-time
DGP falls outside the SBC training distribution and R(p) doesn't
transfer, conformal still guarantees marginal coverage. You pay in
interval width (conformal is conservative); you don't fail silently.

In code: `pytyche.calibrate.PessimisticCoverage(method='conformal',
alpha=0.10)` wrapped around the BCF posterior, activated when an
in-distribution check on deployment data fails.

**NOT the same as**:
- **Double-ML / DoubleML** (Chernozhukov) — sample-splitting +
  orthogonalization to remove plug-in bias from nuisance estimation.
  Gives asymptotically valid Wald-type CIs based on estimator
  variance. Operates at ATE/GATE level typically.
- **Cross-validation** — for tuning/comparison; gives out-of-sample
  loss estimates, doesn't directly produce CIs.

The three are complementary, not substitutes.

## 9. Strategic implications recorded for future direction

### 9a. The pytyche niche, as the literature defines it

"Bayesian + sample-efficient + calibrated-at-deployment-scale" is a
real open niche. Academic BART community hasn't invested in
calibration-at-scale; production teams have defaulted away to
GRF/DML. Pytyche is targeting an unattended segment.

### 9b. The SBC vs alt-method budget tradeoff

The actionable tradeoff the project faces (articulated more sharply
by the user than by the subagent):

- SBC sweep cost is **method-specific** (re-run per kernel change).
- Perturb is ~10× slower than the no-perturb fast path.
- Running a big SBC sweep on perturb is ~10× more expensive than on
  no-perturb.
- **If we ship no-perturb fast-path + R(p)**: one big sweep per
  release tag; cheap per-fit at deployment. Assumes R(p) can map the
  narrow-posterior chain to nominal — which depends on whether
  miscalibration is purely scale-conditioned (R(p) handles it) or has
  additional structure requiring chain-level intervention (R(p)
  inherits residual miscalibration).

The unknown is what only the cheap-path SBC sweep can tell us. The
decision dependency:

```
run SBC sweep on no-perturb at one n (e.g., 250k) →
  fit R(p) →
  test on held-out seeds →
    R(p) maps to nominal cleanly →  perturb is moot at production scale
    R(p) misses systematically  →  characterize residual; may need
                                    perturb or EIF or structural fix
```

### 9c. The publishable contributions the project sits on

Three pieces the literature lacks:

1. **A fixed-DGP scaling sweep of (n, cov90) for BART/BCF spanning
   1k → 1M.** Project's own table (30k → 1.2M, monotone decay).
2. **Empirical comparison of mixing-vs-bias contributions to
   under-coverage** via the "fix one, see if the other goes away"
   experiment. Tan / Kim-Rockova have the theory; nobody has
   empirically decomposed.
3. **Failure of per-channel EIF correction for zero-inflated/hurdle
   outcomes.** Project tested four per-channel formulations (Naive
   RPV, Ratio EIF, Log-space, gate_dp); all fail under zero-inflation
   for documented reasons (IPW-noise blowup near gate=0;
   composition-amplification of residual bias). Published EIF work is
   continuous-outcome only; this failure mode is not flagged in the
   literature. **Cross-channel EIF (EIF for `p·m` directly) is an
   open research question** flagged in `bcf-calibration-at-scale.md`
   and not yet tested — if it works, it closes the gap; if it
   exhibits the same failure mode, that's also publishable.

### 9d. The most defensible calibration architecture (subagent's read)

Across scales:

- **Small n (1k-30k)**: BCF native Bayesian intervals are
  well-calibrated. Don't over-recalibrate.
- **Mid n (30k-250k)**: Scale-conditioned isotonic R(p). Causal
  isotonic (van der Laan 2023) is the closest published analogue.
- **Large n (250k+)**: No clean published solution. EIF correction
  doesn't work for hurdle (project-tested). Smoother base learner
  unclear. Structural alternatives (RidgeBART, SoftBART) untested at
  scale.
- **All scales**: Conformal back-stop wrapper. Marginal-coverage
  insurance against DGP-distribution shift.

The "swap from SBC → EIF at large n" framing in the subagent's table
is **not principled** — SBC + R(p) is a calibration method that works
at any n provided you can afford the sweep; EIF is a per-fit method
that bypasses the sweep but only works on outcome types where the EIF
is well-conditioned. They aren't competing methods at different
regimes; they're alternative paths through the same problem with
different feasibility-vs-applicability constraints.

### 9e. The most informative comparative experiment the literature lacks

**Thompson regret as a function of n for BCF vs GRF on a fixed
sequential-targeting benchmark**, with calibration treated as an
intermediate variable. Welfare loss is what actually matters;
coverage is the proxy. The project's existing welfare-loss estimate
(1-3% of oracle lift) is the right direction; turning it into a
comparative benchmark vs GRF would be a publishable contribution.

## 10. Source list (consolidated)

**Theory / mechanism papers**:

- Pratola (2016) "Efficient MH Proposals for BART": arXiv:1312.1895
- Ročková & van der Pas (2020) Annals of Statistics: arXiv:1708.08734
- Saha & Ročková (2019) BvM for BART: arXiv:1905.03735
- Linero (2017) and Linero & Yang (2018) JRSS-B SoftBART: arXiv:1707.09461
- Ronen, Saarinen, Tan & Yu (2022): arXiv:2210.09352
- Tan, Ronen, Saarinen & Yu (2024) "Computational Curse": arXiv:2406.19958
- Kim & Ročková (2025) "Mixing Rates for Bayesian CART": arXiv:2306.00126
- Breunig, Liu & Yu (2025) Econometrica double-robust ATE: arXiv:2211.16298
- Breunig, Liu & Yu (2025) RoBART: arXiv:2509.24634
- Yiu, Fong, Holmes & Rousseau (2025) JRSS-B semiparametric corrections: arXiv:2306.06059

**Empirical BCF / ACIC**:

- Hahn, Murray & Carvalho (2020) Bayesian Analysis BCF: https://projecteuclid.org/journals/bayesian-analysis/volume-15/issue-3/Bayesian-Regression-Tree-Models-for-Causal-Inference--Regularization-Confounding/10.1214/19-BA1195.pdf
- Dorie, Hill, Shalit, Scott & Cervone (2019) Statistical Science (ACIC 2016): arXiv:1707.02641
- Künzel, Sekhon, Bickel & Yu (2019) PNAS: https://www.pnas.org/doi/10.1073/pnas.1804597116
- Wendling et al. (2018) Statistics in Medicine: https://onlinelibrary.wiley.com/doi/10.1002/sim.7820
- Deshpande, Kang, Kokandakar (2023) BCF at ACIC 2022: arXiv:2211.02020
- Caron, Baio & Manolopoulou (2022) JCGS Shrinkage BCF: https://www.tandfonline.com/doi/full/10.1080/10618600.2022.2067549
- Berdahl, Lin, Sales & Sales (2025) BCFLong on TRT NO.MS: arXiv:2508.08418

**XBART / fast variants**:

- He, Yalov & Hahn (2019) XBART AISTATS
- He & Hahn (2021) XBART JCGS
- Krantsevich, He & Hahn (2023) XBCF AISTATS: https://proceedings.mlr.press/v206/krantsevich23a/krantsevich23a.pdf
- Yee, Ghosh & Deshpande (2024) ridgeBART: arXiv:2411.07984
- Petrillo (2024) bartz: arXiv:2410.23244
- Herren et al. (2025) StochTree: arXiv:2512.12051
- Lakshminarayanan, Roy & Teh (2015) PG-BART: arXiv:1502.04622

**Calibration / inference methods**:

- van der Laan, Ulloa, Carone & Luedtke (2023) ICML causal isotonic: arXiv:2302.14011
- Lei & Candès (2021) JRSS-B conformal counterfactuals
- Alaa, Ahmad & van der Schaar (2023) NeurIPS conformal meta-learners: arXiv:2308.14895
- Wager & Athey (2018) JASA GRF: arXiv:1510.04342
- Athey, Tibshirani & Wager (2019) Annals of Statistics GRF: arXiv:1610.01271
- Robins, Mukherjee & Rotnitzky (2020) on nominal CI coverage: arXiv:1904.04276
- "Honest Truth About Causal Trees" (2025): arXiv:2509.11381

**Industry / production sources**:

- Netflix Tech Blog "Causal Inference at Netflix" Round 2: https://netflixtechblog.com/round-2-a-survey-of-causal-inference-applications-at-netflix-fd78328ee0bb
- Uber Engineering "Causal Inference at Uber": https://www.uber.com/blog/causal-inference-at-uber/
- Uber CausalML: https://github.com/uber/causalml
- Lyft Engineering "Causal Forecasting at Lyft Part 2": https://eng.lyft.com/causal-forecasting-at-lyft-part-2-418f1febca5a
- Spotify Research: https://research.atspotify.com/causal-inference
- Spotify Confidence platform: https://confidence.spotify.com/blog/ab-tests-and-rollouts
- Microsoft EconML: https://econml.azurewebsites.net/

## 11. Items for `docs/concepts/bcf-calibration-at-scale.md` next pass

When the next concept-doc pass happens, the following pieces from this
survey should fold in:

1. The three-mechanism framing (function-class bias, MCMC mixing,
   plug-in functional bias) — replaces the binary "Donsker vs mixing"
   framing.
2. The conditional-vs-marginal coverage point — why BCF's posterior
   is the right object for sequential decisions, GRF's CI is the
   wrong shape.
3. The asymmetric Thompson regret framing — overcoverage is safer
   than undercoverage in the calibration step.
4. The taxonomy table from §7 above (calibration approach landscape).
5. The conformal back-stop primitive design (§8) as a public API
   sketch.
6. The cross-channel EIF failure as a documented project finding
   (negative result, mechanism understood).
7. The SBC-budget vs method-coverage tradeoff articulated in §9b.
