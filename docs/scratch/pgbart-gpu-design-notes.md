# PG-BART / PG-BCF on GPU — Design Notes

Captured from a research-agent deep-dive on 2026-05-12. Treat as reference notes for future PG-BCF research direction work, not a settled design. The team's near-term direction is rotation moves in bartz; PG-BCF is a parallel research track.

## Algorithm structure (Lakshminarayanan, Roy & Teh 2015)

### Per-MCMC-step structure (one tree at a time)

PGBART sits inside the standard Bayesian backfitting Gibbs scheme from CGM (Chipman, George & McCulloch 2010). At each MCMC iteration:

1. Sample σ² from its conditional (inverse-gamma).
2. For each tree j = 1..T sequentially:
   - Compute the partial residual `r_j = y − Σ_{k≠j} g(x; T_k, μ_k)`
   - Sample a new tree T_j via the PG kernel against r_j
   - Sample leaf parameters μ_j ~ N(...)

The per-tree backfitting structure is unchanged from CGM. PGBART only replaces the **proposal** in step (b). Lakshminarayanan's framing: "rather than making local changes to individual trees, the PG sampler proposes a complete tree to fit the residual."

### Particles and the parallel-friendly dimension

A "particle" is a (possibly partial) tree being grown top-down. At each PG invocation against r_j there are C particles. **Particle 1 is *clamped* to the existing tree T_j** (this is the conditional-SMC retention that gives PG its invariance property — Andrieu, Doucet, Holenstein 2010). The other C−1 particles are grown from the prior, re-weighted, resampled.

Between resampling events, all C particles are independent — that is the natural batch dimension for **vmap**. Lakshminarayanan/pymc-bart default is **C = 10**.

### Sequential growth: unrollable for fixed-depth heap

Growth proceeds in *stages* (paper's Algorithm 2): at each stage every particle that still has an eligible (unfinished) node pops one node off its frontier set E and either marks it as a leaf or splits it (appending its two children to E). The tree is "expanded in a breadth-wise fashion, each node visited just once" — level-order expansion across particles, not within-particle recursion.

The reference impl uses a `max-stages` hard cap (5000) which "is essentially never hit." **For a fixed-depth heap (e.g., bartz's D ≤ 6 = 63 nodes), the stage loop can absolutely be unrolled.** Total stages bounded by 2^D − 1. Write a fixed-length `lax.scan` over stages with a "still eligible" mask predicating node-expansion.

This is the crucial insight that defuses the standard "particle methods don't vectorize" concern.

### Resampling

Reference paper: particles are resampled at every stage, multinomial, no ESS threshold. Reference code also has systematic resampling and ESS-adaptive option. pymc-bart follows the every-stage multinomial pattern. Clamped first particle passes through unchanged.

Per-stage cost: O(C) for resampling indices, dominated in practice by recomputing weights (leaf sufficient-statistics on the affected partition).

### Theory

Andrieu-Doucet-Holenstein 2010 (general PMCMC), Chopin & Singh 2015 (PG specifically): joint chain is invariant for any finite C ≥ 2; mixing degrades as C shrinks because each PG move only swaps the current trajectory out with non-trivial probability when proposed particles dominate it on weight.

No PGBART-specific consistency theorem in the 2015 paper — only empirical ESS comparisons.

**Path degeneracy at C = 10**: only a handful of distinct ancestor lineages survive once you've expanded a deep tree. Standard remedy: increase C linearly.

### Complexity

Per PG call on one tree: O(2^D) stages worst case. Each stage does, for each of C particles, a sufficient-statistics scan over n_node observations falling in the node being split. Aggregated across the tree: each observation touched ≤ D times total.

**Per tree per MCMC iter: O(C · n · d · K)** where K is candidate-split count (≤ p · cuts).

**Total per iter: O(T · C · n · d · K)**, vs grow/prune O(T · n · d · K). **Same complexity class; constant factor of C.**

Our 24-min pymc-bart measurement at C=10, T=200, n=5000 is consistent with this — a constant-factor blowup due to single-threaded NumPy in a Python host loop.

## GPU acceleration of particle methods (literature)

### Key references

- **Murray, Lee & Jacob (2016)**, "Parallel Resampling in the Particle Filter," JCGS 25(3) — canonical comparison of multinomial / stratified / systematic / Metropolis / rejection resamplers under parallel execution.
- **Murray (2011/2012)**, "GPU Acceleration of the Particle Filter: the Metropolis Resampler," arXiv:1202.6163 — original "skip the prefix sum, use Metropolis MH between particles" idea.
- **Lee, Yau, Giles, Doucet & Holmes (2010)**, JCGS — foundational paper on SMC/PMCMC on GPU.
- **BlackJAX** (Cabezas et al. 2024, arXiv:2402.10797) — JAX SMC primitives with vmap-parallel particles. Has systematic resampling and tempering. Does NOT provide conditional-SMC / particle Gibbs primitives.
- **Hoffman et al.** (arXiv:2503.17405, "Efficiently Vectorized MCMC on Modern Accelerators") — directly relevant: argues `vmap` over MCMC kernels with variable-length while-loops causes catastrophic GPU under-utilization. **Their warning does NOT apply to PG on a fixed-depth heap** because the loop bound is statically known.
- **De-Sequentialized Monte Carlo** (Corenflos et al., JMLR 2022) — parallelizing across the time axis rather than particle axis. Different but illustrative.

### GPU-friendly resampling

- **Systematic / stratified**: requires cumulative-sum (prefix scan) over weights. `jax.lax.cumsum` primitive. Murray-Lee-Jacob: naive GPU systematic is 8-16× CPU; improved versions 15-32×. Scan is the irreducible serial dependency.
- **Metropolis resampler**: pairwise weight ratios only, no collectives. Wins when N is large (~10³+); numerically stable in single precision.
- **Rejection resampler**: similar to Metropolis — no collectives.
- **Multinomial**: easy to vectorize but worst variance.

At C=10 the prefix-sum is trivially fast; systematic resampling is appropriate.

### Actual GPU bottlenecks

1. Collective op (cumulative sum + sort/bsearch) inside resampling — latency-bound.
2. **Particle-path divergence**: each particle's control flow depends on data. Naive vmap leads to warp divergence and synchronization at the longest particle.
3. Memory access patterns during resampling: gather-scatter breaks coalescing. "Megopolis Resampler" (Krzysztoń et al. 2021) and "Uphill Resampling" (Parallel Computing 2023) target this.
4. For PMCMC specifically: conditional retention of the reference trajectory is a serial dependency at each resampling step.

### GPU-accelerated PMCMC for tree models

**No published work specifically.** Closest threads:
- Lakshminarayanan's own reference impl (Python, NumPy, single-threaded).
- Rust ports (`bart-rs`, `rust-pgbart`) — fast but CPU.
- Petrillo's bartz (arXiv:2410.23244): GPU-accelerated BART but grow/prune only. The paper explicitly says "Future work could explore other proposals."
- pymc-bart's PGBART runs on PyTensor with no documented GPU path for the sampler itself.

**PG-on-trees on GPU is a wide-open implementation gap, not just for BCF.**

## GPU-vectorized PGBART design

### Architecture recommendation

If implementing:

- **Outer MCMC iterations loop**: serial `lax.fori_loop` (host-side).
- **Tree axis (j = 1..T)**: serial scan, exactly as bartz does today. PGBART doesn't change this — backfitting requires the residual current.
- **Inner stage loop (1..max_stages)**: serial `lax.scan` of fixed length 2^D − 1. The Hoffman et al. variable-length-loop warning does NOT apply here because the bound is statically known.
- **Across C particles**: **vmap**. The new parallel axis. Per stage: each particle proposes split-or-stop, recomputes weight increment, all under vmap with masking for terminated particles.
- **Across observations within a particle**: bartz's existing fused scatter-add over `(n, num_trees, tree_size)` heap layout. Lift to the particle dimension.
- **Resampling**: after each stage, systematic or Metropolis across C particles. At C=10, systematic with prefix-sum is fast.

### Does PGBART break bartz's `(num_trees, tree_size)` scan?

**No, it extends it.** Natural layout becomes `(num_particles, num_trees, tree_size)`. Tree-axis scan stays serial (backfitting); particle axis is the new vmap axis, active only during PG inner loop for current tree j. Outside the PG inner loop the particle axis collapses to one selected tree. Existing fixed heap layout preserved.

### Realistic throughput

Two framings:

**Per-iteration**: PGBART does C× the work of grow/prune per tree update. With C=10 and ideal vectorization, you absorb that work into roughly the *same* wall-clock as grow/prune (modulo resampling overhead and worse occupancy from masked-out particles). At large n where bartz already saturates the GPU on per-tree leaf reductions, expect **~2–5× per-iter slowdown**, not 10×, because particle axis fills otherwise-idle SMs.

**Per ESS**: original paper reported ~5× ESS/s improvement on benchmarks with deeper trees. If bartz-grow/prune already has good ESS at D=6, per-ESS payoff is smaller. Payoff grows with D and with posterior difficulty.

## PG-BCF specifically

### Structural differences from vanilla PGBART

1. **Coupled proposals**: BCF's two forests share observations and are linked through `y = μ(x) + b(z) · τ(x) + ε`. PG proposal for τ-forest sees a residual depending on current μ-forest and vice versa, exactly as standard BCF Gibbs. **No new structural obstacle — just two interleaved PG steps inside backfitting. Genuinely straightforward.**

2. **Basis-coded treatment effect**: bartz/BCF use sign-coded basis `b(z) ∈ {b₀, b₁}` for the τ-forest. The PG marginal-likelihood computation in each leaf uses sufficient statistics of `r_τ · b(z)` rather than `r`. The leaf marginal-likelihood ratio formula needs adaptation — **one-line change** in the conjugate normal-normal derivation.

3. **τ-forest regularization**: BCF puts stronger prior on τ (smaller leaf variance, shallower trees). PG with C=10 on a shallow-prior forest is *more* favored than on a deep flexible forest — particle filters most useful when the prior allows deep trees and grow/prune struggles. **Intuition: μ-forest benefits more from PG than τ-forest** where grow/prune is probably fine. Worth measuring.

4. **Identifiability and confounding**: PG proposing "complete new τ trees" may improve mixing across the bias/heterogeneity decomposition BCF is designed to handle. Does fast tree-level mixing in τ help with regularization-induced confounding (RIC) Hahn-Murray-Carvalho identified? **Unknown — interesting open question.**

### PGBART empirical coverage in literature

The literature on this is thin and patchy:
- **Lakshminarayanan 2015 reports ESS/s and RMSE — NOT coverage.** Paper itself does not establish PGBART's coverage properties.
- pymc-bart does not publish SBC or coverage diagnostics for its PGBART implementation.
- No systematic large-n PGBART coverage benchmark anywhere in published literature.
- pymc-bart's `batch = 0.1` modification (updates 10% of trees per step) is documented as a computational shortcut, not a posterior-correctness claim. **pymc-bart's PGBART may not be algorithmically identical to Lakshminarayanan's.** Pytyche team confirmed empirically: batch=0.1 vs batch=1.0 gives similar widths (2.16 vs 2.06), so artifact is minor.

## Honest assessment

### Intellectual case for PG-BCF
- **Implementation gap real**: no GPU PG-trees, no PG-BCF anywhere in published literature. Methodological novelty.
- **Algorithmic fit to GPU genuine**: structure (C particles × T trees × n obs) maps cleanly. Fixed-depth heap defuses variable-loop-length problem.
- **Methodological hook for BCF**: τ-forest's shape determines which subgroups get heterogeneous effects. Grow/prune is empirically sticky in topology. PG breaking that stickiness is testable.

### Honest risks
- **Path degeneracy at C=10 for deep trees**: standard PG criticism. Original paper papered over with ESS/s; on coverage diagnostics might bite harder. Higher C linear cost on GPU.
- **PG over-coverage plausible**: the 5× wider posteriors could be genuine over-dispersion, not just under-coverage of grow/prune. SBC settles this.
- **Perturb-CV/rotation gives ~80% of mixing benefit at ~20% complexity**: Pratola 2016 designed perturb/rotation specifically for grow/prune's topology-stickiness. They fit cleanly into bartz's existing per-tree kernel (no particle axis needed) and have a published coverage track record. **Dominant strategy: ship perturb-CV/rotation first; decide on PG-BCF after.**

### Complexity-class assessment
PG-BCF is **same complexity class** as bartz grow/prune today. O(T·n·d·K) → O(2·T·C·n·d·K). Same exponents in n, T, d, K — just a constant factor 2C that GPU parallelism over the particle axis can mostly hide.

### Publishable methods contribution
The contribution is more about *the empirical study* than the implementation itself: **"Does PG-style complete-tree proposal close the coverage gap on hurdle BCF posteriors that grow/prune leaves open?"** with SBC as the answer. Coupling with the team's topology-diagnostic capability gives a natural paper structure.

## Key open questions

- *Is the team's 5× wider posterior on PG vs grow/prune under-coverage by grow/prune or over-dispersion by PG?* SBC on a non-Friedman DGP would settle this.
- *Path degeneracy at C=10 with deep BCF trees*: empirically, how many distinct ancestor lineages survive a full stage loop on a D=6 heap?
- *Does PG help τ-forest mixing more than μ-forest mixing in BCF?* Untested anywhere.
- *Does pymc-bart's "batch = 10% of trees" modification destroy invariance of the PG-Gibbs sampler?* Plausibly yes. Empirically: batch=1.0 vs 0.1 gives only ~5% width difference, so artifact is minor for our use.
- *Metropolis resampler vs systematic at C=10*: prefix-sum trivially fast at this C; stick with systematic.
- *Where is the empirical break-even between grow/prune+perturb-CV+rotation and PG?* Likely shows up only on harder DGPs (deep interaction structure, low SNR).

## References

- Lakshminarayanan, Roy, Teh (2015). *Particle Gibbs for Bayesian Additive Regression Trees*. AISTATS, PMLR 38, 553-561. arXiv:1502.04622. https://proceedings.mlr.press/v38/lakshminarayanan15.html
- Lakshminarayanan, Roy, Teh (2013). *Top-Down Particle Filtering for Bayesian Decision Trees*. ICML, PMLR 28. https://proceedings.mlr.press/v28/lakshminarayanan13.html
- Reference implementation: https://github.com/balajiln/pgbart
- Andrieu, Doucet, Holenstein (2010). *Particle Markov chain Monte Carlo methods*. JRSS-B 72(3).
- Chopin, Singh (2015). *On Particle Gibbs Sampling*. Bernoulli 21(3). arXiv:1304.1887
- Chipman, George, McCulloch (2010). *BART: Bayesian Additive Regression Trees*. AOAS 4(1).
- Pratola (2016). *Efficient Metropolis-Hastings Proposal Mechanisms for Bayesian Regression Tree Models*. Bayesian Analysis 11(3), 885-911.
- Hahn, Murray, Carvalho (2020). *Bayesian Regression Tree Models for Causal Inference: Regularization, Confounding, and Heterogeneous Effects (with discussion)*. Bayesian Analysis 15(3). arXiv:1706.09523
- Murray (2012). *GPU Acceleration of the Particle Filter: the Metropolis Resampler*. arXiv:1202.6163
- Murray, Lee, Jacob (2016). *Parallel Resampling in the Particle Filter*. JCGS 25(3), 789-805. arXiv:1301.4019
- Lee, Yau, Giles, Doucet, Holmes (2010). *On the utility of graphics cards to perform massively parallel simulation of advanced Monte Carlo methods*. JCGS.
- Corenflos, Chopin, Särkkä (2022). *De-Sequentialized Monte Carlo: A Parallel-in-Time Particle Smoother*. JMLR 23.
- Cabezas et al. (2024). *BlackJAX: Composable Bayesian Inference in JAX*. arXiv:2402.10797
- Hoffman et al. (2025). *Efficiently Vectorized MCMC on Modern Accelerators*. arXiv:2503.17405
- Petrillo (2024). *Very Fast Bayesian Additive Regression Trees on GPU* (bartz). arXiv:2410.23244
- Quiroga, Garay, Alonso, Loyola, Martin (2022). *Bayesian Additive Regression Trees for Probabilistic Programming* (pymc-bart). arXiv:2206.03619
- Krzysztoń et al. (2021). *The Megopolis Resampler: Memory Coalesced Resampling on GPUs*. Signal Processing.
- He, Yalov, Hahn (2019). *Accelerated Bayesian Additive Regression Trees / XBART*. arXiv:2002.03375
