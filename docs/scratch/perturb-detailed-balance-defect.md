# Perturb detailed-balance defect (OpenBT `brt::pertcv`, faithfully ported)

**Date:** 2026-05-16
**Status:** KNOWN ISSUE — logged, follow-up fix planned. NOT a bartz porting bug.
**Affects:** `bartz/mcmcstep/_step.py` `step_perturb` / `_perturb_one_tree`
(plain cutpoint-perturbation move, Pratola 2016 §3).

## Summary

OpenBT's plain-perturb Metropolis–Hastings move (`brt::pertcv`,
`brtmoves.cpp:211-300`) **violates detailed balance at the proposal-window
edges**. bartz's `step_perturb` is a faithful line-for-line port and
therefore replicates the defect. The plain-perturb chain does **not**
converge to the exact cutpoint posterior `p(c) ∝ exp(lml(c))`; its
stationary law is slightly biased toward low cutpoints.

This is a defect in Pratola's *reference implementation*, not a
bartz/pytyche regression. It is logged here, marked `xfail` in the bartz
test suite, and scheduled for a follow-up correction.

## Mechanism

The proposal draws a new cutpoint uniformly from a window around the
current cutpoint `oldc`:

```
half = pertalpha * (U - L + 1) / 2          # pertalpha = OpenBT's alpha
ai   = max(floor(oldc - half), L)
bi   = min(floor(oldc + half), U)
propc ~ Uniform{ai, ..., bi}
```

For non-integer `half`, `floor(oldc - half) = oldc - ceil(half)` and
`floor(oldc + half) = oldc + floor(half)`, so the window
`[oldc - ceil(half), oldc + floor(half)]` is **asymmetric** — it reaches
one cutpoint further left than right.

The MH ratio uses window **sizes** only:

```
alpha1 = (bi - ai + 1) / (oldbi - oldai + 1) = fwd_w / rev_w
alpha  = min(1, alpha1 * exp(lmnew - lmold))
```

where `[oldai, oldbi]` is the window recomputed around `propc`. **OpenBT
never checks that `oldc` actually lies inside `[oldai, oldbi]`.**

Take the leftmost proposal `propc = floor(oldc - half) = oldc - ceil(half)`.
Its reverse window has upper bound `floor(propc + half)`, which can equal
`oldc - 1 < oldc`. Then `oldc ∉ [oldai, oldbi]`: the reverse proposal
density `g(oldc | propc) = 0`, so the move is **non-reversible** and a
correct MH must reject it with probability 1. OpenBT (and the bartz port)
instead accept it with finite probability `min(1, (fwd_w/rev_w)·exp(Δ))`.

Same failure at the support boundary: from `oldc = U`, proposals to low
`propc` are non-reversible (you cannot propose `U` back from them), so the
chain bleeds out of the boundary cutpoint too easily.

## Observed effect

`tests/test_step_nonlocal.py::TestStepPerturbDetailedBalance` — a
perturb-only chain on a single-internal-node tree, exact posterior
enumerable as `p(c) ∝ exp(lml(c))` over `c ∈ [1, 11]`:

```
exact:     [.064 .094 .052 .054 .047 .084 .071 .082 .067 .101 .285]
empirical: [.119 .138 .083 .072 .062 .090 .068 .064 .051 .068 .185]
TV(empirical, exact) = 0.171   (threshold 0.07)
```

The chain over-weights low cutpoints (c=1,2) and under-weights the
boundary (c=11) — exactly the signature of the non-reversible leftward
proposals.

## Why we are NOT fixing it now

The current goal is to **reproduce / confirm OpenBT's posterior-narrowing
result** on the Pratola Friedman benchmark. OpenBT's published calibration
numbers were produced by exactly this (defective) sampler, so a faithful
port must replicate it. The defect is *not* the cause of the remaining
bartz↔OpenBT cov90 gap — OpenBT has it too. The likely gap driver is the
adaptive tuning of `pertalpha` (OpenBT `brt::adapt`), which the faithful
port still needs.

The test is left **failing on purpose**, marked `xfail(strict=True)`. It
asserts the *correct* property; it will `xpass` (loudly) the moment the
perturb MH is corrected, prompting removal of the marker. We deliberately
do **not** re-point the test at OpenBT's defective stationary distribution
— a test should not encode that a known bug is expected behavior.

## The fix (deferred)

Either is a correct MH and both pass the detailed-balance test:

1. **Reverse-window membership check** — reject when
   `oldc ∉ [oldai, oldbi]`. Keeps OpenBT's floor window.
2. **Symmetric integer window** `[oldc - floor(half), oldc + floor(half)]`
   — reversibility automatic; clamping to `[L, U]` is then correctly
   handled by the size ratio. This is also the correct discretization of
   Pratola §3's symmetric real interval `[c ± α(b−a)/2]`.

To be decided when the follow-up round is scheduled. A corrected perturb
is what the pytyche library should ultimately ship ("one correct path");
the faithful-OpenBT port exists for the replication study.
