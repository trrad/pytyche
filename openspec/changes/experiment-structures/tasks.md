# Tasks: experiment structures

Sequenced after `sequential-experiment-api` archived (done 2026-06-12 —
bases are standing) and after `dev-main-publishing-split` Phase 3 (the
draft-doc channel; the drafts ride the conf.py exclude stopgap until
then). Seams (groups 2–7) are independently mergeable; each leaves the
default path green.

## 1. Setup + the forcing-function drafts

- [ ] 1.1 Review/amend the Sketch-state drafts (written 2026-06-12):
      `docs/tutorials/batched-thompson-experiment.md` (L1 path, same
      generator + seed as the canonical hybrid tutorial, side-by-side
      evolution GIFs) and `docs/how-to/custom-experiment-structures.md`
      (protocol + EVOR-gated worked example + sim-validate-then-ship
      round trip). Keep them tracking any design/spec amendments from
      review. (docs/tutorials/batched-thompson-experiment.md,
      docs/how-to/custom-experiment-structures.md, docs/conf.py)
- [ ] 1.2 Owner review checkpoint on the drafts — the usage shape
      (constructors, structure params, `segment_evor`, what each round
      shows) is approved or amended before implementation locks it in.
      Design/spec deltas absorb any amendments.

## 2. Seam: cell observations reference control by arm — Tests

- [ ] 2.1 Pooled control-arm reference tests — single-cell round
      computes observations (no `'control'` cell anywhere); zero
      realized control-arm members raises naming the reference; hybrid
      round's reference equals control cell + other cells'
      control-assigned members (content-sharp: planted assignments,
      exact expected reference set); Control cell's self-lift ≈ 0
      against the pooled reference. (tests/test_experiment/test_cells.py)

## 3. Seam: cell observations — Implementation

- [ ] 3.1 `compute_cell_observations` pools the control-arm reference —
      reference = realized control-arm members across cells; drop the
      `'control'` cell-id requirement; raise on empty reference.
      (src/pytyche/experiment/experiment.py)

## 4. Seam: FixedAllocationPolicy — Tests

- [ ] 4.1 Policy behavior tests — assignment shares match weights within
      sampling tolerance; recorded propensities equal the weights
      exactly; weight-sum and unknown-arm validation errors; describe()
      renders the weights. (tests/test_experiment/test_cells.py)

## 5. Seam: FixedAllocationPolicy — Implementation

- [ ] 5.1 `FixedAllocationPolicy` joins the policy set — fixed-weight
      sampling via the cell RNG path, validation per spec, public
      export + public.rst + coverage baseline.
      (src/pytyche/experiment/cells.py, src/pytyche/__init__.py,
      docs/reference/public.rst)

## 6. Seam: fit_policy_tree allocation floor — Tests

- [ ] 6.1 `allocation_epsilon` tests — default 0.02 unchanged
      (allocation_map identical to pre-change on a seeded posterior);
      0.10 floors every leaf at 0.10/K; 0.0 returns raw win
      frequencies; signature-snapshot test updated.
      (tests/test_analysis/test_policy_tree.py)

## 7. Seam: fit_policy_tree allocation floor — Implementation

- [ ] 7.1 Expose `_ALLOCATION_EPSILON` as `allocation_epsilon=0.02` on
      `fit_policy_tree` (impl + the three method docstrings); extract
      the iterative ε/K clip as the shared helper structures reuse
      (D3). (src/pytyche/analysis/_policy_tree.py,
      src/pytyche/bcf/config.py)

## 8. Structure surface — Tests

- [ ] 8.1 Protocol + constructor tests — `structure=` accepted;
      `structure=None` builds HybridCells from legacy kwargs; structure
      plus non-default legacy kwarg raises naming both; structure-built
      cells validated (bad weight sum fails the round atomically).
      (tests/test_experiment/test_sequential.py)
- [ ] 8.2 HybridCells behavior-identity bridge — seeded K=3 e2e:
      cells_shipped / plan cells / dropped_treatments identical to
      pre-change engine output, round by round. The rollback guarantee.
      (tests/test_experiment/test_structures.py)
- [ ] 8.3 Structure-owned dropping tests — structure's
      dropped_treatments drives the plan; control excluded from
      droppable before the structure is asked; HybridCells reproduces
      the sustained-below-epsilon rule on planted histories.
      (tests/test_experiment/test_structures.py)
- [ ] 8.4 Calibration-sensitivity warning tests — sensitive structure +
      `calibration=None` warns once naming the structure and the
      uncorrected functional; default structure keeps the generic text
      verbatim; warning category/stacklevel unchanged (rendered-output
      discipline). (tests/test_experiment/test_sequential.py)

## 9. Structure surface — Implementation

- [ ] 9.1 `ExperimentStructure` protocol + `HybridCells` — protocol in
      experiment/, HybridCells carrying today's recommend() cell logic
      + cold start + dropping verbatim; engine delegation in
      `recommend()` and the cold-start path; legacy-kwarg forwarding +
      conflict raise; `calibration_sensitive` attribute read (D10) and
      the escalated warning text; public exports + public.rst +
      coverage baseline. (src/pytyche/experiment/recommendation.py,
      src/pytyche/experiment/sequential.py, src/pytyche/__init__.py)
- [ ] 9.2 Prose delegation — structures supply cell-narration fragments;
      decision/confidence prose stays engine-owned; HybridCells emits
      today's templates verbatim (covered by 8.2's identity bridge at
      the prose level too). (src/pytyche/experiment/recommendation.py)

## 10. BatchedThompson — Tests

- [ ] 10.1 Structure unit tests — single 'thompson' cell at weight 1.0
      with TreePolicy floored at floor/K (map rebuilt from
      arm_best_probabilities + the shared clip helper); cold start
      fixed-allocation (uniform when None; validated weights
      otherwise); dropping = sustained-below-floor on its own
      allocation map (content-sharp planted histories; pin the
      threshold semantics per the design's open question).
      (tests/test_experiment/test_structures.py)
- [ ] 10.2 E2E single-cell loop (statistical tier) — seeded K=3 sim run
      to completion: observations/plan/graduation per round, viz bridge
      (plot_cells + evolution gif on the single-cell history), realized
      propensities recorded. Closes the spec's no-control-cell scenario.
      (tests/test_experiment/test_simulate_e2e.py)

## 11. BatchedThompson — Implementation

- [ ] 11.1 `BatchedThompson` structure — per D3; public export +
      public.rst + coverage baseline.
      (src/pytyche/experiment/structures.py or cells.py per 9.1 layout)
- [ ] 11.2 Fence-flip the batched-thompson tutorial — `{code-cell}`
      conversion; it now executes must-pass on every dev-channel docs
      build. Real fit budget per the executed-tutorial conventions
      (sizing pass on the dev GPU; record wall-clock).
      (docs/tutorials/batched-thompson-experiment.md)

## 12. segment_evor — Tests

- [ ] 12.1 Primitive tests — near-tie-negligible-margin prices ≈ 0 vs
      wide-uncertain-margin prices high (content-sharp planted
      posteriors via builders); keys = segment ids, values ≥ 0; scalar
      and per-segment `n_next`; single-arm segment → 0.0; raises on
      missing observed and zero-member rules; consistency check against
      `recommendation_summary`'s EVOR on a two-arm segment (same
      closed form, same answer). (tests/test_analysis/test_evor.py)

## 13. segment_evor — Implementation

- [ ] 13.1 `segment_evor` on the analysis surface — built on
      `contrast_samples` + `segment_member_mask`; method on the three
      result types per the l2 delta; public export + public.rst +
      coverage baseline + signature snapshots.
      (src/pytyche/analysis/, src/pytyche/bcf/config.py,
      src/pytyche/__init__.py, docs/reference/public.rst)

## 14. EvorGatedCells — Tests

- [ ] 14.1 Structure unit tests — delivery weight = discretionary ×
      resolved share (planted EVOR histories); single low-EVOR round
      does NOT convert (`sustained_rounds=2`); challenger spawns the
      same round a segment is unresolved, routing runner-up there and
      leader elsewhere; current-tree-rules-against-past-posteriors
      evaluation (no leaf-id matching across rounds);
      `evor_tolerance` keyword-required.
      (tests/test_experiment/test_structures.py)
- [ ] 14.2 E2E EVOR-gated loop (statistical tier) — seeded K=3 sim run:
      delivery weight grows monotonically-or-flat across rounds as
      segments resolve; the allocation GIF renders the growth; warning
      escalation fires uncalibrated.
      (tests/test_experiment/test_simulate_e2e.py)

## 15. EvorGatedCells — Implementation

- [ ] 15.1 `EvorGatedCells` structure — per D9 (growth gate, challenger,
      open/close asymmetry, sustained evaluation); public export +
      public.rst + coverage baseline.
      (src/pytyche/experiment/structures.py)
- [ ] 15.2 How-to draft fence-flip — `{code-cell}` conversion of
      custom-experiment-structures.md once `segment_evor` + the
      structure surface import (CPU-sized validation loop; record
      wall-clock). (docs/how-to/custom-experiment-structures.md)

## 16. Structure sweep — Tests

- [ ] 16.1 Regret-vs-oracle metric tests — zero under an oracle
      assignment; equals the planted gap × share on a two-segment
      truth; per-round series shape. (tests/test_experiment/ or
      tests/test_calibrate/ per metric placement)
- [ ] 16.2 Sweep record/manifest tests — grid cross-product of
      (structure, scenario, seed) records covering all THREE shipped
      structures; calibration-mode field present; manifest
      `pytyche.structure_sweep` block schema.
      (tests for scripts/structure_sweep.py)
- [ ] 16.3 Comparison-viz tests — `plot_regret_curves` (replicate band
      per structure) and `plot_stability_trajectories` accept both
      sweep records and a single experiment history; render without
      error on planted inputs. (tests/test_viz/)

## 17. Structure sweep — Implementation

- [ ] 17.1 Metric + sweep runner + DVC stage + comparison viz —
      scripts/structure_sweep.py, dvc.yaml stage, params.yaml grid
      (HybridCells / BatchedThompson / EvorGatedCells × scenarios incl.
      late-emerging-split and near-tie gap-pair; miscalibration arm
      covering the two calibration-sensitive structures); viz
      primitives per D6; CPU-loop sizing for breadth + one GPU
      spot-check config. (scripts/, dvc.yaml, params.yaml,
      src/pytyche/viz/)
- [ ] 17.2 Pilot sweep + findings — run the grid at pilot size; record
      the comparison (regret curves / rounds-to-graduation /
      wrong-lock-in / miscalibration sensitivity by structure) in a
      scratch results doc; grounds `evor_tolerance` guidance and
      structure-choice docs; feeds defaults-and-guidance, not whether
      structures exist. (docs/scratch/structure-sweep-pilot-<date>.md)

## 18. Docs (per Documentation Impact)

- [ ] 18.1 Publish-flip the two drafts — off the exclusion list, into
      the tutorials/how-to toctrees; cross-link from
      first-adaptive-experiment.
- [ ] 18.2 experiment-structure.md — forward-looking section converts to
      shipped "supported structures" + structure-choice guidance from
      17.2's findings (including the calibration-trust-spectrum
      argument from the calibration decision trace);
      sequential-targeting.md structure-dependence notes;
      injecting-your-own-treatment-hypotheses placeholder fills in with
      the custom-cells/custom-structure path;
      advanced-experimental-design cell-weight-strategy section;
      statistical-honesty.md gains the intervals-vs-functionals
      distinction.
- [ ] 18.3 Reference surface — autosummary entries via public.rst (done
      incrementally in 5.1/9.1/11.1/13.1/15.1); confirm coverage
      baseline reflects the final symbol set.

## 19. Verification

- [ ] 19.1 Full gates — fast + statistical tiers, docs suite, dev-channel
      docs build green (both drafts executing), pyright/ruff,
      `openspec validate experiment-structures`. GPU fingerprint: state
      the wiring/name-surface case per the cadence rule (bridge tests
      carry the guarantee; segment_evor and the sweep are new
      computation, not changed numerics).
- [ ] 19.2 Behavior-identity final check — 8.2 bridge green on the final
      tree; CellObservation reference change (the one deliberate
      numerical delta) called out in the sync notes.
