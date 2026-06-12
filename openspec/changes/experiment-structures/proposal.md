# Proposal: experiment structures

## Why

The v0.2 engine hardcodes one experiment structure — the
Control/Explore/Optimized triple with Thompson allocation inside the
Optimized cell — but that structure is one point on a spectrum of equally
valid designs the same statistical machinery already supports (owner ruling
2026-06-12, recorded with the full design discussion in
`docs/scratch/allocation-policy-design-notes-2026-06-12.md`). The shipped
hybrid is also a historical blend: the cell layout predates the Thompson
swap-in, leaving redundancies (two exploration mechanisms, two floor
mechanisms) and structure-coupled machinery that silently breaks under any
other layout. Operators should choose the structure that fits their risk
posture — single-cell continuous batched Thompson, the hybrid, or
deterministic policies with challenger cells — and the library's next
evaluation step is running these structures side by side over the same
DGP/seed sweep to ground defaults and guidance in evidence.

## What Changes

- **`ExperimentStructure` strategy surface**: a protocol (mirroring the
  `GraduationRule` precedent) owning cold-start cells, per-round cells, and
  treatment-dropping semantics. `pt.sequential_experiment(structure=...)`
  accepts it; the engine keeps fit / analyze / graduation / scheduling.
  Shipped implementations:
  - `HybridCells(min_control_weight, min_explore_weight)` — today's triple,
    remains the default; the existing top-level kwargs forward to it
    (no behavior change for existing callers).
  - `BatchedThompson(floor, initial_allocation)` — single-cell continuous
    batched Thompson; round 1 informed by prior beliefs; the ε-floor becomes
    the load-bearing identification/drift guarantee.
  - `EvorGatedCells(...)` — deterministic argmax delivery gated on the
    value of information: a segment's traffic converts from exploration
    to argmax delivery only when its per-leaf EVOR (leader vs runner-up
    EVSI) stays below tolerance over sustained rounds; high-EVOR segments
    get a runner-up challenger cell. Exploration opens on EVOR
    immediately; only sustained low EVOR closes it (the open/close
    asymmetry — see the calibration decision trace,
    `docs/scratch/calibration-decision-trace-2026-06-12.md`).
- **Per-leaf value-of-information primitive**: `pt.segment_evor(posterior,
  segments, n_next)` — the closed-form preposterior EVSI already shipped
  for (treatment, segment) decisions, computed per segment for the
  leader-vs-runner-up question. The principled currency for delivery
  growth, challenger spawning, and (future) dropping decisions.
- **Calibration-sensitive structures escalate the uncalibrated warning**:
  structures whose allocation consumes draw-level probability functionals
  (P(best), EVOR) declare it; running them with `calibration=None` emits a
  warning naming the structure and the uncorrected functional rather than
  the generic interval-coverage warning. (Why this matters: intervals are
  calibrated today, the functionals these structures act on are not —
  trace in the scratch note above.)
- **The five seams** (each independently mergeable, all recorded in the
  design note + ledger):
  1. `compute_cell_observations` drops its hardcoded `'control'` cell-id
     requirement — the lift reference becomes control-ARM membership across
     cells, so structures without a control cell produce observations.
  2. `recommend()` delegates cell construction (and the cell-narrating prose
     fragments) to the structure.
  3. Treatment dropping moves into the structure protocol (the current
     `optimized*`-prefix allocation-map scan silently no-ops for any other
     layout).
  4. New trivial `FixedAllocationPolicy` (weights over arms, no tree) — the
     prior-informed round-1 carrier.
  5. `fit_policy_tree` exposes its baked-in allocation floor
     (`epsilon=0.02`) so single-cell structures can set the dial that is
     load-bearing for them.
- **Structure evaluation sweep**: structure × DGP × seed grid over the
  sim-mode loop (same generator configs and seeds; trajectories diverge by
  construction, so comparison is distributional over replicates). Metrics:
  realized regret vs the truth oracle (new, small — built on
  `CellObservations` + sim truth), rounds-to-graduation, wrong-lock-in rate,
  and miscalibration sensitivity (the intervals-only calibration artifact
  does not correct the win-frequency probabilities Thompson consumes —
  pure-Thompson structures lean hardest on exactly that). Runs as a DVC
  stage per the experiment-tracking pattern, manifest extension under the
  reserved `pytyche.<capability>` namespace.
- **Docs as executable drafts** (the doc-driven flow this change pilots):
  the new tutorial is DRAFTED at design stage as a runnable notebook and
  enters the dev-channel docs build (per `dev-main-publishing-split`) the
  moment the surface imports — must-pass from then on, publish-flipped at
  ship. See Documentation Impact.

## Capabilities

### New Capabilities

- `experiment-structures`: the `ExperimentStructure` protocol, the shipped
  structures (`HybridCells` default, `BatchedThompson`, `EvorGatedCells`),
  structure-owned treatment dropping, `FixedAllocationPolicy`, the
  calibration-sensitivity warning escalation, and the
  structure-independence guarantees (graduation, viz, propensity recording,
  cell observations work for any conforming structure).
- `structure-evaluation`: the side-by-side sweep — grid definition, the
  realized-regret-vs-oracle metric, miscalibration-sensitivity runs, DVC
  stage + manifest extension.

### Modified Capabilities

<!-- These four are deltas against specs that land when
sequential-experiment-api archives (this change is sequenced after it);
l2-analysis-primitives and bcf-public-api are already standing. -->

- `sequential-experiment-loop`: constructor gains `structure=`; cold-start
  and per-round cell construction delegate to the structure.
- `experiment-recommendation`: `recommend()` no longer owns the cell triple
  or the dropping rule; prose templates become structure-supplied.
- `experiment-cells`: observation computation keyed by control-arm
  membership, not cell id; `FixedAllocationPolicy` joins the policy set.
- `l2-analysis-primitives`: `fit_policy_tree` allocation-floor parameter;
  ADDED `segment_evor` per-leaf top-2 EVSI primitive (sibling of
  `recommendation_summary`'s experiment-level EVOR).
  (No `bcf-public-api` delta: its analysis-methods requirement defers
  signatures to `l2-analysis-primitives`, so the change flows through;
  the signature-snapshot tests update with the new kwarg.)

## Impact

- `src/pytyche/experiment/`: `sequential.py` (constructor surface),
  `recommendation.py` (seams 2–3), `experiment.py` (seam 1), `cells.py`
  (seam 4). `src/pytyche/analysis/_policy_tree.py` (seam 5).
- Public API additions: `ExperimentStructure`, `HybridCells`,
  `BatchedThompson`, `FixedAllocationPolicy` (curated surface →
  `docs/reference/public.rst` + coverage baseline).
- `scripts/` + `dvc.yaml` + `params.yaml`: the structure sweep stage.
- Viz, graduation rules, sim adapter: consumed as-is (duck-typed over
  cells; structure-independent) — bridge tests pin that claim.
- Back-compat: default behavior identical (`HybridCells` at today's
  defaults); `min_control_weight` / `min_explore_weight` kwargs preserved.
- Sequencing: after `sequential-experiment-api` archives (its specs are the
  delta bases) and after `dev-main-publishing-split` (the draft-notebook
  execution channel). GPU fingerprint cadence: name-surface/wiring seams
  can't move numerics; the sweep is new computation, not changed numerics.

## Documentation Impact

<!-- This change pilots the executable-draft lifecycle from
dev-main-publishing-split: "create-as-draft" docs are runnable notebooks
written at design stage, executing (must-pass) on the dev docs channel from
the first importable seam, publish-flipped when the change ships. -->

- docs/tutorials/batched-thompson-experiment.md: create-as-draft — the
  forcing-function artifact for this change's API: same generator + seed as
  the canonical hybrid tutorial, run as `BatchedThompson`, closing with the
  two evolution GIFs side by side. (Drafted 2026-06-12.)
- docs/how-to/custom-experiment-structures.md: create-as-draft — the
  power-user path: the protocol, an EVOR-gated worked example (variant of
  `EvorGatedCells`), sim-validation-then-real-delivery round trip, the
  open/close calibration asymmetry. (Drafted 2026-06-12.)
- docs/tutorials/injecting-your-own-treatment-hypotheses.md: update — the
  placeholder fills in with the custom-cells path (`advance(cells=...)`,
  custom structures), which this change makes first-class.
- docs/concepts/experiment-structure.md: update — the flagged
  forward-looking section converts to shipped "supported structures"
  documentation; the structure-choice guidance gains the sweep's findings.
- docs/concepts/sequential-targeting.md: update — allocation section notes
  which statements are structure-dependent vs loop-invariant.
- docs/reference/public.rst: update — new public symbols
  (`ExperimentStructure`, `HybridCells`, `BatchedThompson`,
  `FixedAllocationPolicy`); coverage baseline bumped in the same MR.
- docs/tutorials/first-adaptive-experiment.md: update — cross-link to the
  sibling tutorial only; remains the canonical hybrid path.
- docs/how-to/advanced-experimental-design.md: update — the placeholder's
  "cell-weight strategy" topic becomes real content under structures.
