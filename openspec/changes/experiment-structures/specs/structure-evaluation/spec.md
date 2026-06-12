# structure-evaluation (delta)

## ADDED Requirements

### Requirement: Structure sweep runs structures over a shared DGP-by-seed grid

The structure sweep SHALL run each configured structure over the same
generator configurations and seed list (structure × DGP scenario × seed),
as a DVC stage driven by `params.yaml`, writing per-replicate records and
a manifest carrying the grid definition under the
`pytyche.structure_sweep` extension namespace. Comparisons are
distributional over seed replicates — adaptive trajectories diverge after
round 1 by construction, and the sweep MUST NOT claim same-realized-data
comparisons.

#### Scenario: shared grid, per-structure records

- **GIVEN** a sweep config with structures `[hybrid, batched_thompson]`,
  two DGP scenarios, and seeds `[0, 1, 2]`
- **WHEN** the sweep stage runs
- **THEN** 12 replicate records exist, each carrying (structure id, DGP
  scenario id, seed) and per-round metrics
- **AND** the manifest's `pytyche.structure_sweep` block records the
  full grid

#### Scenario: DGP axes include the late-emerging split

- **WHEN** the shipped sweep scenario set is inspected
- **THEN** it includes a scenario whose true segmentation only becomes
  detectable after round 2 (the probe for feature-space exploration
  starvation) and a near-tie-trivial vs near-tie-material gap pair

### Requirement: Realized regret vs oracle is computed per replicate

The sweep SHALL compute, per replicate and per round, realized regret
against the truth oracle: the gap between the round's realized value
(each visitor's potential outcome under their REALIZED arm, from sim
truth) and the oracle value (each visitor's potential outcome under
their true best arm). The metric consumes recorded assignments plus
`CalibrationTruth`; it does not modify `evaluate_against_truth`.

#### Scenario: regret is zero under an oracle policy

- **GIVEN** a synthetic round where every visitor was assigned their true
  best arm
- **WHEN** the regret metric is computed
- **THEN** it is exactly 0.0

#### Scenario: regret matches the planted gap

- **GIVEN** a two-segment truth where assigning arm A to segment 2 costs
  exactly Δ per visitor, and a round assigning A everywhere
- **WHEN** the regret metric is computed
- **THEN** it equals Δ × (segment-2 share) within float tolerance

### Requirement: The sweep includes a miscalibration-sensitivity arm

The sweep SHALL support running the same grid with deliberately degraded
calibration (bypassed or perturbed correction), recording the degradation
mode alongside the metrics — the intervals-only calibration artifact does
not correct the win-frequency probabilities Thompson-style allocation
consumes, and the sensitivity of each structure to that gap is a primary
output of this evaluation.

#### Scenario: degradation mode is recorded

- **GIVEN** a sweep run with the miscalibration arm enabled
- **WHEN** replicate records are inspected
- **THEN** each record carries the calibration mode
  (`calibrated` / `uncalibrated` / `perturbed:<spec>`) so downstream
  comparison can condition on it
