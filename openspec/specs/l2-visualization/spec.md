# L2 Visualization

## Purpose

The `pt.viz` static visualization surface: five canonical matplotlib primitives (cells, policy tree, segment intervals, calibration, experiment-evolution GIF) with PEP 562 lazy import semantics and declared optional dependencies.

Tests live under `tests/test_viz/`.

## Requirements

### Requirement: pt.viz namespace exposes five canonical primitives

The `pytyche.viz` submodule SHALL expose the following matplotlib-backed visualization primitives at canonical paths:

- `pt.viz.plot_cells(cells: list[Cell], ax: Axes | None = None) -> Axes`
- `pt.viz.plot_policy_tree(tree_policy: PolicyTreeResult, ax: Axes | None = None) -> Axes`
- `pt.viz.plot_segment_intervals(segments: list[DiscoveredSegment], ax: Axes | None = None) -> Axes`
- `pt.viz.plot_calibration(calibrated_posterior, reference=None, ax: Axes | None = None) -> Axes`
- `pt.viz.experiment_evolution_gif(history: list[Experiment], output_path: str | Path, fps: int = 1) -> Path`

Each primitive SHALL accept an optional `ax` parameter for matplotlib subplot composition. When `ax` is None, the primitive SHALL create a new `matplotlib.figure.Figure` and `matplotlib.axes.Axes`, render into the new axes, and return them.

The `experiment_evolution_gif` primitive SHALL render a multi-round animated GIF to the supplied `output_path` and return the path. Each frame SHALL render the round's cell structure + policy tree (if present) at the supplied frame rate.

The `pt.viz` submodule SHALL be importable as `import pytyche.viz as ptviz` or `from pytyche import viz`. The viz submodule SHALL import matplotlib lazily — callers who do not touch `pt.viz` SHALL NOT incur the matplotlib import cost.

#### Scenario: pt.viz.plot_cells renders without error on a valid cells list
- **GIVEN** a `list[Cell]` with weights summing to 1.0
- **WHEN** `pt.viz.plot_cells(cells)` is called
- **THEN** the return value is a `matplotlib.axes.Axes`
- **AND** the axes contains rendered patches representing the cells (verified by `axes.patches` being non-empty)

#### Scenario: pt.viz.plot_policy_tree renders without error
- **GIVEN** a `PolicyTreeResult`
- **WHEN** `pt.viz.plot_policy_tree(tree_policy)` is called
- **THEN** the return value is a `matplotlib.axes.Axes`
- **AND** the axes contains a rendered annotation artist per tree node (sklearn's `plot_tree` renders nodes as matplotlib `Annotation`s, which are not axes-registered patches)
- **AND** split labels use the extraction-adapter feature names and leaf labels use variant names

#### Scenario: pt.viz.plot_segment_intervals renders forest plot
- **GIVEN** a non-empty `list[DiscoveredSegment]`
- **WHEN** `pt.viz.plot_segment_intervals(segments)` is called
- **THEN** the return value is a `matplotlib.axes.Axes`
- **AND** the axes contains rendered error-bar artists representing the credible intervals

#### Scenario: pt.viz.plot_calibration renders R(p) curve
- **GIVEN** a calibrated posterior + a reference uncalibrated posterior
- **WHEN** `pt.viz.plot_calibration(calibrated_posterior, reference=uncalibrated_posterior)` is called
- **THEN** the return value is a `matplotlib.axes.Axes`
- **AND** two lines are rendered (one for the reference, one for the calibrated curve)

#### Scenario: pt.viz.experiment_evolution_gif produces a GIF file
- **GIVEN** a list of `Experiment` instances with at least 2 rounds
- **WHEN** `pt.viz.experiment_evolution_gif(history, output_path="/tmp/evolution.gif", fps=1)` is called
- **THEN** the return value is a `pathlib.Path` pointing to a file that exists
- **AND** the file is a valid GIF (verified by reading magic bytes)

#### Scenario: ax=None creates new figure
- **GIVEN** any of the four static plotting primitives
- **WHEN** the primitive is called with `ax=None`
- **THEN** a new `matplotlib.figure.Figure` is created and a fresh `Axes` returned

#### Scenario: explicit ax is used directly
- **GIVEN** an existing `matplotlib.axes.Axes` instance
- **WHEN** `pt.viz.plot_cells(cells, ax=existing_ax)` is called
- **THEN** the return value is the same `existing_ax` (no new figure created)
- **AND** the existing axes carries the new cell-bar patches

#### Scenario: pt.viz is lazily imported
- **WHEN** `import pytyche` is executed in a fresh interpreter
- **THEN** `matplotlib` is NOT in `sys.modules` (lazy import deferred until `pt.viz.*` is touched)

#### Scenario: pt.viz exposes the five primitives
- **WHEN** `from pytyche.viz import plot_cells, plot_policy_tree, plot_segment_intervals, plot_calibration, experiment_evolution_gif` is executed
- **THEN** all five names resolve without ImportError

### Requirement: Viz dependencies are declared

The `matplotlib` and `Pillow` packages SHALL be declared as base dependencies in `pyproject.toml` (the GIF writer is `matplotlib.animation.PillowWriter`; matplotlib already depends on Pillow, so this adds no transitive weight — owner decision 2026-06-11 over the imageio alternative). The viz primitives SHALL function on a fresh install of pytyche with no additional packages required beyond the base install.

#### Scenario: matplotlib is a base dependency
- **WHEN** `pyproject.toml` is inspected
- **THEN** `matplotlib` is listed in the `[project] dependencies` array with a version bound (`>= 3.7` or higher)

#### Scenario: Pillow is a base dependency
- **WHEN** `pyproject.toml` is inspected
- **THEN** `Pillow` (`>= 10.0`) is listed in `[project] dependencies`
