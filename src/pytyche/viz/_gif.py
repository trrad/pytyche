"""Round-by-round experiment evolution GIF."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

from pytyche.viz._cells import plot_cells
from pytyche.viz._policy_tree import plot_policy_tree


def experiment_evolution_gif(
    history: Sequence[Any],
    output_path: str | Path,
    fps: int = 1,
) -> Path:
    """Render the round-by-round experiment evolution to an animated GIF.

    Each frame shows the round's cell allocation, plus the round's policy
    tree when one was fit.

    Args:
        history: Per-round experiment snapshots — the shipped L1
            ``Experiment`` shape, consumed duck-typed: ``cells_shipped``
            (the cell list ``plot_cells`` accepts) and
            ``next_recommendation`` carrying the round's fitted ``tree``
            (``None`` on a plan with no fit, e.g. real-data cold starts).
        output_path: Destination ``.gif`` path.
        fps: Frames (rounds) per second.

    Returns:
        ``output_path`` as a :class:`~pathlib.Path`.

    Raises:
        ValueError: When *history* is empty.
    """
    if not history:
        raise ValueError("history is empty — no rounds to render.")
    path = Path(output_path)
    fig = plt.figure(figsize=(12, 5))
    writer = PillowWriter(fps=fps)
    try:
        with writer.saving(fig, str(path), dpi=100):
            for i, round_snapshot in enumerate(history):
                fig.clear()
                plan = round_snapshot.next_recommendation
                tree = plan.tree if plan is not None else None
                if tree is not None:
                    ax_cells = fig.add_subplot(1, 2, 1)
                    plot_policy_tree(tree, ax=fig.add_subplot(1, 2, 2))
                else:
                    ax_cells = fig.add_subplot(1, 1, 1)
                plot_cells(round_snapshot.cells_shipped, ax=ax_cells)
                fig.suptitle(f"round {i + 1}/{len(history)}")
                writer.grab_frame()
    finally:
        plt.close(fig)
    return path
