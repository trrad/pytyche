"""Sequential targeting simulation runner.

Runs the Thompson sampling flywheel on a chosen scenario template and
produces charts + summary tables showing how targeting improves over rounds.

Usage:
  python pytyche/scripts/run_sequential_targeting.py --template reversal
  python pytyche/scripts/run_sequential_targeting.py --template reversal --n-visitors 2000 --n-rounds 3
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import uniplot
from rich.console import Console
from rich.table import Table
from sklearn.tree import export_text

from pytyche.v2.sequential_targeting import (
    RoundMetrics,
    RoundResult,
    SegmentRule,
    SimulationResult,
    TargetingSimConfig,
    run_sequential_targeting,
)

# --- Chart dimensions ---
W = 60
H = 14
CONSOLE_W = 120


# --- Output helpers (same pattern as run_hte_calibration.py) ---


def capture_uniplot_chart(**kwargs) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        uniplot.plot(**kwargs)
    return buf.getvalue()


def capture_rich(render_fn) -> str:
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=True, width=CONSOLE_W)
    render_fn(c)
    return buf.getvalue()


def write_chart(run_dir: Path, num: int, name: str, content: str) -> Path:
    filename = f"{num:02d}_{name}.ans"
    path = run_dir / filename
    path.write_text(content)
    return path


def fmt(val: float, decimals: int = 3) -> str:
    if np.isnan(val):
        return "N/A"
    return f"{val:.{decimals}f}"


# --- Chart generators ---


def make_lift_chart(metrics: list[RoundMetrics]) -> str:
    """Lift convergence: policy, oracle, uniform over rounds."""
    rounds = [m.round_idx + 1 for m in metrics]
    policy = [m.rpv_policy for m in metrics]
    oracle = [m.rpv_oracle for m in metrics]
    uniform = [m.rpv_uniform for m in metrics]
    realized = [m.realized_mean_rev for m in metrics]

    return capture_uniplot_chart(
        ys=[policy, oracle, uniform, realized],
        xs=[rounds, rounds, rounds, rounds],
        title="Expected RPV by Round",
        legend_labels=["policy", "oracle", "uniform", "realized"],
        lines=True,
        character_set="braille",
        width=W,
        height=H,
    )


def make_regret_chart(metrics: list[RoundMetrics]) -> str:
    """Cumulative regret: sum of (oracle - policy) RPV gap."""
    rounds = []
    cum_regret = []
    running = 0.0
    for m in metrics:
        running += m.rpv_oracle - m.rpv_policy
        rounds.append(m.round_idx + 1)
        cum_regret.append(running)

    return capture_uniplot_chart(
        ys=[cum_regret],
        xs=[rounds],
        title="Cumulative Regret (Oracle - Policy RPV)",
        legend_labels=["regret"],
        lines=True,
        character_set="braille",
        width=W,
        height=H,
    )


def make_rmse_chart(metrics: list[RoundMetrics]) -> str:
    """CATE RMSE and GATE RMSE over rounds."""
    rounds = [m.round_idx + 1 for m in metrics]
    cate_rmse = [m.cate_rmse for m in metrics]
    gate_rmse = [m.gate_rmse for m in metrics]

    return capture_uniplot_chart(
        ys=[cate_rmse, gate_rmse],
        xs=[rounds, rounds],
        title="RMSE by Round",
        legend_labels=["CATE RMSE", "GATE RMSE"],
        lines=True,
        character_set="braille",
        width=W,
        height=H,
    )


def make_treat_fraction_chart(metrics: list[RoundMetrics]) -> str:
    """Treatment fraction over rounds."""
    rounds = [m.round_idx + 1 for m in metrics]
    treat_pct = [m.treat_fraction * 100 for m in metrics]

    return capture_uniplot_chart(
        ys=[treat_pct],
        xs=[rounds],
        title="Treatment Fraction (%) by Round",
        legend_labels=["treat %"],
        lines=True,
        character_set="braille",
        width=W,
        height=H,
    )


def make_summary_table(
    metrics: list[RoundMetrics], config: TargetingSimConfig
) -> str:
    """Rich summary table across all rounds."""

    def render(c: Console) -> None:
        t = Table(
            title=f"Sequential Targeting: {config.template_name} (ε={config.epsilon})",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Rnd", style="bold", justify="right")
        t.add_column("n", justify="right")
        t.add_column("d", justify="right")
        t.add_column("RPV_pol", justify="right")
        t.add_column("RPV_orc", justify="right")
        t.add_column("RPV_uni", justify="right")
        t.add_column("CATE_RMSE", justify="right")
        t.add_column("GATE_RMSE", justify="right")
        t.add_column("Treat%", justify="right")
        t.add_column("PolAcc", justify="right")
        t.add_column("#Seg", justify="right")
        t.add_column("Pi_rng", justify="right")
        t.add_column("BCF(s)", justify="right")

        for m in metrics:
            t.add_row(
                str(m.round_idx + 1),
                f"{m.n_visitors:,d}",
                str(m.tree_depth),
                fmt(m.rpv_policy, 4),
                fmt(m.rpv_oracle, 4),
                fmt(m.rpv_uniform, 4),
                fmt(m.cate_rmse),
                fmt(m.gate_rmse),
                f"{m.treat_fraction:.1%}",
                f"{m.policy_accuracy:.1%}",
                str(m.n_segments),
                f"[{m.propensity_min:.2f},{m.propensity_max:.2f}]",
                f"{m.wall_time:.1f}",
            )
        c.print(t)

    return capture_rich(render)


def make_segment_detail(
    round_idx: int,
    segments: SegmentRule,
    X: np.ndarray,
    true_tau: np.ndarray,
    tau_hat: np.ndarray,
) -> str:
    """Per-segment detail: rules, sizes, treat prob, mean true τ."""

    def render(c: Console) -> None:
        t = Table(
            title=f"Round {round_idx + 1} Segments",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Leaf", style="bold", justify="right")
        t.add_column("Size", justify="right")
        t.add_column("P(treat)", justify="right")
        t.add_column("Mean τ_true", justify="right")
        t.add_column("Mean τ_hat", justify="right")

        leaf_ids = segments.tree.apply(X)

        for lid in sorted(segments.leaf_treat_prob.keys()):
            mask = leaf_ids == lid
            size = int(mask.sum())
            p_treat = segments.leaf_treat_prob[lid]
            mean_true = float(true_tau[mask].mean()) if size > 0 else 0.0
            mean_hat = float(tau_hat[mask].mean()) if size > 0 else 0.0
            t.add_row(
                str(lid),
                f"{size:,d}",
                f"{p_treat:.3f}",
                f"{mean_true:+.4f}",
                f"{mean_hat:+.4f}",
            )

        c.print(t)

        # Tree rules
        rules = export_text(
            segments.tree,
            feature_names=segments.feature_names,
            decimals=3,
        )
        c.print(f"\n[dim]Decision tree rules:[/]\n{rules}")

    return capture_rich(render)


def make_diagnostics_table(round_idx: int, diag: dict) -> str:
    """Per-round quantile CATE recovery diagnostics."""

    def render(c: Console) -> None:
        # Quantile table
        t = Table(
            title=f"Round {round_idx + 1} CATE Recovery (deciles by est rank)",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Q", style="bold", justify="right")
        t.add_column("n", justify="right")
        t.add_column("est_mean", justify="right")
        t.add_column("true_mean", justify="right")
        t.add_column("neg_true", justify="right")
        t.add_column("neg_est", justify="right")

        for q in diag["quantiles"]:
            t.add_row(
                str(q["q"]),
                f"{q['n']:,d}",
                f"{q['est_mean']:+.4f}",
                f"{q['true_mean']:+.4f}",
                f"{q['frac_neg_true']:.0%}",
                f"{q['frac_neg_est']:.0%}",
            )
        c.print(t)

        # Summary line
        c.print(
            f"  Sign acc: {diag['sign_acc']:.3f}"
            f"  |  Rank corr: {fmt(diag['rank_corr'])}"
            f"  |  Neg true: {diag['frac_neg_true']:.1%}"
            f"  |  Neg est: {diag['frac_neg_est']:.1%}"
        )

        # Cluster table (if present)
        if "clusters" in diag and diag["clusters"]:
            ct = Table(
                title=f"Round {round_idx + 1} Per-Cluster CATE Recovery",
                show_header=True,
                header_style="bold",
                border_style="dim",
            )
            ct.add_column("Cluster", style="bold", justify="right")
            ct.add_column("n", justify="right")
            ct.add_column("true_mean", justify="right")
            ct.add_column("est_mean", justify="right")
            ct.add_column("rank_corr", justify="right")
            ct.add_column("neg_true", justify="right")
            ct.add_column("neg_est", justify="right")

            for cl in diag["clusters"]:
                ct.add_row(
                    str(cl["cluster_id"]),
                    f"{cl['n']:,d}",
                    f"{cl['true_mean']:+.4f}",
                    f"{cl['est_mean']:+.4f}",
                    fmt(cl["rank_corr"]),
                    f"{cl['frac_neg_true']:.0%}",
                    f"{cl['frac_neg_est']:.0%}",
                )
            c.print(ct)

    return capture_rich(render)


# --- Main ---


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequential targeting simulation runner"
    )
    parser.add_argument(
        "--template", type=str, default="reversal",
        help="Scenario template (default: reversal)",
    )
    parser.add_argument(
        "--n-rounds", type=int, default=5,
        help="Number of rounds (default: 5)",
    )
    parser.add_argument(
        "--n-visitors", type=int, default=10_000,
        help="Visitors per round (default: 10000)",
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.10,
        help="Exploration floor (default: 0.10)",
    )
    parser.add_argument(
        "--tree-depth", type=int, default=3,
        help="Policy tree depth (default: 3)",
    )
    parser.add_argument(
        "--effect-scale", type=float, default=1.0,
        help="Effect magnitude multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--baseline-rate", type=float, default=0.05,
        help="Baseline conversion rate (default: 0.05)",
    )
    parser.add_argument(
        "--hte-scale", type=float, default=1.0,
        help="Within-cluster HTE amplitude (0=step-function, 1=full gradients; default: 1.0)",
    )
    parser.add_argument(
        "--n-nuisance", type=int, default=5,
        help="Number of independent nuisance features (default: 5)",
    )
    parser.add_argument(
        "--n-correlated", type=int, default=0,
        help="Number of cluster-correlated nuisance features (default: 0)",
    )
    parser.add_argument(
        "--estimator", type=str, default="joint",
        choices=["joint", "proto"],
        help="BCF estimator: 'joint' (C++ HurdleBCFModel) or 'proto' (Python hurdle) (default: joint)",
    )
    parser.add_argument(
        "--geometric", action="store_true",
        help="Double visitors each round (geometric schedule)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--save-arrays", action="store_true",
        help="Save per-round .npz arrays (tau_hat, true_tau, X, etc.) for post-hoc analysis",
    )
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="Run full posterior diagnostics per round (slower — extracts σ² trace, coverage, scorecard)",
    )
    parser.add_argument(
        "--sbc-correction", type=str, default=None,
        help="Path to SBC correction directory (from fit_sbc_correction.py)",
    )
    args = parser.parse_args()

    console = Console(stderr=True)

    config = TargetingSimConfig(
        template_name=args.template,
        n_rounds=args.n_rounds,
        n_visitors_per_round=args.n_visitors,
        effect_scale=args.effect_scale,
        baseline_rate=args.baseline_rate,
        hte_scale=args.hte_scale,
        epsilon=args.epsilon,
        tree_depth=args.tree_depth,
        n_nuisance=args.n_nuisance,
        n_correlated=args.n_correlated,
        estimator=args.estimator,
        visitor_schedule="geometric" if args.geometric else "fixed",
        seed=args.seed,
        return_models=args.diagnostics,
        sbc_correction_path=args.sbc_correction,
    )

    # Output directory
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{timestamp}_seq_targeting"
    run_dir.mkdir(parents=True, exist_ok=True)

    schedule_label = (
        f"geometric (base {config.n_visitors_per_round:,d})"
        if config.visitor_schedule == "geometric"
        else f"fixed {config.n_visitors_per_round:,d}"
    )
    console.print(f"[bold]Sequential Targeting Simulation[/]")
    console.print(f"  Estimator: {config.estimator}")
    console.print(f"  Template: {config.template_name}")
    console.print(f"  Rounds: {config.n_rounds}")
    console.print(f"  Visitors: {schedule_label}")
    console.print(f"  Tree depth: {config.tree_depth}")
    console.print(f"  Effect scale: {config.effect_scale}")
    console.print(f"  Baseline rate: {config.baseline_rate}")
    console.print(f"  HTE scale: {config.hte_scale}")
    console.print(f"  Nuisance features: {config.n_nuisance} independent + {config.n_correlated} correlated")
    console.print(f"  Epsilon: {config.epsilon}")
    console.print(f"  Output: {run_dir}/")
    console.print()

    def log_fn(round_idx: int, msg: str) -> None:
        console.print(f"  Round {round_idx + 1}/{config.n_rounds}: {msg}")

    # Run simulation
    result = run_sequential_targeting(config, log_fn=log_fn)
    metrics = result.metrics

    # --- Save config ---
    config_dict = dataclasses.asdict(config)
    (run_dir / "config.json").write_text(
        json.dumps(config_dict, indent=2) + "\n"
    )

    # --- Save arrays (if requested) ---
    if args.save_arrays:
        for rr in result.rounds:
            rd = rr.round_data
            arrays = {
                "tau_hat": rr.tau_hat,
                "true_tau": rd.true_tau,
                "X": rd.X,
                "Z": rd.Z,
                "Y_rev": rd.Y_rev,
                "propensities": rd.propensities,
                "rpv0": rd.rpv0,
                "rpv1": rd.rpv1,
            }
            if rd.cluster_ids is not None:
                arrays["cluster_ids"] = rd.cluster_ids
            npz_path = run_dir / f"round_{rr.metrics.round_idx}_arrays.npz"
            np.savez_compressed(npz_path, **arrays)
            console.print(f"  Saved {npz_path.name} ({npz_path.stat().st_size / 1e6:.1f} MB)")

    # --- Generate charts ---
    chart_num = 0
    index_lines: list[str] = []

    # 1. Lift convergence
    chart_num += 1
    content = make_lift_chart(metrics)
    path = write_chart(run_dir, chart_num, "lift_convergence", content)
    index_lines.append(f"{path.name:45s} RPV lift convergence over rounds")
    console.print(content)

    # 2. Cumulative regret
    chart_num += 1
    content = make_regret_chart(metrics)
    path = write_chart(run_dir, chart_num, "cumulative_regret", content)
    index_lines.append(f"{path.name:45s} Cumulative regret vs oracle")
    console.print(content)

    # 3. CATE RMSE + GATE RMSE
    chart_num += 1
    content = make_rmse_chart(metrics)
    path = write_chart(run_dir, chart_num, "cate_rmse", content)
    index_lines.append(f"{path.name:45s} CATE RMSE over rounds")
    console.print(content)

    # 4. Treatment fraction
    chart_num += 1
    content = make_treat_fraction_chart(metrics)
    path = write_chart(run_dir, chart_num, "treat_fraction", content)
    index_lines.append(f"{path.name:45s} Treatment fraction over rounds")
    console.print(content)

    # 5. Segment detail per round
    for rr in result.rounds:
        chart_num += 1
        content = make_segment_detail(
            rr.metrics.round_idx,
            rr.segments,
            rr.round_data.X,
            rr.round_data.true_tau,
            rr.tau_hat,
        )
        path = write_chart(
            run_dir, chart_num,
            f"segments_round{rr.metrics.round_idx + 1}",
            content,
        )
        index_lines.append(
            f"{path.name:45s} "
            f"Segment detail round {rr.metrics.round_idx + 1}"
        )
        console.print(content)

    # 6. CATE recovery diagnostics per round
    for rr in result.rounds:
        diag = rr.metrics.bcf_diagnostics
        if diag is not None:
            chart_num += 1
            content = make_diagnostics_table(rr.metrics.round_idx, diag)
            path = write_chart(
                run_dir, chart_num,
                f"diagnostics_round{rr.metrics.round_idx + 1}",
                content,
            )
            index_lines.append(
                f"{path.name:45s} "
                f"CATE recovery diagnostics round {rr.metrics.round_idx + 1}"
            )
            console.print(content)

    # 6b. Posterior diagnostics per round (when --diagnostics is set)
    if args.diagnostics:
        from pytyche.v2.bcf_diagnostics import (
            compute_coverage,
            compute_scorecard,
            compute_sigma2_trace,
            extract_diagnostics_joint,
            extract_diagnostics_proto,
        )

        for rr in result.rounds:
            if rr.model_data is None:
                continue
            rd = rr.round_data
            Z_all = rr.model_data["Z_all"]
            Y_all = rr.model_data["Y_all"]
            true_tau = rd.true_tau

            # Extract diagnostic data from the retained model
            if config.estimator == "joint" and "model" in rr.model_data:
                diag = extract_diagnostics_joint(
                    rr.model_data["model"], Z_all, Y_all,
                    num_gfr=config.num_gfr,
                    num_burnin=config.num_burnin,
                    true_rpv_cate=np.concatenate(
                        [r.round_data.true_tau for r in result.rounds[:rr.metrics.round_idx + 1]]
                    ) if len(result.rounds) > 0 else None,
                )
            elif "proto_result" in rr.model_data:
                diag = extract_diagnostics_proto(
                    rr.model_data["proto_result"],
                    np.vstack([r.round_data.X for r in result.rounds[:rr.metrics.round_idx + 1]]),
                    Z_all, Y_all,
                    rr.model_data["proto_config"],
                    true_rpv_cate=np.concatenate(
                        [r.round_data.true_tau for r in result.rounds[:rr.metrics.round_idx + 1]]
                    ) if len(result.rounds) > 0 else None,
                )
            else:
                continue

            # σ² trace summary
            s2_info = compute_sigma2_trace(diag)
            scorecard = compute_scorecard(diag)

            chart_num += 1

            def _render_mini_diag(c, ri=rr.metrics.round_idx, s2=s2_info, sc=scorecard):
                from rich.table import Table as RTable
                t = RTable(
                    title=f"Round {ri + 1} Posterior Diagnostics",
                    show_header=True, header_style="bold", border_style="dim",
                )
                t.add_column("Metric", style="bold")
                t.add_column("Value", justify="right")
                t.add_column("Grade", justify="center")

                t.add_row("σ² mean", f"{s2['mean']:.4f}", "")
                t.add_row("σ² split-half", f"{s2['split_half_ratio']:.3f}",
                          sc.get("sigma2_split_half", {}).get("grade", "").upper())
                for key in ("coverage_95", "rank_corr", "sign_accuracy", "miscalibration_area"):
                    if key in sc:
                        v = sc[key]
                        t.add_row(v["label"], f"{v['value']:.4f}", v["grade"].upper())
                c.print(t)

            content = capture_rich(_render_mini_diag)
            path = write_chart(
                run_dir, chart_num,
                f"posterior_diag_round{rr.metrics.round_idx + 1}",
                content,
            )
            index_lines.append(
                f"{path.name:45s} "
                f"Posterior diagnostics round {rr.metrics.round_idx + 1}"
            )
            console.print(content)

    # 7. Summary table
    chart_num += 1
    content = make_summary_table(metrics, config)
    path = write_chart(run_dir, chart_num, "summary", content)
    index_lines.append(f"{path.name:45s} Summary table")
    console.print(content)

    # Write index
    (run_dir / "_index.txt").write_text("\n".join(index_lines) + "\n")

    console.print()
    console.print(f"[bold green]Results:[/] {run_dir}/")


if __name__ == "__main__":
    main()
