"""v2 analysis pipeline — validate, fit, compare, monitor.

Entry point: ``analyze_v2(observed, ...)`` returns
``tuple[AnalysisResult, DiagnosticsBundle]``.

Pure function — no I/O, no database access. PyMC models use stable internal
variable names (``arm0``, ``arm1``) to avoid fragility with arbitrary variant
name strings.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import arviz as az
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from pytyche.v2.comparison import (
    MonitoringThresholds,
    compare_variants_v2,
    monitoring_recommendation_v2,
)
from pytyche.v2.contracts import (
    AnalysisResult,
    DecompositionSamples,
    DiagnosticsBundle,
    ObservedExperimentData,
    VariantData,
)
from pytyche.v2.metrics import MetricConfig, get_metric_config
from pytyche.v2.validation import validate_observed_data


# ---------------------------------------------------------------------------
# Typed sampling configuration
# ---------------------------------------------------------------------------


def _default_nuts_sampler() -> str:
    """Use numpyro if available (faster via JAX JIT), else fall back to pymc."""
    try:
        import numpyro as _  # noqa: F811, F401
        return "numpyro"
    except ModuleNotFoundError:
        return "pymc"


@dataclasses.dataclass(frozen=True)
class SamplingConfig:
    """MCMC sampling parameters.

    ``random_seed`` lives here because it controls the sampler.
    ``nuts_sampler`` selects the NUTS backend — ``"numpyro"`` uses JAX
    (faster via JIT, works on CPU and GPU), ``"pymc"`` uses the default
    PyMC/pytensor backend. Auto-detects numpyro when available; pin
    explicitly (e.g. ``SamplingConfig(nuts_sampler="pymc")``) for
    cross-environment reproducibility.
    """

    draws: int = 1000
    tune: int = 500
    chains: int = 4
    cores: int = 2
    random_seed: int = 42
    nuts_sampler: str = dataclasses.field(default_factory=_default_nuts_sampler)

    def __post_init__(self) -> None:
        for name in ("draws", "tune", "chains", "cores"):
            val = getattr(self, name)
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val}")
        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError(
                f"random_seed must be a non-negative integer, got {self.random_seed}"
            )
        if self.nuts_sampler not in ("pymc", "numpyro", "nutpie"):
            raise ValueError(
                f"nuts_sampler must be 'pymc', 'numpyro', or 'nutpie', "
                f"got {self.nuts_sampler!r}"
            )


# ---------------------------------------------------------------------------
# Stable internal variable names
# ---------------------------------------------------------------------------

_ARM_IDS = ("arm0", "arm1")


# ---------------------------------------------------------------------------
# Model fitters (private)
# ---------------------------------------------------------------------------


def _fit_binary(
    variants: list[VariantData],
    sampling: SamplingConfig,
) -> az.InferenceData:
    """Fit a Beta-Binomial model to binary conversion data."""
    with pm.Model():
        p_vars: dict[str, pm.Distribution] = {}

        for arm_id, variant in zip(_ARM_IDS, variants):
            p = pm.Beta(f"p_{arm_id}", alpha=1, beta=1)
            pm.Binomial(
                f"y_{arm_id}",
                n=variant.n_visitors,
                p=p,
                observed=variant.n_conversions,
            )
            p_vars[arm_id] = p

        # Comparison deterministics: arm1 vs arm0
        pm.Deterministic(
            "reluplift_arm1_vs_arm0",
            (p_vars["arm1"] - p_vars["arm0"]) / p_vars["arm0"],
        )

        # Expected loss per arm
        for arm_id in _ARM_IDS:
            other_id = "arm1" if arm_id == "arm0" else "arm0"
            pm.Deterministic(
                f"expected_loss_{arm_id}",
                pm.math.maximum(p_vars[other_id] - p_vars[arm_id], 0),
            )

        idata = pm.sample(
            draws=sampling.draws,
            tune=sampling.tune,
            chains=sampling.chains,
            cores=sampling.cores,
            random_seed=sampling.random_seed,
            nuts_sampler=sampling.nuts_sampler,
        )

    return idata


def _fit_revenue(
    variants: list[VariantData],
    sampling: SamplingConfig,
) -> az.InferenceData:
    """Fit a HurdleLogNormal model to per-visitor revenue data."""
    with pm.Model():
        psi_vars: dict[str, pm.Distribution] = {}
        severity_vars: dict[str, pm.Distribution] = {}
        rpv_vars: dict[str, pm.Distribution] = {}

        for arm_id, variant in zip(_ARM_IDS, variants):
            revenue_array = variant.visitors["revenue"].values

            psi = pm.Beta(f"psi_{arm_id}", alpha=1, beta=1)
            mu = pm.Normal(f"mu_{arm_id}", mu=3.0, sigma=2.0)
            sigma = pm.HalfNormal(f"sigma_{arm_id}", sigma=1.5)

            pm.HurdleLogNormal(
                f"y_{arm_id}",
                psi=psi,
                mu=mu,
                sigma=sigma,
                observed=revenue_array,
            )

            severity = pm.Deterministic(
                f"severity_{arm_id}", pt.exp(mu + sigma**2 / 2)
            )
            rpv = pm.Deterministic(f"rpv_{arm_id}", psi * severity)

            psi_vars[arm_id] = psi
            severity_vars[arm_id] = severity
            rpv_vars[arm_id] = rpv

        # Comparison deterministics: arm1 vs arm0
        pm.Deterministic(
            "reluplift_arm1_vs_arm0",
            (rpv_vars["arm1"] - rpv_vars["arm0"]) / rpv_vars["arm0"],
        )
        pm.Deterministic(
            "frequency_effect_arm1_vs_arm0",
            (psi_vars["arm1"] - psi_vars["arm0"]) / psi_vars["arm0"],
        )
        pm.Deterministic(
            "severity_effect_arm1_vs_arm0",
            (severity_vars["arm1"] - severity_vars["arm0"]) / severity_vars["arm0"],
        )

        # Expected loss per arm
        for arm_id in _ARM_IDS:
            other_id = "arm1" if arm_id == "arm0" else "arm0"
            pm.Deterministic(
                f"expected_loss_{arm_id}",
                pm.math.maximum(rpv_vars[other_id] - rpv_vars[arm_id], 0),
            )

        idata = pm.sample(
            draws=sampling.draws,
            tune=sampling.tune,
            chains=sampling.chains,
            cores=sampling.cores,
            random_seed=sampling.random_seed,
            nuts_sampler=sampling.nuts_sampler,
        )

    return idata


_FITTERS = {
    "binary": _fit_binary,
    "hurdle_lognormal": _fit_revenue,
}


# ---------------------------------------------------------------------------
# Posterior extraction helpers
# ---------------------------------------------------------------------------


def _extract_variant_samples(
    idata: az.InferenceData,
    config: MetricConfig,
    variant_names: list[str],
) -> dict[str, np.ndarray]:
    """Extract flattened posterior samples per variant.

    Maps stable arm IDs back to original variant names.
    """
    posterior = idata.posterior
    result: dict[str, np.ndarray] = {}
    for arm_id, name in zip(_ARM_IDS, variant_names):
        var_name = f"{config.posterior_prefix}_{arm_id}"
        result[name] = posterior[var_name].values.flatten()
    return result


def _maybe_extract_decomposition(
    idata: az.InferenceData,
    config: MetricConfig,
) -> DecompositionSamples | None:
    """Extract frequency/severity decomposition for hurdle metrics.

    Uses ``config.component_prefixes`` to determine which posterior
    variables to extract. Expects exactly 2 prefixes mapping to
    ``(frequency_effect, severity_effect)`` deterministics.
    """
    if not config.component_prefixes:
        return None

    freq_prefix, sev_prefix = config.component_prefixes
    posterior = idata.posterior
    freq_samples = posterior[
        f"{freq_prefix}_effect_arm1_vs_arm0"
    ].values.flatten()
    sev_samples = posterior[
        f"{sev_prefix}_effect_arm1_vs_arm0"
    ].values.flatten()

    return DecompositionSamples(
        frequency_lift_samples=freq_samples,
        severity_lift_samples=sev_samples,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_v2(
    observed: ObservedExperimentData,
    *,
    ci_level: float = 0.80,
    min_practical_effect: float = 0.02,
    monitoring_thresholds: MonitoringThresholds | None = None,
    sampling: SamplingConfig | None = None,
) -> tuple[AnalysisResult, DiagnosticsBundle]:
    """Run Bayesian analysis on observed experiment data.

    Strict 2-arm compare-to-control only. Returns typed v2 result and
    diagnostics bundle (always — diagnostics are not optional).

    Args:
        observed: Validated experiment data with exactly 2 variants.
        ci_level: Credible interval level for lift estimates.
        min_practical_effect: Minimum meaningful effect size.
        monitoring_thresholds: Decision thresholds (defaults apply).
        sampling: MCMC sampling parameters (defaults apply).

    Returns:
        ``(AnalysisResult, DiagnosticsBundle)`` tuple.

    Raises:
        ValueError: If inputs are invalid (ci_level, min_practical_effect,
            variant count, unknown metric).
        SchemaViolation: If observed data fails validation.
    """
    # --- Input validation ---
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if min_practical_effect < 0.0:
        raise ValueError(
            f"min_practical_effect must be >= 0, got {min_practical_effect}"
        )

    validate_observed_data(observed)

    if len(observed.variants) != 2:
        raise ValueError(
            f"analyze_v2 requires exactly 2 variants, "
            f"got {len(observed.variants)}"
        )

    if sampling is None:
        sampling = SamplingConfig()

    # --- Dispatch ---
    config = get_metric_config(observed.metric)
    fitter = _FITTERS[config.model_id]

    # --- Fit ---
    idata = fitter(observed.variants, sampling)

    # --- Extract ---
    variant_names = [v.name for v in observed.variants]
    samples = _extract_variant_samples(idata, config, variant_names)
    decomposition = _maybe_extract_decomposition(idata, config)

    baseline_name = variant_names[0]
    comparison_name = variant_names[1]

    # --- Compare ---
    comparison = compare_variants_v2(
        samples_baseline=samples[baseline_name],
        samples_comparison=samples[comparison_name],
        baseline_name=baseline_name,
        comparison_name=comparison_name,
        lift_unit=config.lift_unit,
        ci_level=ci_level,
        min_practical_effect=min_practical_effect,
        decomposition=decomposition,
    )

    # --- Monitor ---
    monitoring = monitoring_recommendation_v2(comparison, monitoring_thresholds)

    # --- Assemble ---
    result = AnalysisResult(
        experiment_id=observed.experiment_id,
        metric=observed.metric,
        comparisons=[comparison],
        monitoring=monitoring,
        analyzed_at=datetime.now(timezone.utc),
        segments=None,
        cate_per_visitor=None,
    )

    return (result, DiagnosticsBundle(inference_data=idata))
