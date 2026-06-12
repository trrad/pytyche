"""Pytyche — Bayesian causal inference for zero-inflated outcomes.

GPU-accelerated joint hurdle BCF, simulation-based calibration, sequential targeting.

Public surface (D6): exported names across FIT / ANALYZE / COMPARE / GENERATE /
CALIBRATE / TARGET / CONTRACTS tiers. Import with ``from pytyche import X`` or
``import pytyche``.

See ``pytyche.__all__`` for the authoritative export list.

Heavy submodules (jax / bartz / numpyro / stochtree) are resolved lazily via
PEP 562 ``__getattr__``. ``import pytyche`` itself does not pull jax — that
keeps the bare package importable in environments where heavy deps are not
installed (e.g., CI import-smoke), while preserving the
``from pytyche import X`` ergonomics.
"""

from typing import TYPE_CHECKING

__version__ = "0.1.0.dev0"

# Mapping: public-API name → submodule path it lives in.
# Used by __getattr__ below to resolve attributes on demand.
_LAZY: dict[str, str] = {
    # FIT
    "fit": "pytyche.bcf.dispatch",
    "fit_binary_bcf": "pytyche.bcf.binary",
    "fit_continuous_bcf": "pytyche.bcf.continuous",
    "fit_hurdle_bcf": "pytyche.bcf.hurdle",
    "GPUBCFConfig": "pytyche.bcf.config",
    "ContinuousBCFResult": "pytyche.bcf.config",
    "BinaryBCFResult": "pytyche.bcf.config",
    "HurdleBCFResult": "pytyche.bcf.config",
    "compute_num_trees_tau": "pytyche.bcf.config",
    # ANALYSIS — function forms of the posterior analysis methods.
    # `analyze` is the polymorphic form. NOTE: compare.variants also
    # defines a (different, ComparisonResult-consuming) recommendation_summary;
    # the top-level name is the posterior-first one, the legacy producer
    # is submodule-only.
    "PolicyTreeResult": "pytyche.analysis",
    "analyze": "pytyche.analysis",
    "fit_policy_tree": "pytyche.analysis",
    "thompson_allocation": "pytyche.analysis",
    "apply_calibration": "pytyche.analysis",
    "recommendation_summary": "pytyche.analysis",
    "evaluate_against_truth": "pytyche.analysis",
    "TruthComparison": "pytyche.analysis",
    # SETUP
    "check_setup": "pytyche.setup",
    "SetupReport": "pytyche.setup",
    # CALIBRATE
    "calibrate": "pytyche.calibrate.sbc",
    # NOTE: `Calibration` (class) is distinct from `calibrate` (function above).
    "Calibration": "pytyche.calibrate.artifact",
    "OracleConfig": "pytyche.calibrate.sbc",
    "ScenarioScorecard": "pytyche.calibrate.scorecard",
    "compute_scorecard": "pytyche.calibrate.scorecard",
    # COMPARE
    "compare_variants": "pytyche.compare.variants",
    "DecisionThresholds": "pytyche.contracts",
    # CONTRACTS
    "AnalysisResult": "pytyche.contracts",
    "CalibrationBundle": "pytyche.contracts",
    "CalibrationRecord": "pytyche.contracts",
    "CalibrationTruth": "pytyche.contracts",
    "ChannelLift": "pytyche.contracts",
    "ClaimLevel": "pytyche.contracts",
    "Comparison": "pytyche.contracts",
    "ComparisonResult": "pytyche.contracts",
    "Decision": "pytyche.contracts",
    "Decomposition": "pytyche.contracts",
    "RecommendationSummary": "pytyche.contracts",
    "ObservedExperimentData": "pytyche.contracts",
    # EXPERIMENT — L1 sequential surface
    "Cell": "pytyche.experiment.cells",
    "BaselinePolicy": "pytyche.experiment.cells",
    "UniformPolicy": "pytyche.experiment.cells",
    "TreePolicy": "pytyche.experiment.cells",
    "GeometricSchedule": "pytyche.experiment.schedule",
    "FixedSchedule": "pytyche.experiment.schedule",
    "ExplicitSchedule": "pytyche.experiment.schedule",
    "SequentialExperiment": "pytyche.experiment.sequential",
    "sequential_experiment": "pytyche.experiment.sequential",
    "Generator": "pytyche.experiment.sequential",
    "simulated_experiment_generator": "pytyche.experiment.simulate",
    "Experiment": "pytyche.experiment.experiment",
    "CellObservation": "pytyche.experiment.experiment",
    "NextRoundPlan": "pytyche.experiment.recommendation",
    "GraduationCandidate": "pytyche.experiment.recommendation",
    "GraduationRule": "pytyche.experiment.recommendation",
    "ExpectedLossRule": "pytyche.experiment.recommendation",
    # GENERATE
    "generate": "pytyche.generators.api",
    "PROFILES": "pytyche.generators.scenarios",
    "TEMPLATES": "pytyche.generators.scenarios",
    "build_catalog": "pytyche.generators.scenarios",
    # TARGET
    "run_sequential_targeting": "pytyche.target.sequential",
    "TargetingSimConfig": "pytyche.target.sequential",
}

if TYPE_CHECKING:
    # Eager imports under TYPE_CHECKING so static analyzers (pyright, mypy)
    # see the public surface. Not executed at runtime — __getattr__ resolves
    # these lazily when actually accessed.
    from pytyche.analysis import (  # noqa: F401
        PolicyTreeResult,
        TruthComparison,
        analyze,
        apply_calibration,
        evaluate_against_truth,
        fit_policy_tree,
        recommendation_summary,
        thompson_allocation,
    )
    from pytyche.bcf.binary import fit_binary_bcf  # noqa: F401
    from pytyche.bcf.config import (  # noqa: F401
        BinaryBCFResult,
        ContinuousBCFResult,
        GPUBCFConfig,
        HurdleBCFResult,
        compute_num_trees_tau,
    )
    from pytyche.bcf.continuous import fit_continuous_bcf  # noqa: F401
    from pytyche.bcf.dispatch import fit  # noqa: F401
    from pytyche.bcf.hurdle import fit_hurdle_bcf  # noqa: F401
    from pytyche.calibrate.artifact import Calibration  # noqa: F401
    from pytyche.calibrate.sbc import OracleConfig, calibrate  # noqa: F401
    from pytyche.calibrate.scorecard import ScenarioScorecard, compute_scorecard  # noqa: F401
    from pytyche.compare.variants import compare_variants  # noqa: F401
    from pytyche.contracts import (  # noqa: F401
        AnalysisResult,
        CalibrationBundle,
        CalibrationRecord,
        CalibrationTruth,
        ChannelLift,
        ClaimLevel,
        Comparison,
        ComparisonResult,
        Decision,
        DecisionThresholds,
        Decomposition,
        ObservedExperimentData,
        RecommendationSummary,
    )
    from pytyche.experiment.cells import (  # noqa: F401
        BaselinePolicy,
        Cell,
        TreePolicy,
        UniformPolicy,
    )
    from pytyche.experiment.experiment import (  # noqa: F401
        CellObservation,
        Experiment,
    )
    from pytyche.experiment.recommendation import (  # noqa: F401
        ExpectedLossRule,
        GraduationCandidate,
        GraduationRule,
        NextRoundPlan,
    )
    from pytyche.experiment.schedule import (  # noqa: F401
        ExplicitSchedule,
        FixedSchedule,
        GeometricSchedule,
    )
    from pytyche.experiment.sequential import (  # noqa: F401
        Generator,
        SequentialExperiment,
        sequential_experiment,
    )
    from pytyche.experiment.simulate import (  # noqa: F401
        simulated_experiment_generator,
    )
    from pytyche.generators.api import generate  # noqa: F401
    from pytyche.generators.scenarios import PROFILES, TEMPLATES, build_catalog  # noqa: F401
    from pytyche.setup import SetupReport, check_setup  # noqa: F401
    from pytyche.target.sequential import (  # noqa: F401
        TargetingSimConfig,
        run_sequential_targeting,
    )


def __getattr__(name: str):
    """Resolve a public-API name by importing its host submodule on demand.

    Caches the result on this module so subsequent accesses are direct.
    Raises AttributeError for unknown names (standard import protocol).
    """
    import importlib

    if name == "fit_joint_hurdle_bcf":
        raise ImportError(
            "pytyche.fit_joint_hurdle_bcf was folded into "
            "fit_hurdle_bcf(pooling='joint'). "
            "Use: from pytyche import fit_hurdle_bcf; "
            "result = fit_hurdle_bcf(observed, pooling='joint', ...)"
        )

    if name in ("generators", "viz"):
        # `pt.generators.<template>(...)` / `pt.viz.<primitive>(...)`
        # attribute-access sugar: the value of the attribute is the
        # submodule itself (each resolves its members via its own module
        # __getattr__). The import system caches it on this package after
        # the first import.
        return importlib.import_module(f"pytyche.{name}")

    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module 'pytyche' has no attribute {name!r}")

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(__all__) | set(globals()))


__all__ = [
    "__version__",
    # FIT
    "fit",
    "fit_continuous_bcf", "fit_binary_bcf", "fit_hurdle_bcf",
    "GPUBCFConfig",
    "ContinuousBCFResult", "BinaryBCFResult", "HurdleBCFResult",
    "compute_num_trees_tau",
    # COMPARE
    "compare_variants", "DecisionThresholds",
    # GENERATE
    "generate", "TEMPLATES", "PROFILES", "build_catalog",
    # ANALYSIS
    "PolicyTreeResult", "TruthComparison",
    "analyze", "fit_policy_tree", "thompson_allocation",
    "apply_calibration", "recommendation_summary",
    "evaluate_against_truth",
    # SETUP
    "check_setup", "SetupReport",
    # CALIBRATE
    "calibrate", "Calibration", "OracleConfig", "ScenarioScorecard",
    "compute_scorecard",
    # EXPERIMENT
    "Cell", "BaselinePolicy", "UniformPolicy", "TreePolicy",
    "GeometricSchedule", "FixedSchedule", "ExplicitSchedule",
    "SequentialExperiment", "sequential_experiment",
    "Generator", "simulated_experiment_generator",
    "Experiment", "CellObservation",
    "NextRoundPlan", "GraduationCandidate",
    "GraduationRule", "ExpectedLossRule",
    # TARGET
    "run_sequential_targeting", "TargetingSimConfig",
    # CONTRACTS
    "ClaimLevel", "Decision", "ObservedExperimentData", "AnalysisResult",
    "CalibrationRecord", "CalibrationTruth", "CalibrationBundle",
    "ChannelLift", "Comparison", "ComparisonResult", "Decomposition",
    "RecommendationSummary",
]
