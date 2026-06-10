"""Pytyche — Bayesian causal inference for zero-inflated outcomes.

GPU-accelerated joint hurdle BCF, simulation-based calibration, sequential targeting.

Public surface (D6): 31 exported names across FIT / COMPARE / GENERATE / CALIBRATE /
TARGET / CONTRACTS tiers. Import with ``from pytyche import X`` or ``import pytyche``.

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
    "fit_binary_bcf": "pytyche.bcf.binary",
    "fit_continuous_bcf": "pytyche.bcf.continuous",
    "fit_hurdle_bcf": "pytyche.bcf.hurdle.compose",
    "fit_joint_hurdle_bcf": "pytyche.bcf.hurdle.model",
    "GPUBCFConfig": "pytyche.bcf.config",
    "ContinuousGPUBCFResult": "pytyche.bcf.config",
    "BinaryGPUBCFResult": "pytyche.bcf.config",
    "JointGPUBCFResult": "pytyche.bcf.config",
    "compute_num_trees_tau": "pytyche.bcf.config",
    # CALIBRATE
    "calibrate": "pytyche.calibrate.sbc",
    "OracleConfig": "pytyche.calibrate.sbc",
    "ScenarioScorecard": "pytyche.calibrate.scorecard",
    "compute_scorecard": "pytyche.calibrate.scorecard",
    # COMPARE
    "compare_variants": "pytyche.compare.variants",
    "monitoring_recommendation": "pytyche.compare.variants",
    "MonitoringThresholds": "pytyche.compare.variants",
    # CONTRACTS
    "AnalysisResult": "pytyche.contracts",
    "CalibrationBundle": "pytyche.contracts",
    "CalibrationRecord": "pytyche.contracts",
    "CalibrationTruth": "pytyche.contracts",
    "ClaimLevel": "pytyche.contracts",
    "ComparisonResult": "pytyche.contracts",
    "Decision": "pytyche.contracts",
    "MonitoringRecommendation": "pytyche.contracts",
    "ObservedExperimentData": "pytyche.contracts",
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
    from pytyche.bcf.binary import fit_binary_bcf  # noqa: F401
    from pytyche.bcf.config import (  # noqa: F401
        BinaryGPUBCFResult,
        ContinuousGPUBCFResult,
        GPUBCFConfig,
        JointGPUBCFResult,
        compute_num_trees_tau,
    )
    from pytyche.bcf.continuous import fit_continuous_bcf  # noqa: F401
    from pytyche.bcf.hurdle.compose import fit_hurdle_bcf  # noqa: F401
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf  # noqa: F401
    from pytyche.calibrate.sbc import OracleConfig, calibrate  # noqa: F401
    from pytyche.calibrate.scorecard import ScenarioScorecard, compute_scorecard  # noqa: F401
    from pytyche.compare.variants import (  # noqa: F401
        MonitoringThresholds,
        compare_variants,
        monitoring_recommendation,
    )
    from pytyche.contracts import (  # noqa: F401
        AnalysisResult,
        CalibrationBundle,
        CalibrationRecord,
        CalibrationTruth,
        ClaimLevel,
        ComparisonResult,
        Decision,
        MonitoringRecommendation,
        ObservedExperimentData,
    )
    from pytyche.generators.api import generate  # noqa: F401
    from pytyche.generators.scenarios import PROFILES, TEMPLATES, build_catalog  # noqa: F401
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

    if name == "generators":
        # `pt.generators.<template>(...)` attribute-access sugar: the value of
        # the attribute is the submodule itself (which resolves template names
        # via its own module __getattr__). The import system caches it on this
        # package after the first import.
        return importlib.import_module("pytyche.generators")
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
    "fit_continuous_bcf", "fit_binary_bcf", "fit_hurdle_bcf", "fit_joint_hurdle_bcf",
    "GPUBCFConfig", "ContinuousGPUBCFResult", "BinaryGPUBCFResult", "JointGPUBCFResult",
    "compute_num_trees_tau",
    # COMPARE
    "compare_variants", "monitoring_recommendation", "MonitoringThresholds",
    # GENERATE
    "generate", "TEMPLATES", "PROFILES", "build_catalog",
    # CALIBRATE
    "calibrate", "OracleConfig", "ScenarioScorecard", "compute_scorecard",
    # TARGET
    "run_sequential_targeting", "TargetingSimConfig",
    # CONTRACTS
    "ClaimLevel", "Decision", "ObservedExperimentData", "AnalysisResult",
    "CalibrationRecord", "CalibrationTruth", "CalibrationBundle",
    "ComparisonResult", "MonitoringRecommendation",
]
