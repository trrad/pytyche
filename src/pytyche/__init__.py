"""Pytyche — Bayesian causal inference for zero-inflated outcomes.

GPU-accelerated joint hurdle BCF, simulation-based calibration, sequential targeting.

Public surface (D6): 31 exported names across FIT / COMPARE / GENERATE / CALIBRATE /
TARGET / CONTRACTS tiers. Import with ``from pytyche import X`` or ``import pytyche``.

See ``pytyche.__all__`` for the authoritative export list.
"""

__version__ = "0.1.0.dev0"

# FIT — BCF entry points (suffix-stripped per D5)
from pytyche.bcf.continuous import fit_continuous_bcf
from pytyche.bcf.binary import fit_binary_bcf
from pytyche.bcf.hurdle.compose import fit_hurdle_bcf
from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf
from pytyche.bcf.config import (
    GPUBCFConfig,
    ContinuousGPUBCFResult,
    BinaryGPUBCFResult,
    JointGPUBCFResult,
    compute_num_trees_tau,
)
from pytyche.bcf.hurdle.correction import compute_channel_correction

# COMPARE — variant comparison & monitoring (suffix-stripped per D5)
from pytyche.compare.variants import (
    compare_variants,
    monitoring_recommendation,
    MonitoringThresholds,
)

# GENERATE — DGP generators (suffix-stripped per D5)
from pytyche.generate.api import generate
from pytyche.generate.scenarios import TEMPLATES, PROFILES, build_catalog

# CALIBRATE — SBC + scorecard (suffix-stripped per D5)
from pytyche.calibrate.sbc import calibrate, OracleConfig
from pytyche.calibrate.scorecard import ScenarioScorecard, compute_scorecard
# fit_sbc_correction stays as a script; not exported as library

# TARGET — sequential allocation
from pytyche.target.sequential import run_sequential_targeting, TargetingSimConfig

# CONTRACTS — typed inputs/outputs (curated subset of contracts.py)
from pytyche.contracts import (
    ClaimLevel,
    Decision,
    ObservedExperimentData,
    AnalysisResult,
    CalibrationRecord,
    CalibrationTruth,
    CalibrationBundle,
    ComparisonResult,
    MonitoringRecommendation,
)

__all__ = [
    "__version__",
    # FIT
    "fit_continuous_bcf", "fit_binary_bcf", "fit_hurdle_bcf", "fit_joint_hurdle_bcf",
    "GPUBCFConfig", "ContinuousGPUBCFResult", "BinaryGPUBCFResult", "JointGPUBCFResult",
    "compute_num_trees_tau", "compute_channel_correction",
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
