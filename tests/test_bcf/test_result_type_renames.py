"""Tests for result dataclass renames and new fields (pytyche-l2-power-user-api).

Tasks 3a.8 + 3.2 + 3a.3:
  - ContinuousGPUBCFResult → ContinuousBCFResult
  - BinaryGPUBCFResult     → BinaryBCFResult
  - JointGPUBCFResult      → HurdleBCFResult
  - Backwards-compat aliases via module __getattr__ (DeprecationWarning on access)
  - New kw_only fields: observed, is_calibrated (all three); pooling (HurdleBCFResult only, required)

TDD: written BEFORE implementation — all tests in this file must fail RED
until the implementation lands.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# 1. New names importable from canonical home
# ---------------------------------------------------------------------------


def test_new_names_importable_from_config_module() -> None:
    """ContinuousBCFResult, BinaryBCFResult, HurdleBCFResult resolve from pytyche.bcf.config."""
    from pytyche.bcf.config import (  # noqa: F401
        BinaryBCFResult,
        ContinuousBCFResult,
        HurdleBCFResult,
    )


def test_new_names_importable_from_top_level_pytyche() -> None:
    """ContinuousBCFResult, BinaryBCFResult, HurdleBCFResult resolve from top-level pytyche."""
    import pytyche

    assert hasattr(pytyche, "ContinuousBCFResult"), (
        "pytyche.ContinuousBCFResult not found"
    )
    assert hasattr(pytyche, "BinaryBCFResult"), (
        "pytyche.BinaryBCFResult not found"
    )
    assert hasattr(pytyche, "HurdleBCFResult"), (
        "pytyche.HurdleBCFResult not found"
    )


def test_new_names_are_dataclasses() -> None:
    """The three new-named classes are frozen dataclasses."""
    from pytyche.bcf.config import BinaryBCFResult, ContinuousBCFResult, HurdleBCFResult

    for cls in (ContinuousBCFResult, BinaryBCFResult, HurdleBCFResult):
        assert dataclasses.is_dataclass(cls), f"{cls.__name__} must be a dataclass"
        # __dataclass_params__ is a real runtime attribute absent from typeshed
        params = getattr(cls, "__dataclass_params__")  # noqa: B009
        assert params.frozen is True, f"{cls.__name__} must be frozen=True"


# ---------------------------------------------------------------------------
# 2. Old alias names fire DeprecationWarning
# ---------------------------------------------------------------------------


def test_old_config_module_alias_continuous_warns() -> None:
    """Accessing pytyche.bcf.config.ContinuousGPUBCFResult fires DeprecationWarning and returns ContinuousBCFResult."""
    import pytyche.bcf.config as config_mod
    from pytyche.bcf.config import ContinuousBCFResult

    with pytest.warns(DeprecationWarning, match="ContinuousBCFResult"):
        alias = config_mod.ContinuousGPUBCFResult
    assert alias is ContinuousBCFResult


def test_old_config_module_alias_binary_warns() -> None:
    """Accessing pytyche.bcf.config.BinaryGPUBCFResult fires DeprecationWarning and returns BinaryBCFResult."""
    import pytyche.bcf.config as config_mod
    from pytyche.bcf.config import BinaryBCFResult

    with pytest.warns(DeprecationWarning, match="BinaryBCFResult"):
        alias = config_mod.BinaryGPUBCFResult
    assert alias is BinaryBCFResult


def test_old_config_module_alias_joint_warns() -> None:
    """Accessing pytyche.bcf.config.JointGPUBCFResult fires DeprecationWarning and returns HurdleBCFResult."""
    import pytyche.bcf.config as config_mod
    from pytyche.bcf.config import HurdleBCFResult

    with pytest.warns(DeprecationWarning, match="HurdleBCFResult"):
        alias = config_mod.JointGPUBCFResult
    assert alias is HurdleBCFResult


def test_import_old_continuous_name_warns() -> None:
    """from pytyche.bcf.config import ContinuousGPUBCFResult fires DeprecationWarning."""
    # The module __getattr__ is invoked during `from ... import X` too.
    with pytest.warns(DeprecationWarning):
        from pytyche.bcf.config import ContinuousGPUBCFResult  # noqa: F401


def test_import_old_binary_name_warns() -> None:
    """from pytyche.bcf.config import BinaryGPUBCFResult fires DeprecationWarning."""
    with pytest.warns(DeprecationWarning):
        from pytyche.bcf.config import BinaryGPUBCFResult  # noqa: F401


def test_import_old_joint_name_warns() -> None:
    """from pytyche.bcf.config import JointGPUBCFResult fires DeprecationWarning."""
    with pytest.warns(DeprecationWarning):
        from pytyche.bcf.config import JointGPUBCFResult  # noqa: F401


def test_old_top_level_joint_alias_warns() -> None:
    """Accessing pytyche.JointGPUBCFResult fires DeprecationWarning and returns HurdleBCFResult."""
    import pytyche
    from pytyche.bcf.config import HurdleBCFResult

    with pytest.warns(DeprecationWarning, match="HurdleBCFResult"):
        alias = pytyche.JointGPUBCFResult
    assert alias is HurdleBCFResult


def test_old_top_level_continuous_alias_warns() -> None:
    """Accessing pytyche.ContinuousGPUBCFResult fires DeprecationWarning and returns ContinuousBCFResult."""
    import pytyche
    from pytyche.bcf.config import ContinuousBCFResult

    with pytest.warns(DeprecationWarning, match="ContinuousBCFResult"):
        alias = pytyche.ContinuousGPUBCFResult
    assert alias is ContinuousBCFResult


def test_old_top_level_binary_alias_warns() -> None:
    """Accessing pytyche.BinaryGPUBCFResult fires DeprecationWarning and returns BinaryBCFResult."""
    import pytyche
    from pytyche.bcf.config import BinaryBCFResult

    with pytest.warns(DeprecationWarning, match="BinaryBCFResult"):
        alias = pytyche.BinaryGPUBCFResult
    assert alias is BinaryBCFResult


# ---------------------------------------------------------------------------
# 3. New fields exist and have correct properties
# ---------------------------------------------------------------------------


def test_continuous_bcf_result_has_observed_field() -> None:
    """ContinuousBCFResult has an 'observed' field that is kw_only with default None."""
    from pytyche.bcf.config import ContinuousBCFResult

    field_map = {f.name: f for f in dataclasses.fields(ContinuousBCFResult)}
    assert "observed" in field_map, "ContinuousBCFResult missing 'observed' field"
    f = field_map["observed"]
    assert f.kw_only is True, "'observed' must be kw_only=True"
    assert f.default is None, "'observed' default must be None"


def test_continuous_bcf_result_has_is_calibrated_field() -> None:
    """ContinuousBCFResult has an 'is_calibrated' field that is kw_only with default False."""
    from pytyche.bcf.config import ContinuousBCFResult

    field_map = {f.name: f for f in dataclasses.fields(ContinuousBCFResult)}
    assert "is_calibrated" in field_map, "ContinuousBCFResult missing 'is_calibrated' field"
    f = field_map["is_calibrated"]
    assert f.kw_only is True, "'is_calibrated' must be kw_only=True"
    assert f.default is False, "'is_calibrated' default must be False"


def test_binary_bcf_result_has_observed_field() -> None:
    """BinaryBCFResult has an 'observed' field that is kw_only with default None."""
    from pytyche.bcf.config import BinaryBCFResult

    field_map = {f.name: f for f in dataclasses.fields(BinaryBCFResult)}
    assert "observed" in field_map, "BinaryBCFResult missing 'observed' field"
    f = field_map["observed"]
    assert f.kw_only is True, "'observed' must be kw_only=True"
    assert f.default is None, "'observed' default must be None"


def test_binary_bcf_result_has_is_calibrated_field() -> None:
    """BinaryBCFResult has an 'is_calibrated' field that is kw_only with default False."""
    from pytyche.bcf.config import BinaryBCFResult

    field_map = {f.name: f for f in dataclasses.fields(BinaryBCFResult)}
    assert "is_calibrated" in field_map, "BinaryBCFResult missing 'is_calibrated' field"
    f = field_map["is_calibrated"]
    assert f.kw_only is True, "'is_calibrated' must be kw_only=True"
    assert f.default is False, "'is_calibrated' default must be False"


def test_hurdle_bcf_result_has_observed_field() -> None:
    """HurdleBCFResult has an 'observed' field that is kw_only with default None."""
    from pytyche.bcf.config import HurdleBCFResult

    field_map = {f.name: f for f in dataclasses.fields(HurdleBCFResult)}
    assert "observed" in field_map, "HurdleBCFResult missing 'observed' field"
    f = field_map["observed"]
    assert f.kw_only is True, "'observed' must be kw_only=True"
    assert f.default is None, "'observed' default must be None"


def test_hurdle_bcf_result_has_is_calibrated_field() -> None:
    """HurdleBCFResult has an 'is_calibrated' field that is kw_only with default False."""
    from pytyche.bcf.config import HurdleBCFResult

    field_map = {f.name: f for f in dataclasses.fields(HurdleBCFResult)}
    assert "is_calibrated" in field_map, "HurdleBCFResult missing 'is_calibrated' field"
    f = field_map["is_calibrated"]
    assert f.kw_only is True, "'is_calibrated' must be kw_only=True"
    assert f.default is False, "'is_calibrated' default must be False"


def test_hurdle_bcf_result_has_pooling_field() -> None:
    """HurdleBCFResult has a 'pooling' field that is kw_only with NO default (required)."""
    from pytyche.bcf.config import HurdleBCFResult

    field_map = {f.name: f for f in dataclasses.fields(HurdleBCFResult)}
    assert "pooling" in field_map, "HurdleBCFResult missing 'pooling' field"
    f = field_map["pooling"]
    assert f.kw_only is True, "'pooling' must be kw_only=True"
    assert f.default is dataclasses.MISSING, (
        "'pooling' must have no default (caller must always populate)"
    )
    assert f.default_factory is dataclasses.MISSING, (  # type: ignore[misc]
        "'pooling' must have no default_factory"
    )


def test_continuous_bcf_result_no_pooling_field() -> None:
    """ContinuousBCFResult does NOT have a 'pooling' field."""
    from pytyche.bcf.config import ContinuousBCFResult

    field_names = {f.name for f in dataclasses.fields(ContinuousBCFResult)}
    assert "pooling" not in field_names, (
        "ContinuousBCFResult must not have 'pooling' — it belongs only on HurdleBCFResult"
    )


def test_binary_bcf_result_no_pooling_field() -> None:
    """BinaryBCFResult does NOT have a 'pooling' field."""
    from pytyche.bcf.config import BinaryBCFResult

    field_names = {f.name for f in dataclasses.fields(BinaryBCFResult)}
    assert "pooling" not in field_names, (
        "BinaryBCFResult must not have 'pooling' — it belongs only on HurdleBCFResult"
    )


# ---------------------------------------------------------------------------
# 4. HurdleBCFResult: pooling is required (no default) — TypeError without it
# ---------------------------------------------------------------------------


def test_hurdle_construction_requires_pooling() -> None:
    """Constructing HurdleBCFResult without pooling= raises TypeError.

    Build the minimal required kwargs from the field list, omitting
    only 'pooling'. Assert TypeError is raised.
    """
    from pytyche.bcf.config import HurdleBCFResult

    # Build minimal positional/required fields
    fields = dataclasses.fields(HurdleBCFResult)

    # Collect only fields that have no default (required positional fields)
    # excluding kw_only fields (observed, is_calibrated, pooling)
    required_kwargs: dict = {}
    for f in fields:
        if f.kw_only:
            # Skip all kw_only fields — we'll add some back below
            continue
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
            # Required positional field — provide a dummy value
            required_kwargs[f.name] = _dummy_value_for_field(f)

    # Add kw_only fields with defaults, but NOT pooling
    for f in fields:
        if f.kw_only and f.name != "pooling":
            if f.default is not dataclasses.MISSING:
                required_kwargs[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                required_kwargs[f.name] = f.default_factory()  # type: ignore[misc]

    # Attempt construction without pooling — should raise TypeError
    with pytest.raises(TypeError):
        HurdleBCFResult(**required_kwargs)


def test_hurdle_construction_succeeds_with_pooling_joint() -> None:
    """Constructing HurdleBCFResult with pooling='joint' succeeds."""
    from pytyche.bcf.config import HurdleBCFResult

    fields = dataclasses.fields(HurdleBCFResult)
    kwargs: dict = {}
    for f in fields:
        if f.kw_only:
            if f.name == "pooling":
                kwargs["pooling"] = "joint"
            elif f.default is not dataclasses.MISSING:
                kwargs[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                kwargs[f.name] = f.default_factory()  # type: ignore[misc]
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
            kwargs[f.name] = _dummy_value_for_field(f)

    result = HurdleBCFResult(**kwargs)
    assert result.pooling == "joint"
    assert result.is_calibrated is False
    assert result.observed is None


# ---------------------------------------------------------------------------
# Helper — dummy values by field annotation
# ---------------------------------------------------------------------------


def _dummy_value_for_field(f: dataclasses.Field) -> object:  # type: ignore[type-arg]
    """Return a plausible dummy value for a required HurdleBCFResult field."""
    type_str = str(f.type)
    if "ndarray" in type_str:
        return np.zeros(1, dtype=np.float32)
    if type_str == "float":
        return 0.0
    if type_str == "int":
        return 1
    if type_str == "bool":
        return False
    # For complex types (Any | None, etc.) return None
    return None
