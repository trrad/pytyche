"""Contract tests for ``pt.check_setup()`` / ``SetupReport`` and the
no-CUDA warn-once fit hook.

Spec: sequential-experiment-api delta, requirements "pt.check_setup returns
a SetupReport" and "Auto-warn-once on no-CUDA at first fit".

Content-not-format (owner ruling 2026-06-11): warning/message tests pin the
CATEGORY, once-per-process semantics, and suppression switching — never
message substrings. ``recommended_install`` is pinned None vs non-empty,
not its wording.
"""

from __future__ import annotations

import dataclasses
import warnings

import pytest

import pytyche as pt
import pytyche.setup as pytyche_setup

SUPPRESS_VAR = "PYTYCHE_SUPPRESS_GPU_WARNING"


@dataclasses.dataclass(frozen=True)
class _FakeDevice:
    platform: str

    def __str__(self) -> str:
        return f"FakeDevice({self.platform})"


@pytest.fixture
def cpu_only(monkeypatch):
    """Make the setup module see a CPU-only JAX runtime."""
    monkeypatch.setattr(pytyche_setup, "_devices", lambda: [_FakeDevice("cpu")])


@pytest.fixture
def cuda_present(monkeypatch):
    """Make the setup module see a CUDA device."""
    monkeypatch.setattr(
        pytyche_setup,
        "_devices",
        lambda: [_FakeDevice("cpu"), _FakeDevice("gpu")],
    )


@pytest.fixture
def warn_armed(monkeypatch):
    """Reset the warn-once flag and un-suppress (conftest suppresses suite-wide)."""
    monkeypatch.delenv(SUPPRESS_VAR, raising=False)
    monkeypatch.setattr(pytyche_setup, "_warned", False)


# ---------------------------------------------------------------------------
# pt.check_setup() → SetupReport
# ---------------------------------------------------------------------------


def test_check_setup_is_reachable_from_top_level():
    assert pt.check_setup is pytyche_setup.check_setup
    assert pt.SetupReport is pytyche_setup.SetupReport
    assert "check_setup" in pt.__all__
    assert "SetupReport" in pt.__all__


def test_check_setup_returns_setup_report_with_documented_fields(capsys):
    report = pt.check_setup()

    assert isinstance(report, pt.SetupReport)
    assert isinstance(report.pytyche_version, str) and report.pytyche_version
    assert isinstance(report.jax_devices, list) and report.jax_devices
    assert all(isinstance(d, str) for d in report.jax_devices)
    assert isinstance(report.cuda_available, bool)
    assert isinstance(report.bartz_version, str) and report.bartz_version
    assert isinstance(report.calibration_registry, list)
    # Prints a human-readable summary for notebook / interactive use.
    assert capsys.readouterr().out.strip()


def test_recommended_install_is_none_when_cuda_present(cuda_present, capsys):
    report = pt.check_setup()
    assert report.cuda_available is True
    assert report.recommended_install is None


def test_recommended_install_populated_when_no_cuda(cpu_only, capsys):
    report = pt.check_setup()
    assert report.cuda_available is False
    assert isinstance(report.recommended_install, str)
    assert report.recommended_install.strip()


def test_setup_report_is_frozen(capsys):
    report = pt.check_setup()
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.cuda_available = True  # type: ignore[misc]


def test_calibration_registry_is_empty_when_no_artifacts_bundled(capsys):
    # This change ships the registry plumbing and an EMPTY data directory;
    # the first shipped artifact is the calibration track's deliverable.
    assert pt.check_setup().calibration_registry == []


def test_calibration_registry_lists_bundled_artifact_names(
    tmp_path, monkeypatch, capsys
):
    (tmp_path / "clustered_realistic_v1.json").write_text("{}")
    (tmp_path / "another_artifact.json").write_text("{}")
    (tmp_path / ".gitkeep").write_text("")
    monkeypatch.setattr(pytyche_setup, "_calibration_data_root", lambda: tmp_path)

    registry = pt.check_setup().calibration_registry

    assert registry == ["another_artifact", "clustered_realistic_v1"]


def test_check_setup_is_idempotent_and_never_warns(cpu_only, warn_armed, capsys):
    # check_setup REPORTS the missing GPU (recommended_install); only fit
    # entries warn. Two calls: equal reports, a printed summary each time,
    # no warnings even on a CPU-only, un-suppressed runtime.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = pt.check_setup()
        out_first = capsys.readouterr().out
        second = pt.check_setup()
        out_second = capsys.readouterr().out

    assert first == second
    assert out_first.strip() and out_second.strip()
    assert caught == []


# ---------------------------------------------------------------------------
# Auto-warn-once on no-CUDA at first fit
# ---------------------------------------------------------------------------


def test_warn_hook_emits_userwarning_once(cpu_only, warn_armed):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pytyche_setup._warn_if_no_cuda()

    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)

    with warnings.catch_warnings(record=True) as caught_again:
        warnings.simplefilter("always")
        pytyche_setup._warn_if_no_cuda()

    assert caught_again == []


def test_warn_hook_suppressed_by_env_var(cpu_only, monkeypatch):
    monkeypatch.setattr(pytyche_setup, "_warned", False)
    monkeypatch.setenv(SUPPRESS_VAR, "1")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pytyche_setup._warn_if_no_cuda()

    assert caught == []


def test_warn_hook_never_warns_with_cuda_present(cuda_present, warn_armed):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            pytyche_setup._warn_if_no_cuda()

    assert caught == []


@pytest.mark.statistical
def test_fit_warns_once_on_no_cuda_runtime(warn_armed, monkeypatch):
    # End-to-end wiring: a real (tiny) fit through the public entry emits the
    # warning exactly once across two fits. Only the hook's device probe is
    # faked CPU-only — the fit itself runs on whatever JAX is present.
    monkeypatch.setattr(pytyche_setup, "_devices", lambda: [_FakeDevice("cpu")])

    from pytyche.generators.core import generate_v2_core

    config, _ = pt.TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor", effect_scale=1.0, seed=7, n_visitors=200
    )
    observed, _truth = generate_v2_core(config)

    def tiny_fit():
        return pt.fit_continuous_bcf(
            observed,
            seed=0,
            num_burnin=10,
            num_mcmc=10,
            num_trees_mu=8,
            num_trees_tau=4,
            num_chains=1,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tiny_fit()
        tiny_fit()

    no_cuda = [w for w in caught if issubclass(w.category, pytyche_setup.NoCudaWarning)]
    assert len(no_cuda) == 1
    assert issubclass(no_cuda[0].category, UserWarning)
