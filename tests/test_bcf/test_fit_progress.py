"""Fit-path verbosity + honest-timing contracts (9a.3, D22).

Statistical tier — each test runs a real (tiny) joint hurdle fit.
Contracts:

- A default fit is SILENT on stdout. The library never prints uninvited;
  the pre-existing unconditional GFR/chunk prints are gone.
- ``progress=True`` reports to stderr (tqdm) and stdout stays silent.
- Recorded GFR per-sweep timings are honest: every sweep's wall-clock is
  measured after the device work completes (the async-dispatch artifact
  recorded 0.0s for every sweep after the first).

Content-not-format: nothing pins tqdm's bar layout — only which stream
carries it and that the silence contract holds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pytyche.bcf.hurdle import fit_hurdle_bcf
from pytyche.contracts import ObservedExperimentData, VariantData

pytestmark = pytest.mark.statistical

_P0, _P1 = 0.30, 0.36
_LOG_MU, _LOG_SIGMA = 2.0, 0.5

#: Small-but-estimable fit budget; diagnostic_interval divides both phases.
_TINY_FIT_KWARGS: dict[str, Any] = {
    "num_burnin": 100,
    "num_mcmc": 100,
    "diagnostic_interval": 50,
    "num_gfr_sweeps": 3,
    "num_trees_mu": 50,
    "num_trees_tau": 20,
}


def _tiny_observed(n_per_variant: int = 150, seed: int = 7):
    rng = np.random.default_rng(seed)
    variants = []
    for j, name in enumerate(("control", "treatment")):
        p = _P0 if j == 0 else _P1
        converted = rng.random(n_per_variant) < p
        revenue = np.where(
            converted,
            rng.lognormal(_LOG_MU, _LOG_SIGMA, size=n_per_variant),
            0.0,
        )
        df = pd.DataFrame(
            {
                "visitor_id": [
                    f"{name}_v{i}" for i in range(n_per_variant)
                ],
                "experiment_id": "exp-progress",
                "variant": name,
                "converted": converted,
                "revenue": revenue,
                "orders_count": converted.astype(np.int64),
                "sessions_count": np.ones(n_per_variant, dtype=np.int64),
                "age": rng.uniform(20.0, 60.0, size=n_per_variant).round(1),
                "device": rng.choice(["mobile", "desktop"], size=n_per_variant),
            }
        )
        variants.append(
            VariantData(
                name=name,
                visitors=df,
                n_visitors=n_per_variant,
                n_conversions=int(converted.sum()),
                total_revenue=float(revenue.sum()),
            )
        )
    return ObservedExperimentData(
        experiment_id="exp-progress",
        metric="revenue_per_visitor",
        variants=variants,
    )


class TestSilenceAndHonestTiming:
    def test_default_fit_is_silent_with_honest_gfr_timings(self, capsys):
        result = fit_hurdle_bcf(_tiny_observed(), seed=0, **_TINY_FIT_KWARGS)
        captured = capsys.readouterr()
        assert captured.out == ""

        assert result.phase_timing is not None
        sweeps = result.phase_timing["gfr_sweeps"]
        assert len(sweeps) == _TINY_FIT_KWARGS["num_gfr_sweeps"]
        # The async-dispatch artifact records 0.0 for sweeps 2+; honest
        # timing measures completed device work, which never rounds to
        # zero at this size.
        assert all(entry["seconds"] > 0.0 for entry in sweeps)


class TestProgressOptIn:
    def test_progress_reports_on_stderr_stdout_stays_silent(self, capsys):
        fit_hurdle_bcf(
            _tiny_observed(), seed=0, progress=True, **_TINY_FIT_KWARGS
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        # Both reportable phases are labeled on the progress stream —
        # the bar layout itself is unpinned.
        assert "GFR" in captured.err
        assert "MCMC" in captured.err
