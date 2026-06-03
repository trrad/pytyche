Public API
==========

The curated public surface — modules pytyche commits to as stable.
Reach for these first. The full module tree (including internal helpers
and extender hooks) lives under :doc:`internal`.

pytyche.bcf.continuous
----------------------

Phase 1 continuous BCF — the GPU-accelerated continuous-outcome BCF fit
used as the regression channel of the joint hurdle model and as a
stand-alone fit when the outcome is continuous.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.bcf.continuous

pytyche.bcf.binary
------------------

Phase 2 binary / probit BCF — the GPU-accelerated probit-link BCF fit
used as the participation channel of the joint hurdle model and as a
stand-alone fit when the outcome is binary.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.bcf.binary

pytyche.bcf.hurdle.compose
--------------------------

Phase 4 joint hurdle BCF — the canonical user entry point for
zero-inflated outcomes. ``fit_hurdle_bcf`` composes the binary
participation channel and the continuous magnitude channel into a
single hurdle posterior over the segment-level CATE.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.bcf.hurdle.compose

pytyche.calibrate
-----------------

Simulation-based calibration (SBC) plus isotonic R(p) recalibration.
Provides the SBC harness, the layered correction stack, and the
scorecard machinery used to evaluate calibration quality.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.calibrate.sbc
   pytyche.calibrate.layered
   pytyche.calibrate.scorecard

pytyche.target.sequential
-------------------------

Sequential targeting via Thompson allocation — the adaptive-enrichment
loop driver. Takes a fitted BCF posterior, allocates segments to the
next round based on posterior CATE uncertainty, and tracks the running
decision quality across rounds.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.target.sequential

pytyche.generators
------------------

Programmatic DGP generators — built-in scenarios for SBC sweeps and
tutorials. Exposes the scenario registry and the sampling API used to
synthesize visitor-level data from a parameterized DGP.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.generators.api
   pytyche.generators.core
   pytyche.generators.scenarios

pytyche.contracts
-----------------

The honest-uncertainty contract types — ``ClaimLevel``, observed-vs-truth
records, and the shared dataclasses every fit and every calibration
artifact passes around. Read this module to understand what pytyche
promises (and refuses to promise) about its posterior outputs.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.contracts

pytyche.diagnostics.run_monitor
-------------------------------

Operational resource monitoring — ``RunLog``, ``HWMonitor``, and
``ResourceSummary`` for capturing GPU / CPU / memory telemetry around
a fit. Useful for SBC sweep accounting and for surfacing the wall-clock
cost of a single fit.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.diagnostics.run_monitor
