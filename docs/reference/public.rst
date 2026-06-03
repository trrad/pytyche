Public API
==========

The curated public surface — modules pytyche commits to as stable.
The full module tree (including internal helpers and extender hooks)
lives under :doc:`internal`.

Start here
----------

pytyche.bcf.hurdle.compose
~~~~~~~~~~~~~~~~~~~~~~~~~~

**Most users only need this.** ``fit_hurdle_bcf`` composes the binary
participation channel and the continuous magnitude channel into a
single joint hurdle posterior over the per-visitor CATE — the
canonical entry point for zero-inflated outcomes.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.bcf.hurdle.compose

Multi-round / adaptive enrichment
---------------------------------

pytyche.target.sequential
~~~~~~~~~~~~~~~~~~~~~~~~~

Sequential targeting via Thompson allocation — the multi-round loop
driver. Consumes a fitted BCF posterior plus a policy-tree
segmentation, recalibrates per the SBC corrections, and produces the
next round's per-segment propensities (clipped for controls
retention). The interpretability surface stakeholders read off.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.target.sequential

Calibration
-----------

pytyche.calibrate
~~~~~~~~~~~~~~~~~

Simulation-based calibration (SBC) plus isotonic R(p) recalibration.
The SBC harness, the layered correction stack, and the scorecard
machinery used to evaluate calibration quality — what makes "we're
90% confident" actually a 90% claim.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.calibrate.sbc
   pytyche.calibrate.layered
   pytyche.calibrate.scorecard

DGP generators (for power, SBC, and methodology)
------------------------------------------------

pytyche.generators
~~~~~~~~~~~~~~~~~~

Programmatic DGP generators — built-in scenarios + the sampling API
used to synthesize visitor-level data from a parameterized DGP. Same
machinery drives power simulations, SBC sweeps, and methodology
validation. Bring your own DGP or use ``TEMPLATES``.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.generators.api
   pytyche.generators.core
   pytyche.generators.scenarios

Contracts and diagnostics
-------------------------

pytyche.contracts
~~~~~~~~~~~~~~~~~

Honest-uncertainty contract types — ``ClaimLevel``, observed-vs-truth
records, and the shared dataclasses every fit and every calibration
artifact passes around. Read this module to understand what pytyche
promises (and refuses to promise) about its posterior outputs.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.contracts

pytyche.diagnostics.run_monitor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Operational resource monitoring — ``RunLog``, ``HWMonitor``, and
``ResourceSummary`` for capturing GPU / CPU / memory telemetry around
a fit. Useful for SBC sweep accounting and for surfacing the
wall-clock cost of a single fit.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.diagnostics.run_monitor

Lower-level building blocks
---------------------------

The single-channel fits below are exposed for power users / extenders
who want to drive the conversion and magnitude channels independently.
The canonical user path is ``fit_hurdle_bcf`` above; reach for these
only if you have a reason to.

pytyche.bcf.continuous
~~~~~~~~~~~~~~~~~~~~~~

GPU-accelerated continuous-outcome BCF — the regression channel of
the joint hurdle model, also usable stand-alone when the outcome is
continuous.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.bcf.continuous

pytyche.bcf.binary
~~~~~~~~~~~~~~~~~~

GPU-accelerated probit-link BCF — the participation channel of the
joint hurdle model, also usable stand-alone when the outcome is
binary.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   pytyche.bcf.binary
