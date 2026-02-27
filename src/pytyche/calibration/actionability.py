"""
Actionability classification for discovered segments.

A segment is 'deployable' if all keys in its feature_rules are present as
attribute keys in the segment registry. Otherwise it is 'analysis_only'.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pytyche.contracts import SegmentResult
from pytyche.segments.schema import load_definitions

logger = logging.getLogger(__name__)


def classify_segment_actionability(
    segment: SegmentResult,
    registry_path: Path,
) -> Literal["deployable", "analysis_only"]:
    """Classify a segment as 'deployable' or 'analysis_only'.

    Loads the segment registry from registry_path via load_definitions() and
    checks whether every key in segment.feature_rules is present as a registry
    attribute key.

    Returns 'deployable' if all feature_rules keys are known registry attributes.
    Returns 'analysis_only' if any key is absent, and logs an explanation.
    """
    definitions = load_definitions(registry_path)
    known_keys = {defn.key for defn in definitions}

    unknown_keys = set(segment.feature_rules.keys()) - known_keys
    if unknown_keys:
        logger.info(
            "Segment '%s' is analysis_only: feature_rules contain keys not in the "
            "segment registry: %s",
            segment.description,
            sorted(unknown_keys),
        )
        return "analysis_only"

    return "deployable"
