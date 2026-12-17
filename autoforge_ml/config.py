"""Shared defaults for an AutoForge ML run.

This will become the single source of truth for user choices and automated
pipeline decisions in later phases.
"""

from dataclasses import dataclass


@dataclass
class RunConfig:
    """Settings that make a pipeline run repeatable."""

    random_seed: int = 42
    test_size: float = 0.20
    classification_unique_value_limit: int = 10
