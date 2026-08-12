"""Shared vocabulary for the latent PersonModel dimensions.

Milestone 1 works with a small, fixed set of "core dimensions" rather than an
open-ended trait vocabulary. This keeps the deterministic MockLLM tractable
and keeps the resolution curve (docs/evaluation.md) interpretable: every
hypothesis key below is directly testable against held-out scenarios tagged
with the same dimension in ``app.scenarios.library``.

A real LLM provider is free to (and eventually should) discover additional,
open-ended conditional rules beyond this list -- see docs/architecture.md,
"Beyond the core dimensions".
"""

from __future__ import annotations

CORE_DIMENSIONS: list[str] = [
    "autonomy_preference",
    "fairness_sensitivity",
    "conflict_directness",
    "uncertainty_tolerance",
    "novelty_preference",
    "risk_tolerance",
]

DIMENSION_DESCRIPTIONS: dict[str, str] = {
    "autonomy_preference": (
        "prioritizes independent action and personal freedom over deference to others"
    ),
    "fairness_sensitivity": (
        "responds strongly when contribution, credit, or treatment feels unequal"
    ),
    "conflict_directness": (
        "confronts disagreement directly rather than avoiding or softening it"
    ),
    "uncertainty_tolerance": (
        "remains comfortable making decisions without complete information"
    ),
    "novelty_preference": (
        "seeks new experiences and change over stability and routine"
    ),
    "risk_tolerance": (
        "willing to accept downside risk in exchange for potential upside"
    ),
}

assert set(DIMENSION_DESCRIPTIONS) == set(CORE_DIMENSIONS)
