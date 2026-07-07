"""Ensemble models for trend classification."""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier


def build_random_forest(**kwargs) -> RandomForestClassifier:
    """Create a RandomForest classifier for Up/Down trend prediction."""
    defaults = {"n_estimators": 100, "max_depth": 10, "random_state": 42, "n_jobs": -1}
    defaults.update(kwargs)
    return RandomForestClassifier(**defaults)


def build_gradient_boosting(**kwargs) -> GradientBoostingClassifier:
    """Create a GradientBoosting classifier."""
    defaults = {"n_estimators": 100, "max_depth": 5, "random_state": 42}
    defaults.update(kwargs)
    return GradientBoostingClassifier(
        n_estimators=defaults.get("n_estimators", 100),
        max_depth=defaults.get("max_depth", 5),
        random_state=defaults.get("random_state", 42),
    )
