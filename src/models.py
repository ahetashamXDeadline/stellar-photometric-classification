"""Model factory functions matching the SDSS17 experimental configurations."""

from __future__ import annotations

from typing import Any

from src.config import SEED


def build_decision_tree(max_depth: int = 3, random_state: int = SEED) -> Any:
    """Build the interpretable baseline Decision Tree classifier."""
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)


def build_random_forest(
    n_estimators: int = 100,
    random_state: int = SEED,
    n_jobs: int = -1,
) -> Any:
    """Build the 100-tree bagging Random Forest classifier."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def build_xgboost(
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 5,
    random_state: int = SEED,
) -> Any:
    """Build the multi-class XGBoost classifier."""
    import xgboost as xgb

    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
        eval_metric="mlogloss",
    )


def build_mlp_deep(max_iter: int = 500, random_state: int = SEED) -> Any:
    """Build the deep-and-narrow MLP (32, 32, 32) classifier."""
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=(32, 32, 32),
        max_iter=max_iter,
        activation="relu",
        random_state=random_state,
    )


def build_mlp_wide(max_iter: int = 500, random_state: int = SEED) -> Any:
    """Build the shallow-and-wide MLP (128,) classifier."""
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=(128,),
        max_iter=max_iter,
        activation="relu",
        random_state=random_state,
    )
