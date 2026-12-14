"""Train/test evaluation for User-Based and Item-Based Collaborative Filtering."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from src.data_preprocessing import prepare_dataset, train_test_split_ratings
from src.item_based import ItemBasedCF
from src.user_based import UserBasedCF


def compute_rmse_mae(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[float, float]:
    """Compute Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE)."""
    errors = y_true - y_pred
    rmse = float(math.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return rmse, mae


def evaluate_ranking_metrics(
    model: UserBasedCF | ItemBasedCF,
    test_df: pd.DataFrame,
    k: int = 5,
    relevance_threshold: float = 4.0,
) -> Tuple[float, float, int]:
    """Compute mean Precision@K and Recall@K over full-catalog recommendations.

    A test item is considered relevant if its true rating >= `relevance_threshold`.
    Only users with at least one relevant item in `test_df` are included.
    """
    relevant_by_user: Dict[int, Set[int]] = {}
    for row in test_df.itertuples(index=False):
        if float(row.rating) >= relevance_threshold:
            relevant_by_user.setdefault(int(row.userId), set()).add(int(row.movieId))

    precisions: List[float] = []
    recalls: List[float] = []

    for uid, relevant_items in relevant_by_user.items():
        try:
            recs = model.recommend_movies(uid, n=k)
        except ValueError:
            continue
        if recs.empty:
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        recommended_ids = set(recs["movieId"].astype(int).tolist())
        hits = len(recommended_ids & relevant_items)
        precisions.append(hits / float(k))
        recalls.append(hits / float(len(relevant_items)))

    if not precisions:
        return 0.0, 0.0, 0

    return (
        float(np.mean(precisions)),
        float(np.mean(recalls)),
        len(precisions),
    )


def evaluate_models(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    k_neighbors: int = 30,
    top_k: int = 5,
    relevance_threshold: float = 4.0,
) -> Dict[str, object]:
    """Split ratings without data leakage, train both CF models, and compare metrics."""
    train_df, test_df = train_test_split_ratings(
        ratings_df, test_size=test_size, random_state=random_state
    )

    models = {
        "User-Based CF": UserBasedCF(k_neighbors=k_neighbors, min_support=3),
        "Item-Based CF": ItemBasedCF(
            k_neighbors=k_neighbors, min_support=2, min_movie_ratings=10
        ),
    }

    y_true = test_df["rating"].to_numpy(dtype=float)
    results: List[Dict[str, object]] = []

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(train_df, movies_df)
        fit_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = np.array(
            [
                model.predict_rating(int(r.userId), int(r.movieId))
                for r in test_df.itertuples(index=False)
            ],
            dtype=float,
        )
        rmse, mae = compute_rmse_mae(y_true, y_pred)
        precision_k, recall_k, eval_users = evaluate_ranking_metrics(
            model, test_df, k=top_k, relevance_threshold=relevance_threshold
        )
        eval_seconds = time.perf_counter() - t1

        results.append(
            {
                "model": name,
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                f"precision@{top_k}": round(precision_k, 4),
                f"recall@{top_k}": round(recall_k, 4),
                "evaluated_users": eval_users,
                "fit_seconds": round(fit_seconds, 2),
                "eval_seconds": round(eval_seconds, 2),
            }
        )

    return {
        "split": {
            "train_ratings": int(len(train_df)),
            "test_ratings": int(len(test_df)),
            "test_size": test_size,
            "random_state": random_state,
            "relevance_threshold": relevance_threshold,
            "top_k": top_k,
        },
        "metrics": results,
    }


def save_evaluation_report(
    report: Dict[str, object],
    output_path: str | Path = "data/evaluation_results.json",
) -> Path:
    """Persist evaluation metrics to JSON for fast dashboard loading."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    bundle = prepare_dataset("data")
    report = evaluate_models(bundle.ratings, bundle.movies)
    out = save_evaluation_report(report)
    print(f"Saved evaluation report to {out}")
    print("Split:", report["split"])
    print(pd.DataFrame(report["metrics"]).to_string(index=False))
