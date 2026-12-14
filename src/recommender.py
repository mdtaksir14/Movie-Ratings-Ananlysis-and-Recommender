"""Unified Movie Recommendation Engine integrating CF models, DBMS, and DSA II."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import pandas as pd

from src.data_preprocessing import DatasetBundle, prepare_dataset
from src.database import DEFAULT_DB_PATH, MovieDatabase
from src.item_based import ItemBasedCF
from src.user_based import UserBasedCF

RecommendationMethod = Literal["user_based", "item_based", "hybrid"]


class MovieRecommenderEngine:
    """Orchestrates preprocessing, SQLite persistence, and User/Item CF models."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        db_path: str | Path = DEFAULT_DB_PATH,
        k_neighbors: int = 30,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.db_path = Path(db_path)
        self.k_neighbors = k_neighbors

        self.bundle: DatasetBundle = prepare_dataset(self.data_dir)
        self.db: MovieDatabase = MovieDatabase(self.db_path)
        self.db.populate_from_bundle(self.bundle, overwrite=False)

        self.user_cf: UserBasedCF = UserBasedCF(
            k_neighbors=self.k_neighbors, min_support=3
        ).fit(self.bundle.ratings, self.bundle.movies)

        self.item_cf: ItemBasedCF = ItemBasedCF(
            k_neighbors=self.k_neighbors, min_support=2, min_movie_ratings=10
        ).fit(self.bundle.ratings, self.bundle.movies)

    def validate_user_id(self, user_id: int) -> int:
        """Validate that `user_id` is a known integer user ID."""
        if isinstance(user_id, bool):
            raise ValueError("user_id must be an integer, not a boolean.")
        try:
            uid = int(user_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid user_id={user_id!r}. Expected an integer.") from exc

        if uid not in self.bundle.user_to_idx:
            valid_ids = sorted(self.bundle.user_to_idx.keys())
            raise ValueError(
                f"User ID {uid} not found. Valid user IDs span {valid_ids[0]} to {valid_ids[-1]}."
            )
        return uid

    def analyze_user_preferences(self, user_id: int) -> Dict[str, object]:
        """Analyze a user's historical ratings, favorite genres, and top-rated movies."""
        uid = self.validate_user_id(user_id)
        history_df = self.db.get_user_rating_history(uid, limit=5000)

        genre_counts: Dict[str, int] = {}
        genre_rating_sums: Dict[str, float] = {}
        for row in history_df.itertuples(index=False):
            for genre in str(row.genres).split("|"):
                if genre == "(no genres listed)":
                    continue
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
                genre_rating_sums[genre] = genre_rating_sums.get(genre, 0.0) + float(
                    row.rating
                )

        genre_rows = [
            {
                "genre": g,
                "movies_rated": cnt,
                "avg_rating": round(genre_rating_sums[g] / cnt, 2),
            }
            for g, cnt in genre_counts.items()
        ]
        # Sort genres by frequency then average rating
        genre_rows.sort(key=lambda r: (r["movies_rated"], r["avg_rating"]), reverse=True)

        summary = self.db.get_user_summary(uid) or {}
        return {
            "user_id": uid,
            "rating_count": int(summary.get("rating_count", len(history_df))),
            "avg_rating": round(float(summary.get("avg_rating", history_df["rating"].mean())), 2),
            "top_genres": pd.DataFrame(genre_rows[:8]),
            "top_rated_movies": history_df.head(10),
            "full_history": history_df,
        }

    def recommend_movies(
        self,
        user_id: int,
        n: int = 5,
        method: RecommendationMethod = "item_based",
        persist: bool = True,
    ) -> pd.DataFrame:
        """Return Top-N personalized movie recommendations excluding already-rated items."""
        uid = self.validate_user_id(user_id)
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer.")

        already_rated = self.bundle.user_rated_movies.get(uid, set())

        if method == "user_based":
            recs = self.user_cf.recommend_movies(uid, n=n)
            algo_label = "user_based"
        elif method == "item_based":
            recs = self.item_cf.recommend_movies(uid, n=n)
            algo_label = "item_based"
        elif method == "hybrid":
            recs = self._recommend_hybrid(uid, n=n)
            algo_label = "hybrid"
        else:
            raise ValueError(
                f"Unknown method={method!r}. Choose 'user_based', 'item_based', or 'hybrid'."
            )

        # Defensive O(1) hash-set check guaranteeing no already-rated movies slip through
        if not recs.empty:
            recs = recs[~recs["movieId"].isin(already_rated)].head(n).reset_index(drop=True)
            recs.insert(0, "rank", range(1, len(recs) + 1))

        if persist and not recs.empty:
            self.db.save_recommendations(uid, algo_label, recs)

        return recs

    def _recommend_hybrid(self, user_id: int, n: int = 5) -> pd.DataFrame:
        """Blend User-Based and Item-Based predictions for balanced personalization."""
        u_recs = self.user_cf.recommend_movies(user_id, n=max(n * 4, 20))
        i_recs = self.item_cf.recommend_movies(user_id, n=max(n * 4, 20))

        candidate_ids = set(u_recs["movieId"].tolist()) | set(i_recs["movieId"].tolist())
        already_rated = self.bundle.user_rated_movies.get(user_id, set())
        candidate_ids -= already_rated

        rows = []
        for mid in candidate_ids:
            u_pred = self.user_cf.predict_rating(user_id, mid)
            i_pred = self.item_cf.predict_rating(user_id, mid)
            blended = 0.45 * u_pred + 0.55 * i_pred
            meta = self.bundle.movie_info.get(
                mid, {"title": f"Movie #{mid}", "genres": "Unknown"}
            )
            rows.append(
                {
                    "movieId": int(mid),
                    "title": meta["title"],
                    "genres": meta["genres"],
                    "predicted_rating": round(float(blended), 3),
                    "user_cf_pred": round(float(u_pred), 3),
                    "item_cf_pred": round(float(i_pred), 3),
                }
            )

        rows.sort(key=lambda r: r["predicted_rating"], reverse=True)
        return pd.DataFrame(rows[:n])

    def compare_approaches(
        self, user_id: int, n: int = 5, persist: bool = True
    ) -> Dict[str, object]:
        """Generate User-Based and Item-Based Top-N lists and compute set overlap."""
        uid = self.validate_user_id(user_id)
        user_recs = self.recommend_movies(uid, n=n, method="user_based", persist=persist)
        item_recs = self.recommend_movies(uid, n=n, method="item_based", persist=persist)

        user_ids = set(user_recs["movieId"].tolist()) if not user_recs.empty else set()
        item_ids = set(item_recs["movieId"].tolist()) if not item_recs.empty else set()
        overlap_ids = user_ids & item_ids

        return {
            "user_id": uid,
            "user_based": user_recs,
            "item_based": item_recs,
            "overlap_movie_ids": sorted(overlap_ids),
            "overlap_count": len(overlap_ids),
            "similar_users": self.user_cf.get_similar_users(uid, k=5),
        }


_DEFAULT_ENGINE: Optional[MovieRecommenderEngine] = None


def get_engine(
    data_dir: str | Path = "data",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> MovieRecommenderEngine:
    """Return a cached singleton MovieRecommenderEngine instance."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = MovieRecommenderEngine(data_dir=data_dir, db_path=db_path)
    return _DEFAULT_ENGINE


def recommend_movies(
    user_id: int,
    n: int = 5,
    method: RecommendationMethod = "item_based",
    persist: bool = True,
) -> pd.DataFrame:
    """Top-level required API: recommend Top-N personalized movies for `user_id`."""
    engine = get_engine()
    return engine.recommend_movies(user_id=user_id, n=n, method=method, persist=persist)


if __name__ == "__main__":
    engine = get_engine()
    prefs = engine.analyze_user_preferences(1)
    print(f"User 1 -> Rated {prefs['rating_count']} movies, avg={prefs['avg_rating']}")
    print("Top genres for User 1:")
    print(prefs["top_genres"].head(5).to_string(index=False))

    comparison = engine.compare_approaches(1, n=5)
    print("\nUser-Based Top 5:")
    print(comparison["user_based"].to_string(index=False))
    print("\nItem-Based Top 5:")
    print(comparison["item_based"].to_string(index=False))
    print(f"\nOverlap count: {comparison['overlap_count']}")
    print("Database stats after persisting recommendations:", engine.db.get_database_stats())
