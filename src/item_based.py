"""Item-Based Collaborative Filtering recommender using Adjusted Cosine Similarity."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ItemBasedCF:
    """Item-Based Collaborative Filtering using Adjusted Cosine Similarity.

    Adjusted Cosine Similarity subtracts each user's average rating before computing
    cosine similarity across item vectors, removing user leniency/strictness bias.
    Uses Hash Maps, Hash Sets, and Min-Heaps (`heapq`) for Top-K selection.
    """

    def __init__(
        self,
        k_neighbors: int = 30,
        min_support: int = 2,
        min_movie_ratings: int = 10,
    ) -> None:
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be at least 1.")
        self.k_neighbors = k_neighbors
        self.min_support = min_support
        self.min_movie_ratings = min_movie_ratings

        self.is_fitted = False
        self.global_mean: float = 0.0
        self.user_means: Dict[int, float] = {}
        self.movie_means: Dict[int, float] = {}
        self.movie_counts: Dict[int, int] = {}

        # Hash map mappings
        self.user_to_idx: Dict[int, int] = {}
        self.movie_to_idx: Dict[int, int] = {}
        self.idx_to_movie: Dict[int, int] = {}
        self.movie_info: Dict[int, Dict[str, object]] = {}

        # User rating histories (hash maps & hash sets)
        self.user_ratings: Dict[int, Dict[int, float]] = {}
        self.user_rated_set: Dict[int, Set[int]] = {}

        self.item_sim_matrix: Optional[np.ndarray] = None

    def fit(
        self, ratings_df: pd.DataFrame, movies_df: Optional[pd.DataFrame] = None
    ) -> "ItemBasedCF":
        """Fit item-item adjusted cosine similarity matrix from training ratings."""
        if ratings_df.empty:
            raise ValueError("Cannot fit ItemBasedCF on an empty ratings DataFrame.")

        self.global_mean = float(ratings_df["rating"].mean())
        self.user_means = ratings_df.groupby("userId")["rating"].mean().to_dict()
        movie_stats = ratings_df.groupby("movieId")["rating"].agg(["mean", "count"])
        self.movie_means = movie_stats["mean"].to_dict()
        self.movie_counts = movie_stats["count"].astype(int).to_dict()

        unique_users = sorted(ratings_df["userId"].unique().tolist())
        unique_movies = sorted(ratings_df["movieId"].unique().tolist())

        self.user_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
        self.movie_to_idx = {int(mid): idx for idx, mid in enumerate(unique_movies)}
        self.idx_to_movie = {idx: mid for mid, idx in self.movie_to_idx.items()}

        self.user_ratings = {}
        self.user_rated_set = {}

        rows: List[int] = []
        cols: List[int] = []
        adj_vals: List[float] = []

        for row in ratings_df.itertuples(index=False):
            uid = int(row.userId)
            mid = int(row.movieId)
            rating = float(row.rating)

            self.user_ratings.setdefault(uid, {})[mid] = rating
            self.user_rated_set.setdefault(uid, set()).add(mid)

            # Item-user matrix: rows=movies, cols=users
            rows.append(self.movie_to_idx[mid])
            cols.append(self.user_to_idx[uid])
            # Adjusted cosine: center by user mean
            adj_vals.append(rating - self.user_means[uid])

        if movies_df is not None:
            self.movie_info = {
                int(r.movieId): {"title": r.title, "genres": r.genres}
                for r in movies_df.itertuples(index=False)
            }

        item_user_matrix = csr_matrix(
            (adj_vals, (rows, cols)),
            shape=(len(unique_movies), len(unique_users)),
            dtype=np.float32,
        )
        # Compute item-item cosine similarity in float32 to stay lightweight
        self.item_sim_matrix = cosine_similarity(item_user_matrix, dense_output=True)
        np.fill_diagonal(self.item_sim_matrix, 0.0)
        self.is_fitted = True
        return self

    def _ensure_fitted(self) -> None:
        if not self.is_fitted or self.item_sim_matrix is None:
            raise RuntimeError("ItemBasedCF must be fitted before querying.")

    def get_similar_movies(
        self, movie_id: int, k: int = 10, min_ratings: int = 5
    ) -> List[Tuple[int, str, float]]:
        """Return Top-K movies most similar to `movie_id` using a Min-Heap."""
        self._ensure_fitted()
        if movie_id not in self.movie_to_idx:
            raise ValueError(f"Unknown movie_id={movie_id}.")

        m_idx = self.movie_to_idx[movie_id]
        sim_row = self.item_sim_matrix[m_idx]  # type: ignore[index]

        min_heap: List[Tuple[float, int]] = []
        for other_idx, score in enumerate(sim_row):
            if other_idx == m_idx or score <= 0.0:
                continue
            other_mid = self.idx_to_movie[other_idx]
            if self.movie_counts.get(other_mid, 0) < min_ratings:
                continue
            if len(min_heap) < k:
                heapq.heappush(min_heap, (float(score), other_mid))
            elif score > min_heap[0][0]:
                heapq.heapreplace(min_heap, (float(score), other_mid))

        results = []
        for score, mid in sorted(min_heap, key=lambda x: x[0], reverse=True):
            title = str(self.movie_info.get(mid, {}).get("title", f"Movie #{mid}"))
            results.append((mid, title, round(score, 4)))
        return results

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict rating for (user_id, movie_id) from user's most similar rated items."""
        self._ensure_fitted()
        user_mean = float(self.user_means.get(user_id, self.global_mean))
        if user_id not in self.user_ratings:
            return float(self.movie_means.get(movie_id, self.global_mean))
        if movie_id not in self.movie_to_idx:
            return user_mean

        target_idx = self.movie_to_idx[movie_id]
        target_mean = float(self.movie_means.get(movie_id, user_mean))
        sim_row = self.item_sim_matrix[target_idx]  # type: ignore[index]

        # Find top-K similar items that this user has rated via Min-Heap
        neighbor_heap: List[Tuple[float, int, float]] = []
        for rated_mid, user_rating in self.user_ratings[user_id].items():
            if rated_mid == movie_id or rated_mid not in self.movie_to_idx:
                continue
            rated_idx = self.movie_to_idx[rated_mid]
            sim = float(sim_row[rated_idx])
            if sim <= 0.0:
                continue
            if len(neighbor_heap) < self.k_neighbors:
                heapq.heappush(neighbor_heap, (sim, rated_mid, user_rating))
            elif sim > neighbor_heap[0][0]:
                heapq.heapreplace(neighbor_heap, (sim, rated_mid, user_rating))

        if not neighbor_heap:
            return float(np.clip(0.5 * target_mean + 0.5 * user_mean, 0.5, 5.0))

        weighted_sum = 0.0
        sim_sum = 0.0
        for sim, rated_mid, user_rating in neighbor_heap:
            rated_mean = self.movie_means.get(rated_mid, self.global_mean)
            weighted_sum += sim * (user_rating - rated_mean)
            sim_sum += abs(sim)

        if sim_sum == 0.0:
            return target_mean

        prediction = target_mean + (weighted_sum / sim_sum)
        return float(np.clip(prediction, 0.5, 5.0))

    def recommend_movies(
        self,
        user_id: int,
        n: int = 5,
        min_support: Optional[int] = None,
        min_movie_ratings: Optional[int] = None,
    ) -> pd.DataFrame:
        """Recommend Top-N unrated movies using user's liked items and a Min-Heap."""
        self._ensure_fitted()
        if n < 1:
            raise ValueError("n must be at least 1.")
        if user_id not in self.user_ratings:
            raise ValueError(f"User ID {user_id} was not found in the dataset.")

        support_threshold = self.min_support if min_support is None else min_support
        min_ratings_threshold = (
            self.min_movie_ratings
            if min_movie_ratings is None
            else min_movie_ratings
        )
        already_rated = self.user_rated_set.get(user_id, set())

        # Focus on items the user rated at or above their mean (or >= 3.5) as strong signals
        user_mean = self.user_means[user_id]
        anchor_items = [
            (mid, r)
            for mid, r in self.user_ratings[user_id].items()
            if r >= min(user_mean, 3.5)
        ]
        if not anchor_items:
            anchor_items = list(self.user_ratings[user_id].items())

        # Accumulate weighted deviations from anchor items to candidate items
        weighted_sums: Dict[int, float] = {}
        sim_sums: Dict[int, float] = {}
        support_counts: Dict[int, int] = {}

        for rated_mid, user_rating in anchor_items:
            if rated_mid not in self.movie_to_idx:
                continue
            rated_idx = self.movie_to_idx[rated_mid]
            rated_mean = self.movie_means.get(rated_mid, self.global_mean)
            sim_row = self.item_sim_matrix[rated_idx]  # type: ignore[index]

            # Take top-K similar candidates per anchor item via argpartition
            pos_mask = sim_row > 0.0
            pos_indices = np.flatnonzero(pos_mask)
            if len(pos_indices) > self.k_neighbors:
                top_local = np.argpartition(sim_row[pos_indices], -self.k_neighbors)[
                    -self.k_neighbors :
                ]
                pos_indices = pos_indices[top_local]

            diff = user_rating - rated_mean
            for cand_idx in pos_indices:
                cand_mid = self.idx_to_movie[int(cand_idx)]
                if cand_mid in already_rated:
                    continue
                sim = float(sim_row[cand_idx])
                weighted_sums[cand_mid] = weighted_sums.get(cand_mid, 0.0) + sim * diff
                sim_sums[cand_mid] = sim_sums.get(cand_mid, 0.0) + abs(sim)
                support_counts[cand_mid] = support_counts.get(cand_mid, 0) + 1

        def collect_top_n(req_support: int, req_count: int) -> List[Tuple[float, int, int]]:
            heap: List[Tuple[float, int, int]] = []
            for cand_mid, w_sum in weighted_sums.items():
                sup = support_counts[cand_mid]
                m_count = self.movie_counts.get(cand_mid, 0)
                if sup < req_support or m_count < req_count or sim_sums[cand_mid] <= 0.0:
                    continue
                cand_mean = self.movie_means.get(cand_mid, user_mean)
                pred = float(np.clip(cand_mean + w_sum / sim_sums[cand_mid], 0.5, 5.0))
                entry = (pred, sup, cand_mid)
                if len(heap) < n:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
            return sorted(heap, key=lambda x: (x[0], x[1]), reverse=True)

        top_candidates = collect_top_n(support_threshold, min_ratings_threshold)
        if len(top_candidates) < n:
            top_candidates = collect_top_n(1, min(min_ratings_threshold, 3))
        if len(top_candidates) < n:
            top_candidates = collect_top_n(1, 1)

        rows = []
        for pred, sup, movie_id in top_candidates:
            meta = self.movie_info.get(
                movie_id, {"title": f"Movie #{movie_id}", "genres": "Unknown"}
            )
            rows.append(
                {
                    "movieId": movie_id,
                    "title": meta["title"],
                    "genres": meta["genres"],
                    "predicted_rating": round(pred, 3),
                    "supporting_items": sup,
                }
            )
        return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.data_preprocessing import prepare_dataset

    bundle = prepare_dataset("data")
    model = ItemBasedCF(k_neighbors=30, min_support=2, min_movie_ratings=10).fit(
        bundle.ratings, bundle.movies
    )
    print("Top 5 movies similar to Toy Story (1995):")
    for mid, title, sim in model.get_similar_movies(1, k=5):
        print(f"  {mid}: {title} (sim={sim})")
    print("\nTop 5 Item-Based CF recommendations for User 1:")
    print(model.recommend_movies(1, n=5).to_string(index=False))
