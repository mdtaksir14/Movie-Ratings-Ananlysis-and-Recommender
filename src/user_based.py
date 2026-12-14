"""User-Based Collaborative Filtering recommender using Cosine Similarity and Min-Heaps."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class UserBasedCF:
    """User-Based Collaborative Filtering with mean-centered Cosine Similarity.

    DSA II structures applied:
    - Hash Maps (`user_to_idx`, `movie_to_idx`, `user_ratings`, `movie_info`) for O(1) lookup.
    - Hash Sets (`user_rated_set`) for O(1) filtering of already-watched movies.
    - Min-Heap (`heapq`) for O(M log K) Top-K neighbor & Top-N movie extraction.
    """

    def __init__(self, k_neighbors: int = 30, min_support: int = 2) -> None:
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be at least 1.")
        self.k_neighbors = k_neighbors
        self.min_support = min_support

        self.is_fitted = False
        self.global_mean: float = 0.0
        self.user_means: Dict[int, float] = {}
        self.movie_means: Dict[int, float] = {}

        # Hash map mappings
        self.user_to_idx: Dict[int, int] = {}
        self.idx_to_user: Dict[int, int] = {}
        self.movie_to_idx: Dict[int, int] = {}
        self.idx_to_movie: Dict[int, int] = {}
        self.movie_info: Dict[int, Dict[str, object]] = {}

        # User rating histories (hash maps & hash sets)
        self.user_ratings: Dict[int, Dict[int, float]] = {}
        self.user_rated_set: Dict[int, Set[int]] = {}
        self.movie_raters: Dict[int, List[Tuple[int, float]]] = {}

        # Sparse matrix and similarity matrix
        self.user_sim_matrix: Optional[np.ndarray] = None

    def fit(
        self, ratings_df: pd.DataFrame, movies_df: Optional[pd.DataFrame] = None
    ) -> "UserBasedCF":
        """Fit user-user cosine similarity matrix from training ratings."""
        if ratings_df.empty:
            raise ValueError("Cannot fit UserBasedCF on an empty ratings DataFrame.")

        self.global_mean = float(ratings_df["rating"].mean())
        self.user_means = (
            ratings_df.groupby("userId")["rating"].mean().to_dict()
        )
        self.movie_means = (
            ratings_df.groupby("movieId")["rating"].mean().to_dict()
        )

        unique_users = sorted(ratings_df["userId"].unique().tolist())
        unique_movies = sorted(ratings_df["movieId"].unique().tolist())

        self.user_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
        self.idx_to_user = {idx: uid for uid, idx in self.user_to_idx.items()}
        self.movie_to_idx = {int(mid): idx for idx, mid in enumerate(unique_movies)}
        self.idx_to_movie = {idx: mid for mid, idx in self.movie_to_idx.items()}

        self.user_ratings = {}
        self.user_rated_set = {}
        self.movie_raters = {}

        rows: List[int] = []
        cols: List[int] = []
        centered_vals: List[float] = []

        for row in ratings_df.itertuples(index=False):
            uid = int(row.userId)
            mid = int(row.movieId)
            rating = float(row.rating)

            self.user_ratings.setdefault(uid, {})[mid] = rating
            self.user_rated_set.setdefault(uid, set()).add(mid)
            self.movie_raters.setdefault(mid, []).append((uid, rating))

            u_idx = self.user_to_idx[uid]
            m_idx = self.movie_to_idx[mid]
            rows.append(u_idx)
            cols.append(m_idx)
            # Mean-center per user to handle rating scale bias before cosine similarity
            centered_vals.append(rating - self.user_means[uid])

        if movies_df is not None:
            self.movie_info = {
                int(r.movieId): {"title": r.title, "genres": r.genres}
                for r in movies_df.itertuples(index=False)
            }

        matrix = csr_matrix(
            (centered_vals, (rows, cols)),
            shape=(len(unique_users), len(unique_movies)),
            dtype=np.float32,
        )
        self.user_sim_matrix = cosine_similarity(matrix)
        np.fill_diagonal(self.user_sim_matrix, 0.0)
        self.is_fitted = True
        return self

    def _ensure_fitted(self) -> None:
        if not self.is_fitted or self.user_sim_matrix is None:
            raise RuntimeError("UserBasedCF must be fitted before querying.")

    def get_similar_users(
        self, user_id: int, k: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """Return Top-K similar users using a fixed-size Min-Heap (DSA II)."""
        self._ensure_fitted()
        if user_id not in self.user_to_idx:
            raise ValueError(f"Unknown user_id={user_id}.")

        k_limit = k if k is not None else self.k_neighbors
        u_idx = self.user_to_idx[user_id]
        sim_row = self.user_sim_matrix[u_idx]  # type: ignore[index]

        # Maintain a min-heap of size k_limit: O(U log K)
        min_heap: List[Tuple[float, int]] = []
        for other_idx, score in enumerate(sim_row):
            if other_idx == u_idx or score <= 0.0:
                continue
            other_uid = self.idx_to_user[other_idx]
            if len(min_heap) < k_limit:
                heapq.heappush(min_heap, (float(score), other_uid))
            elif score > min_heap[0][0]:
                heapq.heapreplace(min_heap, (float(score), other_uid))

        # Sort descending by similarity
        return [
            (uid, round(score, 4))
            for score, uid in sorted(min_heap, key=lambda x: x[0], reverse=True)
        ]

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict rating for (user_id, movie_id) using Top-K neighbor deviations."""
        self._ensure_fitted()
        if user_id not in self.user_to_idx:
            return float(self.movie_means.get(movie_id, self.global_mean))

        user_mean = float(self.user_means.get(user_id, self.global_mean))
        if movie_id not in self.movie_raters:
            return user_mean

        u_idx = self.user_to_idx[user_id]
        sim_row = self.user_sim_matrix[u_idx]  # type: ignore[index]

        # Select top-K positive-similarity neighbors who actually rated `movie_id`
        neighbor_heap: List[Tuple[float, int, float]] = []
        for other_uid, other_rating in self.movie_raters[movie_id]:
            if other_uid == user_id:
                continue
            other_idx = self.user_to_idx[other_uid]
            sim = float(sim_row[other_idx])
            if sim <= 0.0:
                continue
            if len(neighbor_heap) < self.k_neighbors:
                heapq.heappush(neighbor_heap, (sim, other_uid, other_rating))
            elif sim > neighbor_heap[0][0]:
                heapq.heapreplace(neighbor_heap, (sim, other_uid, other_rating))

        if not neighbor_heap:
            movie_bias = self.movie_means.get(movie_id, user_mean)
            return float(np.clip(0.5 * user_mean + 0.5 * movie_bias, 0.5, 5.0))

        weighted_sum = 0.0
        sim_sum = 0.0
        for sim, other_uid, other_rating in neighbor_heap:
            other_mean = self.user_means[other_uid]
            weighted_sum += sim * (other_rating - other_mean)
            sim_sum += abs(sim)

        if sim_sum == 0.0:
            return user_mean

        prediction = user_mean + (weighted_sum / sim_sum)
        return float(np.clip(prediction, 0.5, 5.0))

    def recommend_movies(
        self,
        user_id: int,
        n: int = 5,
        min_support: Optional[int] = None,
    ) -> pd.DataFrame:
        """Recommend Top-N unrated movies for `user_id` using a Min-Heap."""
        self._ensure_fitted()
        if n < 1:
            raise ValueError("n must be at least 1.")
        if user_id not in self.user_to_idx:
            raise ValueError(f"User ID {user_id} was not found in the dataset.")

        support_threshold = self.min_support if min_support is None else min_support
        already_rated = self.user_rated_set.get(user_id, set())
        user_mean = self.user_means[user_id]
        similar_users = self.get_similar_users(user_id, k=max(self.k_neighbors, 40))

        # Accumulate weighted deviations across candidate movies via hash maps
        weighted_sums: Dict[int, float] = {}
        sim_sums: Dict[int, float] = {}
        support_counts: Dict[int, int] = {}

        for other_uid, sim in similar_users:
            other_mean = self.user_means[other_uid]
            for movie_id, other_rating in self.user_ratings[other_uid].items():
                if movie_id in already_rated:
                    continue
                weighted_sums[movie_id] = weighted_sums.get(movie_id, 0.0) + sim * (
                    other_rating - other_mean
                )
                sim_sums[movie_id] = sim_sums.get(movie_id, 0.0) + abs(sim)
                support_counts[movie_id] = support_counts.get(movie_id, 0) + 1

        # Score candidates and extract Top-N with a Min-Heap: O(M log N)
        def collect_top_n(req_support: int) -> List[Tuple[float, int, int]]:
            heap: List[Tuple[float, int, int]] = []
            for movie_id, w_sum in weighted_sums.items():
                sup = support_counts[movie_id]
                if sup < req_support or sim_sums[movie_id] <= 0.0:
                    continue
                pred = float(np.clip(user_mean + w_sum / sim_sums[movie_id], 0.5, 5.0))
                entry = (pred, sup, movie_id)
                if len(heap) < n:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
            return sorted(heap, key=lambda x: (x[0], x[1]), reverse=True)

        top_candidates = collect_top_n(support_threshold)
        if len(top_candidates) < n and support_threshold > 1:
            top_candidates = collect_top_n(1)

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
                    "supporting_neighbors": sup,
                }
            )
        return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.data_preprocessing import prepare_dataset

    bundle = prepare_dataset("data")
    model = UserBasedCF(k_neighbors=30, min_support=3).fit(bundle.ratings, bundle.movies)
    print("Top 5 similar users to User 1:", model.get_similar_users(1, k=5))
    print("\nTop 5 User-Based CF recommendations for User 1:")
    print(model.recommend_movies(1, n=5).to_string(index=False))
