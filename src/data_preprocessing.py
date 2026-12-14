"""Data loading, cleaning, preprocessing, and hash-map indexing for MovieLens Small."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd


REQUIRED_FILES = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")


@dataclass
class DatasetBundle:
    """Container for cleaned MovieLens DataFrames and O(1) lookup structures."""

    movies: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame
    links: pd.DataFrame
    cleaning_report: Dict[str, int]
    user_to_idx: Dict[int, int]
    idx_to_user: Dict[int, int]
    movie_to_idx: Dict[int, int]
    idx_to_movie: Dict[int, int]
    movie_info: Dict[int, Dict[str, object]]
    user_rated_movies: Dict[int, Set[int]]
    user_ratings_map: Dict[int, Dict[int, float]]


def load_raw_datasets(data_dir: str | Path = "data") -> Dict[str, pd.DataFrame]:
    """Load movies, ratings, tags, and links CSV files from `data_dir`."""
    base_path = Path(data_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Data directory not found: {base_path.resolve()}")

    missing = [fname for fname in REQUIRED_FILES if not (base_path / fname).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset file(s) in {base_path.resolve()}: {', '.join(missing)}"
        )

    return {
        "movies": pd.read_csv(base_path / "movies.csv"),
        "ratings": pd.read_csv(base_path / "ratings.csv"),
        "tags": pd.read_csv(base_path / "tags.csv"),
        "links": pd.read_csv(base_path / "links.csv"),
    }


def clean_movies(movies_df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Clean movie metadata, extract release year, and split genre lists."""
    df = movies_df.copy()
    initial_count = len(df)

    df = df.dropna(subset=["movieId", "title"])
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df = df.dropna(subset=["movieId"])
    df["movieId"] = df["movieId"].astype(int)
    df = df.drop_duplicates(subset=["movieId"], keep="first")

    df["title"] = df["title"].astype(str).str.strip()
    df["genres"] = (
        df["genres"].fillna("(no genres listed)").astype(str).str.strip()
    )
    df.loc[df["genres"] == "", "genres"] = "(no genres listed)"

    # Extract 4-digit release year from titles like "Toy Story (1995)"
    year_series = df["title"].str.extract(r"\((\d{4})\)\s*$", expand=False)
    df["year"] = pd.to_numeric(year_series, errors="coerce").astype("Int64")
    df["genres_list"] = df["genres"].str.split("|")

    removed = initial_count - len(df)
    return df.sort_values("movieId").reset_index(drop=True), removed


def clean_ratings(
    ratings_df: pd.DataFrame,
    valid_movie_ids: Optional[Set[int]] = None,
) -> Tuple[pd.DataFrame, int]:
    """Clean rating records, enforce valid range [0.5, 5.0], and deduplicate."""
    df = ratings_df.copy()
    initial_count = len(df)

    df = df.dropna(subset=["userId", "movieId", "rating"])
    for col in ("userId", "movieId", "timestamp"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["userId", "movieId", "rating"])

    df["userId"] = df["userId"].astype(int)
    df["movieId"] = df["movieId"].astype(int)
    if "timestamp" in df.columns:
        df["timestamp"] = df["timestamp"].fillna(0).astype(int)
    else:
        df["timestamp"] = 0

    df["rating"] = df["rating"].astype(float)
    df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]

    if valid_movie_ids is not None:
        df = df[df["movieId"].isin(valid_movie_ids)]

    # Keep the latest rating if a user rated the same movie more than once
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["userId", "movieId"], keep="last"
    )
    df["rated_at"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

    removed = initial_count - len(df)
    return (
        df.sort_values(["userId", "movieId"]).reset_index(drop=True),
        removed,
    )


def clean_tags(
    tags_df: pd.DataFrame,
    valid_movie_ids: Optional[Set[int]] = None,
) -> Tuple[pd.DataFrame, int]:
    """Clean user-generated tags and drop invalid or duplicate entries."""
    df = tags_df.copy()
    initial_count = len(df)

    df = df.dropna(subset=["userId", "movieId", "tag"])
    df["userId"] = pd.to_numeric(df["userId"], errors="coerce")
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df = df.dropna(subset=["userId", "movieId"])

    df["userId"] = df["userId"].astype(int)
    df["movieId"] = df["movieId"].astype(int)
    df["tag"] = df["tag"].astype(str).str.strip()
    df = df[df["tag"] != ""]

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype(int)
    else:
        df["timestamp"] = 0

    if valid_movie_ids is not None:
        df = df[df["movieId"].isin(valid_movie_ids)]

    df = df.drop_duplicates(subset=["userId", "movieId", "tag"], keep="last")
    removed = initial_count - len(df)
    return df.reset_index(drop=True), removed


def clean_links(
    links_df: pd.DataFrame,
    valid_movie_ids: Optional[Set[int]] = None,
) -> Tuple[pd.DataFrame, int]:
    """Clean external IMDb/TMDb links while preserving nullable tmdbId."""
    df = links_df.copy()
    initial_count = len(df)

    df = df.dropna(subset=["movieId"])
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df = df.dropna(subset=["movieId"])
    df["movieId"] = df["movieId"].astype(int)

    if valid_movie_ids is not None:
        df = df[df["movieId"].isin(valid_movie_ids)]

    df = df.drop_duplicates(subset=["movieId"], keep="first")
    if "imdbId" in df.columns:
        df["imdbId"] = pd.to_numeric(df["imdbId"], errors="coerce").astype("Int64")
    if "tmdbId" in df.columns:
        df["tmdbId"] = pd.to_numeric(df["tmdbId"], errors="coerce").astype("Int64")

    removed = initial_count - len(df)
    return df.sort_values("movieId").reset_index(drop=True), removed


def build_lookup_structures(
    movies_df: pd.DataFrame, ratings_df: pd.DataFrame
) -> Dict[str, object]:
    """Build hash maps and sets (DSA II) for O(1) user/movie indexing and lookup."""
    unique_users = sorted(ratings_df["userId"].unique().tolist())
    unique_movies = sorted(movies_df["movieId"].unique().tolist())

    # Hash maps: external ID <-> contiguous matrix index
    user_to_idx: Dict[int, int] = {uid: idx for idx, uid in enumerate(unique_users)}
    idx_to_user: Dict[int, int] = {idx: uid for uid, idx in user_to_idx.items()}
    movie_to_idx: Dict[int, int] = {mid: idx for idx, mid in enumerate(unique_movies)}
    idx_to_movie: Dict[int, int] = {idx: mid for mid, idx in movie_to_idx.items()}

    # Hash map for O(1) movie metadata lookup
    movie_info: Dict[int, Dict[str, object]] = {}
    for row in movies_df.itertuples(index=False):
        year_val = None if pd.isna(row.year) else int(row.year)
        movie_info[int(row.movieId)] = {
            "title": row.title,
            "genres": row.genres,
            "year": year_val,
        }

    # Hash sets and nested dicts for O(1) membership checks of already-rated movies
    user_rated_movies: Dict[int, Set[int]] = {}
    user_ratings_map: Dict[int, Dict[int, float]] = {}
    for row in ratings_df.itertuples(index=False):
        uid = int(row.userId)
        mid = int(row.movieId)
        rating = float(row.rating)
        user_rated_movies.setdefault(uid, set()).add(mid)
        user_ratings_map.setdefault(uid, {})[mid] = rating

    return {
        "user_to_idx": user_to_idx,
        "idx_to_user": idx_to_user,
        "movie_to_idx": movie_to_idx,
        "idx_to_movie": idx_to_movie,
        "movie_info": movie_info,
        "user_rated_movies": user_rated_movies,
        "user_ratings_map": user_ratings_map,
    }


def create_user_item_matrix(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Create a user-item rating matrix (rows=userId, columns=movieId)."""
    if ratings_df.empty:
        raise ValueError("Cannot build user-item matrix from an empty ratings DataFrame.")

    return ratings_df.pivot(index="userId", columns="movieId", values="rating")


def train_test_split_ratings(
    ratings_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    min_ratings_per_user: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a per-user stratified train/test split to prevent data leakage.

    For each user with at least `min_ratings_per_user` ratings, `test_size` of their
    ratings (at least 1) are held out in `test_df`. Users with fewer ratings remain
    exclusively in `train_df` so their history is preserved.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")

    rng = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []

    for _, group in ratings_df.groupby("userId", sort=True):
        indices = group.index.to_numpy()
        n_ratings = len(indices)
        if n_ratings < min_ratings_per_user:
            train_indices.append(indices)
            continue

        n_test = max(1, int(round(n_ratings * test_size)))
        if n_test >= n_ratings:
            n_test = n_ratings - 1

        shuffled = rng.permutation(indices)
        test_indices.append(shuffled[:n_test])
        train_indices.append(shuffled[n_test:])

    train_df = ratings_df.loc[np.concatenate(train_indices)].reset_index(drop=True)
    if test_indices:
        test_df = ratings_df.loc[np.concatenate(test_indices)].reset_index(drop=True)
    else:
        test_df = ratings_df.iloc[0:0].copy()

    return train_df, test_df


def prepare_dataset(data_dir: str | Path = "data") -> DatasetBundle:
    """Load, clean, and index all MovieLens Small CSV files."""
    raw = load_raw_datasets(data_dir)
    movies_clean, movies_removed = clean_movies(raw["movies"])
    valid_movie_ids = set(movies_clean["movieId"].tolist())

    ratings_clean, ratings_removed = clean_ratings(raw["ratings"], valid_movie_ids)
    tags_clean, tags_removed = clean_tags(raw["tags"], valid_movie_ids)
    links_clean, links_removed = clean_links(raw["links"], valid_movie_ids)

    lookups = build_lookup_structures(movies_clean, ratings_clean)

    return DatasetBundle(
        movies=movies_clean,
        ratings=ratings_clean,
        tags=tags_clean,
        links=links_clean,
        cleaning_report={
            "movies_removed": movies_removed,
            "ratings_removed": ratings_removed,
            "tags_removed": tags_removed,
            "links_removed": links_removed,
        },
        user_to_idx=lookups["user_to_idx"],  # type: ignore[arg-type]
        idx_to_user=lookups["idx_to_user"],  # type: ignore[arg-type]
        movie_to_idx=lookups["movie_to_idx"],  # type: ignore[arg-type]
        idx_to_movie=lookups["idx_to_movie"],  # type: ignore[arg-type]
        movie_info=lookups["movie_info"],  # type: ignore[arg-type]
        user_rated_movies=lookups["user_rated_movies"],  # type: ignore[arg-type]
        user_ratings_map=lookups["user_ratings_map"],  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    bundle = prepare_dataset("data")
    print(f"Movies: {len(bundle.movies):,} | Ratings: {len(bundle.ratings):,}")
    print(f"Users: {len(bundle.user_to_idx):,} | Tags: {len(bundle.tags):,} | Links: {len(bundle.links):,}")
    print(f"Cleaning report: {bundle.cleaning_report}")
    train_df, test_df = train_test_split_ratings(bundle.ratings)
    print(f"Train/Test split -> train: {len(train_df):,}, test: {len(test_df):,}")
