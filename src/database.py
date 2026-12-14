"""SQLite DBMS layer for Users, Movies, Ratings, and Recommendations."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import pandas as pd

from src.data_preprocessing import DatasetBundle


DEFAULT_DB_PATH = Path("movie_recommender.db")


class MovieDatabase:
    """Manages SQLite schema, data ingestion, analytical queries, and cached recommendations."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign keys enabled and row factory set."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create normalized tables (Users, Movies, Ratings, Recommendations) and indexes."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS Users (
                    user_id INTEGER PRIMARY KEY,
                    rating_count INTEGER NOT NULL DEFAULT 0,
                    avg_rating REAL NOT NULL DEFAULT 0.0,
                    first_rating_at TEXT,
                    last_rating_at TEXT
                );

                CREATE TABLE IF NOT EXISTS Movies (
                    movie_id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    genres TEXT NOT NULL,
                    release_year INTEGER,
                    imdb_id INTEGER,
                    tmdb_id INTEGER
                );

                CREATE TABLE IF NOT EXISTS Ratings (
                    rating_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    movie_id INTEGER NOT NULL,
                    rating REAL NOT NULL CHECK (rating >= 0.5 AND rating <= 5.0),
                    timestamp INTEGER NOT NULL,
                    rated_at TEXT,
                    FOREIGN KEY (user_id) REFERENCES Users(user_id) ON DELETE CASCADE,
                    FOREIGN KEY (movie_id) REFERENCES Movies(movie_id) ON DELETE CASCADE,
                    UNIQUE (user_id, movie_id)
                );

                CREATE TABLE IF NOT EXISTS Recommendations (
                    rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    movie_id INTEGER NOT NULL,
                    algorithm TEXT NOT NULL,
                    predicted_rating REAL NOT NULL,
                    rank_order INTEGER NOT NULL,
                    generated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES Users(user_id) ON DELETE CASCADE,
                    FOREIGN KEY (movie_id) REFERENCES Movies(movie_id) ON DELETE CASCADE,
                    UNIQUE (user_id, movie_id, algorithm)
                );

                CREATE INDEX IF NOT EXISTS idx_ratings_user ON Ratings(user_id);
                CREATE INDEX IF NOT EXISTS idx_ratings_movie ON Ratings(movie_id);
                CREATE INDEX IF NOT EXISTS idx_recs_user_algo
                    ON Recommendations(user_id, algorithm, rank_order);
                """
            )

    def populate_from_bundle(
        self, bundle: DatasetBundle, overwrite: bool = False
    ) -> Dict[str, int]:
        """Populate Users, Movies, and Ratings tables from a cleaned DatasetBundle."""
        self.initialize_schema()

        with self.connect() as conn:
            existing_ratings = conn.execute("SELECT COUNT(*) FROM Ratings").fetchone()[0]
            existing_movies = conn.execute("SELECT COUNT(*) FROM Movies").fetchone()[0]
            if (
                not overwrite
                and existing_ratings == len(bundle.ratings)
                and existing_movies == len(bundle.movies)
            ):
                return self.get_table_counts(conn)

            if overwrite:
                conn.execute("DELETE FROM Recommendations;")
                conn.execute("DELETE FROM Ratings;")
                conn.execute("DELETE FROM Users;")
                conn.execute("DELETE FROM Movies;")

            # Merge external IMDb/TMDb links onto Movies
            movies_merged = bundle.movies.merge(
                bundle.links[["movieId", "imdbId", "tmdbId"]],
                on="movieId",
                how="left",
            )
            movie_rows = [
                (
                    int(row.movieId),
                    str(row.title),
                    str(row.genres),
                    None if pd.isna(row.year) else int(row.year),
                    None if pd.isna(row.imdbId) else int(row.imdbId),
                    None if pd.isna(row.tmdbId) else int(row.tmdbId),
                )
                for row in movies_merged.itertuples(index=False)
            ]

            # Aggregate user statistics for Users table
            user_stats = (
                bundle.ratings.groupby("userId", sort=True)
                .agg(
                    rating_count=("rating", "count"),
                    avg_rating=("rating", "mean"),
                    first_rating_at=("rated_at", "min"),
                    last_rating_at=("rated_at", "max"),
                )
                .reset_index()
            )
            user_rows = [
                (
                    int(row.userId),
                    int(row.rating_count),
                    round(float(row.avg_rating), 4),
                    None if pd.isna(row.first_rating_at) else str(row.first_rating_at),
                    None if pd.isna(row.last_rating_at) else str(row.last_rating_at),
                )
                for row in user_stats.itertuples(index=False)
            ]

            rating_rows = [
                (
                    int(row.userId),
                    int(row.movieId),
                    float(row.rating),
                    int(row.timestamp),
                    None if pd.isna(row.rated_at) else str(row.rated_at),
                )
                for row in bundle.ratings.itertuples(index=False)
            ]

            conn.executemany(
                """
                INSERT OR REPLACE INTO Movies
                    (movie_id, title, genres, release_year, imdb_id, tmdb_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                movie_rows,
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO Users
                    (user_id, rating_count, avg_rating, first_rating_at, last_rating_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                user_rows,
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO Ratings
                    (user_id, movie_id, rating, timestamp, rated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rating_rows,
            )
            return self.get_table_counts(conn)

    @staticmethod
    def get_table_counts(conn: sqlite3.Connection) -> Dict[str, int]:
        """Return row counts for all four core tables."""
        tables = ("Users", "Movies", "Ratings", "Recommendations")
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in tables
        }

    def get_database_stats(self) -> Dict[str, int]:
        """Public wrapper returning row counts for all database tables."""
        with self.connect() as conn:
            return self.get_table_counts(conn)

    def get_all_user_ids(self) -> List[int]:
        """Return sorted list of valid user IDs stored in Users table."""
        with self.connect() as conn:
            rows = conn.execute("SELECT user_id FROM Users ORDER BY user_id ASC").fetchall()
            return [int(r["user_id"]) for r in rows]

    def get_user_summary(self, user_id: int) -> Optional[Dict[str, object]]:
        """Retrieve summary statistics for a single user."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, rating_count, avg_rating, first_rating_at, last_rating_at
                FROM Users
                WHERE user_id = ?
                """,
                (int(user_id),),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_user_rating_history(self, user_id: int, limit: int = 20) -> pd.DataFrame:
        """Retrieve a user's rated movies joined with movie metadata."""
        query = """
            SELECT
                r.movie_id AS movieId,
                m.title AS title,
                m.genres AS genres,
                m.release_year AS release_year,
                r.rating AS rating,
                r.rated_at AS rated_at
            FROM Ratings r
            INNER JOIN Movies m ON r.movie_id = m.movie_id
            WHERE r.user_id = ?
            ORDER BY r.rating DESC, r.timestamp DESC
            LIMIT ?
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=(int(user_id), int(limit)))

    def get_top_rated_movies(
        self, min_ratings: int = 50, limit: int = 10
    ) -> pd.DataFrame:
        """Query highest-rated movies meeting a minimum rating count threshold."""
        query = """
            SELECT
                m.movie_id AS movieId,
                m.title AS title,
                m.genres AS genres,
                COUNT(r.rating_id) AS rating_count,
                ROUND(AVG(r.rating), 3) AS avg_rating
            FROM Movies m
            INNER JOIN Ratings r ON m.movie_id = r.movie_id
            GROUP BY m.movie_id, m.title, m.genres
            HAVING COUNT(r.rating_id) >= ?
            ORDER BY avg_rating DESC, rating_count DESC
            LIMIT ?
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=(int(min_ratings), int(limit)))

    def get_most_active_users(self, limit: int = 10) -> pd.DataFrame:
        """Return top users ranked by total ratings submitted."""
        query = """
            SELECT user_id AS userId, rating_count, ROUND(avg_rating, 3) AS avg_rating
            FROM Users
            ORDER BY rating_count DESC, user_id ASC
            LIMIT ?
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=(int(limit),))

    def save_recommendations(
        self,
        user_id: int,
        algorithm: str,
        recommendations_df: pd.DataFrame,
    ) -> int:
        """Persist Top-N recommendations for a user and algorithm in SQLite."""
        if recommendations_df.empty:
            return 0

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [
            (
                int(user_id),
                int(row.movieId),
                str(algorithm),
                float(row.predicted_rating),
                int(idx + 1),
                now_iso,
            )
            for idx, row in enumerate(recommendations_df.itertuples(index=False))
        ]

        with self.connect() as conn:
            conn.execute(
                "DELETE FROM Recommendations WHERE user_id = ? AND algorithm = ?",
                (int(user_id), str(algorithm)),
            )
            conn.executemany(
                """
                INSERT INTO Recommendations
                    (user_id, movie_id, algorithm, predicted_rating, rank_order, generated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_saved_recommendations(
        self, user_id: int, algorithm: str
    ) -> pd.DataFrame:
        """Fetch previously stored recommendations joined with movie titles and genres."""
        query = """
            SELECT
                rec.rank_order AS rank,
                rec.movie_id AS movieId,
                m.title AS title,
                m.genres AS genres,
                ROUND(rec.predicted_rating, 3) AS predicted_rating,
                rec.algorithm AS algorithm,
                rec.generated_at AS generated_at
            FROM Recommendations rec
            INNER JOIN Movies m ON rec.movie_id = m.movie_id
            WHERE rec.user_id = ? AND rec.algorithm = ?
            ORDER BY rec.rank_order ASC
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=(int(user_id), str(algorithm)))


if __name__ == "__main__":
    from src.data_preprocessing import prepare_dataset

    bundle = prepare_dataset("data")
    db = MovieDatabase(DEFAULT_DB_PATH)
    counts = db.populate_from_bundle(bundle, overwrite=True)
    print(f"Database populated at {DEFAULT_DB_PATH.resolve()}: {counts}")
    print("Top 5 movies (>=50 ratings):")
    print(db.get_top_rated_movies(min_ratings=50, limit=5).to_string(index=False))
    print("\nUser 1 summary:", db.get_user_summary(1))
