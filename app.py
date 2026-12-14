"""Streamlit web application for Movie Ratings Analysis and Recommender System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.evaluation import evaluate_models, save_evaluation_report
from src.recommender import MovieRecommenderEngine

EVAL_PATH = Path("data/evaluation_results.json")

st.set_page_config(
    page_title="Movie Ratings Analysis & Recommender System",
    page_icon=":material/movie:",
    layout="wide",
)


@st.cache_resource(show_spinner="Initializing recommendation models and SQLite database...")
def get_recommender_engine() -> MovieRecommenderEngine:
    """Load dataset, populate SQLite DB if needed, and fit User/Item CF models once."""
    return MovieRecommenderEngine(data_dir="data", db_path="movie_recommender.db", k_neighbors=30)


@st.cache_data(show_spinner=False)
def compute_eda_summaries(_engine: MovieRecommenderEngine) -> Dict[str, pd.DataFrame]:
    """Pre-aggregate MovieLens Small exploratory summaries for fast ECharts rendering."""
    ratings = _engine.bundle.ratings
    movies = _engine.bundle.movies

    # 1. Rating value distribution
    rating_dist = (
        ratings["rating"]
        .value_counts()
        .sort_index()
        .reset_index()
        .rename(columns={"rating": "rating_value", "count": "count"})
    )
    rating_dist["rating_label"] = rating_dist["rating_value"].map(lambda v: f"{v:.1f}")

    # 2. Genre statistics
    merged = ratings.merge(movies[["movieId", "genres_list"]], on="movieId", how="left")
    exploded = merged.explode("genres_list").rename(columns={"genres_list": "genre"})
    exploded = exploded[exploded["genre"] != "(no genres listed)"]
    genre_stats = (
        exploded.groupby("genre")
        .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
        .sort_values("rating_count", ascending=False)
        .reset_index()
    )
    genre_stats["avg_rating"] = genre_stats["avg_rating"].round(2)

    # 3. Movie popularity & quality
    movie_stats = (
        ratings.groupby("movieId")
        .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
        .reset_index()
        .merge(movies[["movieId", "title", "genres"]], on="movieId", how="left")
    )
    movie_stats["avg_rating"] = movie_stats["avg_rating"].round(2)
    top_popular = movie_stats.sort_values(
        ["rating_count", "avg_rating"], ascending=False
    ).head(12)
    top_quality = (
        movie_stats[movie_stats["rating_count"] >= 50]
        .sort_values(["avg_rating", "rating_count"], ascending=False)
        .head(12)
    )

    # 4. Yearly activity
    yearly = (
        ratings.assign(year=ratings["rated_at"].dt.year)
        .dropna(subset=["year"])
        .groupby("year")
        .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
        .reset_index()
        .sort_values("year")
    )
    yearly["year_label"] = yearly["year"].astype(int).astype(str)
    yearly["avg_rating"] = yearly["avg_rating"].round(2)

    return {
        "rating_dist": rating_dist,
        "genre_stats": genre_stats,
        "top_popular": top_popular,
        "top_quality": top_quality,
        "yearly": yearly,
    }


@st.cache_data(show_spinner="Evaluating User-Based and Item-Based CF on 80/20 split...")
def load_or_run_evaluation(_engine: MovieRecommenderEngine, force_refresh: bool = False) -> Dict[str, object]:
    """Load precomputed evaluation metrics from disk or run a fresh 80/20 split evaluation."""
    if not force_refresh and EVAL_PATH.exists():
        return json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    report = evaluate_models(_engine.bundle.ratings, _engine.bundle.movies)
    save_evaluation_report(report, EVAL_PATH)
    return report


engine = get_recommender_engine()
eda = compute_eda_summaries(engine)
valid_user_ids: List[int] = engine.db.get_all_user_ids()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Recommender Controls", divider="gray")
    selected_user_id = st.selectbox(
        "Select user ID",
        options=valid_user_ids,
        index=0,
        key="selected_user_id",
        help="Choose any of the 610 MovieLens users to inspect their rating history and personalized Top-N recommendations.",
    )
    approach_label = st.segmented_control(
        "Recommendation approach",
        options=["Item-Based CF", "User-Based CF", "Hybrid"],
        default="Item-Based CF",
        required=True,
        key="approach_label",
    )
    top_n = st.slider(
        "Number of recommendations (Top-N)",
        min_value=3,
        max_value=10,
        value=5,
        step=1,
        key="top_n",
    )

    st.divider()
    st.subheader("Dataset & SQLite Status")
    db_stats = engine.db.get_database_stats()
    st.caption(
        f"Users: **{db_stats['Users']:,}** · Movies: **{db_stats['Movies']:,}** · "
        f"Ratings: **{db_stats['Ratings']:,}** · Cached Recs: **{db_stats['Recommendations']:,}**"
    )
    st.caption("Backend: SQLite (`movie_recommender.db`) + Cosine Similarity + Min-Heap Top-K")

method_map = {
    "Item-Based CF": "item_based",
    "User-Based CF": "user_based",
    "Hybrid": "hybrid",
}
selected_method = method_map[approach_label]

# Compute user analysis and recommendations
prefs = engine.analyze_user_preferences(selected_user_id)
recs_df = engine.recommend_movies(
    user_id=selected_user_id, n=top_n, method=selected_method, persist=True
)
eval_report = load_or_run_evaluation(engine, force_refresh=False)
eval_df = pd.DataFrame(eval_report["metrics"])

# --- Page Header ---
st.title("Movie ratings analysis & recommender system", icon=":material/movie:", anchor=False)
st.markdown(
    "Personalized Top-N movie recommendations powered by **User-Based** and **Item-Based Collaborative Filtering** "
    "(Cosine Similarity), **SQLite DBMS**, and **DSA II** data structures on the MovieLens Small dataset."
)

# --- Top KPI Row ---
top_genre = (
    prefs["top_genres"].iloc[0]["genre"] if not prefs["top_genres"].empty else "N/A"
)
active_eval_name = (
    "User-Based CF" if selected_method == "user_based" else "Item-Based CF"
)
active_metrics = eval_df[eval_df["model"] == active_eval_name].iloc[0]

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        f"User {selected_user_id} rated movies",
        f"{prefs['rating_count']:,}",
        border=True,
        height="stretch",
    )
with col2:
    st.metric(
        "User average rating",
        f"{prefs['avg_rating']:.2f} ★",
        border=True,
        height="stretch",
    )
with col3:
    st.metric(
        "Favorite genre",
        str(top_genre),
        border=True,
        height="stretch",
    )
with col4:
    st.metric(
        f"{active_eval_name} RMSE",
        f"{active_metrics['rmse']:.4f}",
        border=True,
        height="stretch",
        help="Measured on a leakage-free 80/20 per-user test split (MAE is shown in the Evaluation tab).",
    )

# --- Main Navigation Tabs ---
tab_recs, tab_compare, tab_eval, tab_eda = st.tabs(
    [
        ":material/recommend: Personalized recommendations",
        ":material/compare_arrows: User-based vs. item-based",
        ":material/analytics: Model evaluation",
        ":material/bar_chart: Data analysis & architecture",
    ]
)

with tab_recs:
    left_col, right_col = st.columns([3, 2])

    with left_col:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader(
                    f"Top {top_n} recommendations for User {selected_user_id} ({approach_label})"
                )
                with st.popover("SQLite cache", icon=":material/database:"):
                    saved_sql = engine.db.get_saved_recommendations(
                        selected_user_id, selected_method
                    )
                    st.caption("Persisted rows retrieved from `Recommendations` JOIN `Movies`:")
                    st.code(
                        "SELECT rec.rank_order, m.title, m.genres, rec.predicted_rating\n"
                        "FROM Recommendations rec\n"
                        "INNER JOIN Movies m ON rec.movie_id = m.movie_id\n"
                        "WHERE rec.user_id = ? AND rec.algorithm = ?\n"
                        "ORDER BY rec.rank_order ASC;",
                        language="sql",
                    )
                    st.dataframe(
                        saved_sql,
                        hide_index=True,
                        alt="Cached recommendations stored in SQLite for the selected user and algorithm",
                    )

            if recs_df.empty:
                st.warning(
                    "No unseen candidate movies met the similarity threshold for this user.",
                    title="No recommendations generated",
                )
            else:
                display_cols = ["rank", "movieId", "title", "genres", "predicted_rating"]
                extra_cols = [c for c in recs_df.columns if c not in display_cols]
                st.dataframe(
                    recs_df[display_cols + extra_cols],
                    hide_index=True,
                    column_config={
                        "rank": st.column_config.NumberColumn("Rank", format="%d"),
                        "movieId": st.column_config.NumberColumn("Movie ID", format="%d"),
                        "title": st.column_config.TextColumn("Movie title"),
                        "genres": st.column_config.TextColumn("Genres"),
                        "predicted_rating": st.column_config.ProgressColumn(
                            "Predicted rating",
                            min_value=0.5,
                            max_value=5.0,
                            format="%.2f ★",
                        ),
                    },
                    alt=f"Top {top_n} personalized movie recommendations for User {selected_user_id}",
                )

                chart_recs = recs_df.sort_values("predicted_rating", ascending=True).copy()
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": "35%", "right": "8%", "top": "10%", "bottom": "12%"},
                        "dataset": {"source": chart_recs[["title", "predicted_rating"]]},
                        "xAxis": {"type": "value", "min": 0, "max": 5, "name": "Predicted rating"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "predicted_rating", "y": "title"},
                                "label": {"show": True, "position": "right"},
                            }
                        ],
                    },
                    height=60 + 36 * len(chart_recs),
                    alt=f"Predicted ratings for the top {len(chart_recs)} recommended movies",
                )

    with right_col:
        with st.container(border=True):
            st.subheader(f"User {selected_user_id} preference profile")
            st.caption("Top genres based on historical ratings:")
            st.dataframe(
                prefs["top_genres"],
                hide_index=True,
                column_config={
                    "genre": "Genre",
                    "movies_rated": st.column_config.NumberColumn("Rated", format="%d"),
                    "avg_rating": st.column_config.NumberColumn("Avg rating", format="%.2f ★"),
                },
                alt=f"Genre preferences for User {selected_user_id}",
            )

        with st.container(border=True):
            st.subheader("Highest-rated movies by this user")
            st.caption("All rated movies below are strictly excluded from recommendations.")
            st.dataframe(
                prefs["top_rated_movies"][["title", "genres", "rating"]].head(8),
                hide_index=True,
                column_config={
                    "title": "Movie title",
                    "genres": "Genres",
                    "rating": st.column_config.NumberColumn("Rating", format="%.1f ★"),
                },
                alt=f"Top previously rated movies by User {selected_user_id}",
            )

with tab_compare:
    comparison = engine.compare_approaches(selected_user_id, n=top_n, persist=True)
    comp_col1, comp_col2 = st.columns(2, border=True)

    with comp_col1:
        st.subheader("User-based collaborative filtering")
        st.caption(
            "Finds peers with similar mean-centered rating patterns using Cosine Similarity."
        )
        st.dataframe(
            comparison["user_based"],
            hide_index=True,
            alt=f"User-Based CF top {top_n} recommendations for User {selected_user_id}",
        )
        sim_users_df = pd.DataFrame(
            comparison["similar_users"], columns=["Similar user ID", "Cosine similarity"]
        )
        st.caption("Top 5 most similar users (Min-Heap Top-K):")
        st.dataframe(
            sim_users_df,
            hide_index=True,
            alt=f"Top 5 nearest neighbor users for User {selected_user_id}",
        )

    with comp_col2:
        st.subheader("Item-based collaborative filtering")
        st.caption(
            "Finds movies whose user-centered rating vectors closely match films this user liked."
        )
        st.dataframe(
            comparison["item_based"],
            hide_index=True,
            alt=f"Item-Based CF top {top_n} recommendations for User {selected_user_id}",
        )
        st.metric(
            "Recommendation overlap",
            f"{comparison['overlap_count']} / {top_n} movies",
            help="Number of movies appearing in both User-Based and Item-Based Top-N lists.",
        )

    with st.container(border=True):
        st.subheader("Conceptual & algorithmic differences")
        diff_df = pd.DataFrame(
            [
                {
                    "Dimension": "Similarity space",
                    "User-Based CF": "User-User matrix (610 x 9,742), user-mean centered",
                    "Item-Based CF": "Item-Item matrix (9,742 x 610), adjusted cosine (user-mean centered)",
                },
                {
                    "Dimension": "Core intuition",
                    "User-Based CF": "People who agreed with you in the past will agree with you now",
                    "Item-Based CF": "Items similar to what you liked before will match your taste",
                },
                {
                    "Dimension": "Sparsity & stability",
                    "User-Based CF": "More sensitive to sparse users and shifting tastes",
                    "Item-Based CF": "More stable because item co-rating patterns change slowly",
                },
                {
                    "Dimension": "Discovery style",
                    "User-Based CF": "Higher serendipity across genres via diverse peer tastes",
                    "Item-Based CF": "Stronger thematic consistency with user's liked titles",
                },
            ]
        )
        st.dataframe(
            diff_df,
            hide_index=True,
            alt="Comparison between User-Based and Item-Based Collaborative Filtering",
        )

with tab_eval:
    split_info = eval_report["split"]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Offline evaluation (leakage-free 80/20 per-user split)")
        if st.button("Re-run evaluation", icon=":material/refresh:", type="secondary"):
            eval_report = load_or_run_evaluation(engine, force_refresh=True)
            eval_df = pd.DataFrame(eval_report["metrics"])
            st.success("Evaluation recomputed and saved.", title="Evaluation updated")

    st.caption(
        f"Train set: **{split_info['train_ratings']:,}** ratings · "
        f"Test set: **{split_info['test_ratings']:,}** ratings · "
        f"Relevance threshold: **>= {split_info['relevance_threshold']} ★** · "
        f"Top-K: **{split_info['top_k']}**"
    )

    m_col1, m_col2 = st.columns(2)
    u_row = eval_df[eval_df["model"] == "User-Based CF"].iloc[0]
    i_row = eval_df[eval_df["model"] == "Item-Based CF"].iloc[0]

    with m_col1:
        with st.container(border=True):
            st.markdown("**User-Based CF metrics**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("RMSE", f"{u_row['rmse']:.4f}")
            c2.metric("MAE", f"{u_row['mae']:.4f}")
            c3.metric("Precision@5", f"{u_row['precision@5']:.2%}")
            c4.metric("Recall@5", f"{u_row['recall@5']:.2%}")

    with m_col2:
        with st.container(border=True):
            st.markdown("**Item-Based CF metrics (best overall)**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("RMSE", f"{i_row['rmse']:.4f}")
            c2.metric("MAE", f"{i_row['mae']:.4f}")
            c3.metric("Precision@5", f"{i_row['precision@5']:.2%}")
            c4.metric("Recall@5", f"{i_row['recall@5']:.2%}")

    eval_chart_df = pd.DataFrame(
        {
            "Metric": ["RMSE (lower better)", "MAE (lower better)", "Precision@5", "Recall@5"],
            "User-Based CF": [
                u_row["rmse"],
                u_row["mae"],
                u_row["precision@5"],
                u_row["recall@5"],
            ],
            "Item-Based CF": [
                i_row["rmse"],
                i_row["mae"],
                i_row["precision@5"],
                i_row["recall@5"],
            ],
        }
    )
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": eval_chart_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "series": [
                {"type": "bar", "name": "User-Based CF"},
                {"type": "bar", "name": "Item-Based CF"},
            ],
        },
        height=320,
        alt="Comparison of RMSE, MAE, Precision@5, and Recall@5 showing Item-Based CF outperforming User-Based CF",
    )

    st.info(
        "Item-Based CF achieves lower rating error (RMSE and MAE) and higher Top-5 hit rates than User-Based CF. "
        "Full-catalog Precision@5 and Recall@5 are naturally modest (~4–5% and ~1.8–2.6%) because the matrix is "
        "98.3% sparse: many genuinely relevant recommendations were simply never watched/rated by the user in the "
        "held-out 20% test set (unobserved positives), rather than being disliked.",
        title="Honest interpretation of evaluation results",
    )

with tab_eda:
    eda_col1, eda_col2 = st.columns(2)
    with eda_col1:
        with st.container(border=True):
            st.subheader("Rating distribution (0.5 to 5.0 stars)")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": eda["rating_dist"][["rating_label", "count"]]},
                    "xAxis": {"type": "category", "name": "Stars"},
                    "yAxis": {"type": "value", "name": "Ratings"},
                    "series": [{"type": "bar", "encode": {"x": "rating_label", "y": "count"}}],
                },
                height=300,
                alt="Rating distribution peaking at 4.0 stars with left skew toward favorable ratings",
            )

    with eda_col2:
        with st.container(border=True):
            st.subheader("Top 12 most-rated genres")
            top_genres_chart = eda["genre_stats"].head(12).sort_values("rating_count")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": "25%", "right": "8%", "top": "8%", "bottom": "12%"},
                    "dataset": {"source": top_genres_chart[["genre", "rating_count"]]},
                    "xAxis": {"type": "value", "name": "Ratings"},
                    "yAxis": {"type": "category"},
                    "series": [{"type": "bar", "encode": {"x": "rating_count", "y": "genre"}}],
                },
                height=300,
                alt="Drama and Comedy are the most-rated genres in MovieLens Small",
            )

    eda_col3, eda_col4 = st.columns(2)
    with eda_col3:
        with st.container(border=True):
            st.subheader("Yearly rating volume (1996–2018)")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": eda["yearly"][["year_label", "rating_count"]]},
                    "xAxis": {"type": "category", "name": "Year"},
                    "yAxis": {"type": "value", "name": "Ratings"},
                    "series": [{"type": "line", "smooth": True, "encode": {"x": "year_label", "y": "rating_count"}}],
                },
                height=300,
                alt="Annual rating volume across 1996 to 2018 with peaks around 2000 and 2015-2017",
            )

    with eda_col4:
        with st.container(border=True):
            st.subheader("Top rated movies (minimum 50 ratings)")
            st.dataframe(
                eda["top_quality"][["title", "genres", "rating_count", "avg_rating"]],
                hide_index=True,
                height=300,
                alt="Top 12 highest-rated movies with at least 50 ratings",
            )

    with st.expander("DBMS & DSA II architecture summary", on_change="rerun") as arch_exp:
        if arch_exp.open:
            arch_c1, arch_c2 = st.columns(2)
            with arch_c1:
                st.markdown(
                    "**SQLite DBMS (`movie_recommender.db`)**\n"
                    "- `Users` (`user_id` PK, `rating_count`, `avg_rating`)\n"
                    "- `Movies` (`movie_id` PK, `title`, `genres`, `release_year`, `imdb_id`, `tmdb_id`)\n"
                    "- `Ratings` (`rating_id` PK, `user_id` FK, `movie_id` FK, `rating` CHECK 0.5..5.0)\n"
                    "- `Recommendations` (`rec_id` PK, `user_id` FK, `movie_id` FK, `algorithm`, `predicted_rating`, `rank_order`)"
                )
            with arch_c2:
                st.markdown(
                    "**DSA II Structures & Complexity**\n"
                    "- **Hash Maps (`dict`)**: O(1) mapping for `user_to_idx`, `movie_to_idx`, `movie_info`, and `user_ratings`.\n"
                    "- **Hash Sets (`set`)**: O(1) exclusion of already-rated movies and O(min(|A|, |B|)) overlap checks.\n"
                    "- **Min-Heap (`heapq`)**: O(M log K) extraction of Top-K similar neighbors and Top-N movie recommendations."
                )
