# Movie Ratings Analysis and Recommender System

An end-to-end academic Python project combining **Data Analysis**, **Database Management Systems (DBMS)**, **Data Structures & Algorithms II (DSA II)**, and **Machine Learning (Collaborative Filtering)** on the **MovieLens Small (`ml-latest-small`)** dataset, complete with an interactive **Streamlit** web application.

---

## 1. Project Overview & Objectives

- **Goal:** Analyze movie rating behavior and recommend the **Top 5** personalized movies to any target user based on their historical preferences, excluding movies they have already rated.
- **Dataset:** [MovieLens Small (`ml-latest-small`)](https://grouplens.org/datasets/movielens/latest/) containing **100,836** ratings across **9,742** movies from **610** users, plus **3,683** tags and external IMDb/TMDb links.
- **Recommendation Approaches Implemented & Compared:**
  1. **User-Based Collaborative Filtering:** Mean-centered user rating vectors + Cosine Similarity to identify like-minded peer users.
  2. **Item-Based Collaborative Filtering:** Adjusted Cosine Similarity (subtracting user mean baselines) across item vectors to match movies similar to those the user rated highly.
  3. **Hybrid Blend:** Weighted combination of User-Based and Item-Based predicted scores.

---

## 2. Project Structure

```text
Movie Rating Analysis and Recommender/
│
├── .streamlit/
│   └── config.toml                 # Dual-mode (light/dark) Streamlit theme configuration
├── data/
│   ├── movies.csv                  # 9,742 movies (movieId, title, genres)
│   ├── ratings.csv                 # 100,836 ratings (userId, movieId, rating, timestamp)
│   ├── tags.csv                    # 3,683 user-generated tags
│   ├── links.csv                   # IMDb & TMDb identifiers
│   └── evaluation_results.json     # Cached 80/20 split evaluation benchmark
├── notebooks/
│   └── movie_analysis.ipynb        # Executed EDA notebook with Matplotlib & Seaborn plots
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py       # Cleaning, year/genre parsing, stratified split, hash maps
│   ├── database.py                 # SQLite DBMS schema, ingestion, SQL queries & rec cache
│   ├── user_based.py               # User-Based CF (Cosine Similarity + Min-Heap)
│   ├── item_based.py               # Item-Based CF (Adjusted Cosine + Min-Heap)
│   ├── evaluation.py               # RMSE, MAE, Precision@5, Recall@5 (leakage-free 80/20 split)
│   └── recommender.py              # Unified engine & required `recommend_movies(user_id, n=5)` API
├── app.py                          # Interactive Streamlit dashboard
├── movie_recommender.db            # Populated SQLite database
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## 3. Computer Science Foundations Integrated

### Database Management Systems (SQLite — `src/database.py`)
- Normalized relational schema in `movie_recommender.db` with `PRAGMA foreign_keys = ON`:
  - `Users` (`user_id` PK, `rating_count`, `avg_rating`, `first_rating_at`, `last_rating_at`)
  - `Movies` (`movie_id` PK, `title`, `genres`, `release_year`, `imdb_id`, `tmdb_id`)
  - `Ratings` (`rating_id` PK, `user_id` FK, `movie_id` FK, `rating` `CHECK (0.5..5.0)`, `UNIQUE(user_id, movie_id)`)
  - `Recommendations` (`rec_id` PK, `user_id` FK, `movie_id` FK, `algorithm`, `predicted_rating`, `rank_order`, `generated_at`)
- Indexed foreign-key columns (`idx_ratings_user`, `idx_ratings_movie`, `idx_recs_user_algo`) and SQL `INNER JOIN` / `GROUP BY` / `HAVING` queries for history retrieval, popularity ranking, and recommendation persistence.

### Data Structures & Algorithms II (`src/data_preprocessing.py`, `user_based.py`, `item_based.py`)
- **Hash Maps (`dict`):** $O(1)$ bidirectional ID mappings (`user_to_idx`, `idx_to_user`, `movie_to_idx`, `idx_to_movie`), movie metadata lookup (`movie_info`), and per-user rating dictionaries (`user_ratings`).
- **Hash Sets (`set`):** $O(1)$ membership check (`user_rated_movies[user_id]`) to guarantee already-watched movies are excluded, and $O(\min(|A|, |B|))$ set intersection for User-Based vs. Item-Based overlap analysis.
- **Min-Heap / Priority Queue (`heapq`):** $O(M \log K)$ Top-$K$ nearest-neighbor selection and Top-$N$ movie recommendation extraction without sorting the full catalog.
- **Sorting (Timsort):** Descending ranking of candidate recommendations, genre statistics, and neighbor similarities.

---

## 4. Model Evaluation Results (80/20 Per-User Split)

Evaluated without data leakage on **80,672** training ratings and **20,164** held-out test ratings (`604` users with at least one relevant item rated $\ge 4.0$ stars in the test split):

| Model | RMSE | MAE | Precision@5 | Recall@5 |
| :--- | :---: | :---: | :---: | :---: |
| **User-Based CF** | 0.8801 | 0.6678 | 0.0411 (4.11%) | 0.0176 (1.76%) |
| **Item-Based CF** | **0.8597** | **0.6524** | **0.0503 (5.03%)** | **0.0257 (2.57%)** |

**Honest Interpretation:**
- **Item-Based CF outperforms User-Based CF** across all four metrics because item co-rating patterns over 9,742 movies are more stable than individual user neighborhoods under **98.30% matrix sparsity**.
- Full-catalog **Precision@5** and **Recall@5** are naturally modest because each user has only rated a small fraction of the 9,742-movie catalog in the 20% test fold; many relevant recommendations are simply *unobserved positives* rather than disliked films.

---

## 5. Installation & Execution

### Prerequisites
- Python 3.10+ (tested on Python 3.14.3)

### Setup
```bash
pip install -r requirements.txt
```

### Run Individual Modules
```bash
# 1. Data preprocessing & hash-map verification
python -m src.data_preprocessing

# 2. Initialize & populate SQLite database (movie_recommender.db)
python -m src.database

# 3. Test User-Based & Item-Based CF models
python -m src.user_based
python -m src.item_based

# 4. Run leakage-free train/test evaluation
python -m src.evaluation

# 5. Run unified recommender engine (recommend_movies)
python -m src.recommender
```

### Launch the Streamlit Application
```bash
python -m streamlit run app.py
```
(Or `streamlit run app.py` if direct `.exe` launchers are permitted on your system.)

### Explore the Data Analysis Notebook
Open `notebooks/movie_analysis.ipynb` in Jupyter / VS Code / Antigravity IDE to view all 10 exploratory analysis sections and Matplotlib/Seaborn visualizations.
