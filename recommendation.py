# =============================================================================
# recommendation.py
# Movie Recommendation System - Recommendation Engine Module
# =============================================================================
# This module implements:
#   1. Content-Based Filtering  – TF-IDF + Cosine Similarity
#   2. Collaborative Filtering  – User-Based Nearest Neighbours (KNN)
#   3. Hybrid Recommendations   – Blends both approaches
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. CONTENT-BASED FILTERING
# ─────────────────────────────────────────────

class ContentBasedRecommender:
    """
    Recommends movies similar to a query movie using TF-IDF on
    genre and title features, ranked by cosine similarity.

    Attributes:
        movies_df    (pd.DataFrame): Processed movies data
        tfidf_matrix (sparse matrix): TF-IDF feature matrix
        cosine_sim   (np.ndarray): Pairwise cosine-similarity matrix
        indices      (pd.Series): Mapping from clean_title → DataFrame index
    """

    def __init__(self):
        self.movies_df    = None
        self.tfidf_matrix = None
        self.cosine_sim   = None
        self.indices      = None
        self.vectorizer   = None

    def fit(self, movies_df):
        """
        Build TF-IDF matrix and pairwise cosine-similarity matrix.

        Args:
            movies_df (pd.DataFrame): Must have 'content_features' and
                                       'clean_title' (or 'title') columns.
        """
        self.movies_df = movies_df.reset_index(drop=True)

        # Ensure the title column we'll index by exists
        if 'clean_title' not in self.movies_df.columns:
            self.movies_df['clean_title'] = self.movies_df['title'].str.replace(
                r'\s*\(\d{4}\)\s*$', '', regex=True
            ).str.strip()

        # ── TF-IDF Vectorisation ──────────────────────────────────────────
        # Remove English stop-words so common words don't skew results.
        # ngram_range=(1,2) captures single words AND two-word phrases.
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),
            max_features=5000
        )

        feature_col = 'content_features' if 'content_features' in self.movies_df.columns \
                      else 'genres'
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies_df[feature_col].fillna('')
        )

        # ── Cosine Similarity ─────────────────────────────────────────────
        # Produces an N×N matrix: sim[i][j] = cosine similarity between
        # movie i and movie j.
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        # ── Title → Index Lookup ──────────────────────────────────────────
        self.indices = pd.Series(
            self.movies_df.index,
            index=self.movies_df['clean_title'].str.lower()
        )

        print(f"✅ Content-Based model fitted on {len(self.movies_df)} movies.")
        print(f"   TF-IDF matrix shape: {self.tfidf_matrix.shape}")

    def recommend(self, movie_title, n=10):
        """
        Return the top-N most similar movies for a given title.

        Args:
            movie_title (str): Title of the query movie (case-insensitive).
            n           (int): Number of recommendations to return.

        Returns:
            pd.DataFrame: Columns – title, genres, avg_rating, similarity_score
        """
        if self.cosine_sim is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        query = movie_title.lower().strip()

        # ── Fuzzy title matching ──────────────────────────────────────────
        if query not in self.indices:
            # Try partial match
            matches = [t for t in self.indices.index if query in t]
            if matches:
                query = matches[0]
                print(f"   ℹ️  Matched '{movie_title}' → '{query}'")
            else:
                return pd.DataFrame(
                    columns=['title', 'genres', 'avg_rating', 'similarity_score']
                )

        idx = self.indices[query]
        # Handle duplicate titles by using the first match
        if isinstance(idx, (pd.Series, np.ndarray)):
            idx = int(idx.iloc[0]) if hasattr(idx, 'iloc') else int(idx[0])
        else:
            idx = int(idx)

        # ── Score and Rank ────────────────────────────────────────────────
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        # Skip index 0 (the movie itself)
        sim_scores = [s for s in sim_scores if s[0] != idx][:n]

        movie_indices = [s[0] for s in sim_scores]
        scores        = [round(s[1], 4) for s in sim_scores]

        results = self.movies_df.iloc[movie_indices][
            ['title', 'genres', 'avg_rating', 'rating_count']
        ].copy()
        results['similarity_score'] = scores
        results = results.sort_values('similarity_score', ascending=False)

        return results.reset_index(drop=True)

    def search_movies(self, query, n=10):
        """
        Search movies by partial title for autocomplete / suggestions.

        Args:
            query (str): Partial or full movie title.
            n     (int): Max number of results.

        Returns:
            list[str]: Matching full titles.
        """
        q = query.lower().strip()
        all_titles = self.movies_df['clean_title'].tolist()
        matches = [t for t in all_titles if q in t.lower()]
        return matches[:n]

    def get_movie_info(self, movie_title):
        """
        Retrieve full information for a specific movie.

        Returns:
            pd.Series or None
        """
        q = movie_title.lower().strip()
        if 'clean_title' in self.movies_df.columns:
            mask = self.movies_df['clean_title'].str.lower() == q
        else:
            mask = self.movies_df['title'].str.lower().str.contains(q)
        rows = self.movies_df[mask]
        return rows.iloc[0] if len(rows) > 0 else None


# ─────────────────────────────────────────────
# 2. COLLABORATIVE FILTERING  (User-Based KNN)
# ─────────────────────────────────────────────

class CollaborativeFilteringRecommender:
    """
    User-based Collaborative Filtering using K-Nearest Neighbours.

    Builds a User×Movie sparse matrix, then finds the K users most
    similar to a target user and recommends movies those users liked
    but the target user has not yet seen.

    Attributes:
        model         (NearestNeighbors): Fitted KNN model
        user_movie_df (pd.DataFrame): Pivot table – users as rows, movies as cols
        movies_df     (pd.DataFrame): Movies metadata
        ratings_df    (pd.DataFrame): Cleaned ratings
    """

    def __init__(self, n_neighbors=5, metric='cosine'):
        """
        Args:
            n_neighbors (int): How many similar users to consider.
            metric      (str): Distance metric for KNN ('cosine' or 'euclidean').
        """
        self.n_neighbors    = n_neighbors
        self.metric         = metric
        self.model          = None
        self.user_movie_df  = None
        self.movies_df      = None
        self.ratings_df     = None

    def fit(self, ratings_df, movies_df):
        """
        Build the User×Movie matrix and train the KNN model.

        Args:
            ratings_df (pd.DataFrame): Cleaned ratings (userId, movieId, rating)
            movies_df  (pd.DataFrame): Movies metadata
        """
        self.ratings_df = ratings_df
        self.movies_df  = movies_df

        # ── User×Movie Pivot ──────────────────────────────────────────────
        # Rows = users, columns = movies, values = ratings (NaN if not rated).
        self.user_movie_df = ratings_df.pivot_table(
            index='userId', columns='movieId', values='rating'
        ).fillna(0)

        # ── Sparse Matrix for Efficiency ──────────────────────────────────
        matrix = csr_matrix(self.user_movie_df.values)

        # ── KNN Model ─────────────────────────────────────────────────────
        # algorithm='brute' works well for cosine similarity.
        self.model = NearestNeighbors(
            n_neighbors=self.n_neighbors + 1,   # +1 because user is its own nearest neighbour
            metric=self.metric,
            algorithm='brute',
            n_jobs=-1
        )
        self.model.fit(matrix)

        print(f"✅ Collaborative Filtering model fitted.")
        print(f"   User-Movie matrix: {self.user_movie_df.shape[0]} users × "
              f"{self.user_movie_df.shape[1]} movies")

    def recommend_for_user(self, user_id, n=10):
        """
        Recommend movies for a known user_id.

        Args:
            user_id (int): Target user ID.
            n       (int): Number of recommendations.

        Returns:
            pd.DataFrame: Columns – title, genres, avg_rating, predicted_rating
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if user_id not in self.user_movie_df.index:
            print(f"⚠️  User {user_id} not found. Returning popular movies.")
            return self._popular_movies(n)

        # ── Find Similar Users ────────────────────────────────────────────
        user_idx    = self.user_movie_df.index.get_loc(user_id)
        user_vector = self.user_movie_df.iloc[user_idx].values.reshape(1, -1)

        distances, indices = self.model.kneighbors(user_vector)

        # Exclude the user themselves (index 0)
        similar_user_indices = indices.flatten()[1:]
        similar_user_ids     = self.user_movie_df.index[similar_user_indices].tolist()

        # ── Movies the target user has already seen ───────────────────────
        seen_movies = set(
            self.ratings_df[self.ratings_df['userId'] == user_id]['movieId']
        )

        # ── Aggregate ratings from similar users ──────────────────────────
        similar_ratings = self.ratings_df[
            (self.ratings_df['userId'].isin(similar_user_ids)) &
            (~self.ratings_df['movieId'].isin(seen_movies))
        ]

        if similar_ratings.empty:
            return self._popular_movies(n)

        movie_scores = (
            similar_ratings.groupby('movieId')['rating']
                           .mean()
                           .reset_index()
                           .rename(columns={'rating': 'predicted_rating'})
        )
        movie_scores = movie_scores.sort_values('predicted_rating', ascending=False).head(n)

        # ── Merge with metadata ───────────────────────────────────────────
        results = movie_scores.merge(self.movies_df[['movieId', 'title', 'genres', 'avg_rating']],
                                     on='movieId', how='left')
        results['predicted_rating'] = results['predicted_rating'].round(2)

        return results[['title', 'genres', 'avg_rating', 'predicted_rating']].reset_index(drop=True)

    def _popular_movies(self, n=10):
        """Fallback: return the globally top-rated movies."""
        popular = (
            self.ratings_df.groupby('movieId')['rating']
                           .agg(avg_rating='mean', count='count')
                           .reset_index()
        )
        popular = popular[popular['count'] >= 3].sort_values('avg_rating', ascending=False).head(n)
        results = popular.merge(self.movies_df[['movieId', 'title', 'genres']],
                                on='movieId', how='left')
        results['predicted_rating'] = results['avg_rating']
        return results[['title', 'genres', 'avg_rating', 'predicted_rating']].reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. HYBRID RECOMMENDER
# ─────────────────────────────────────────────

class HybridRecommender:
    """
    Combines Content-Based and Collaborative Filtering.

    Weighted blend:
        hybrid_score = alpha * content_score + (1-alpha) * collab_score
    """

    def __init__(self, alpha=0.6):
        """
        Args:
            alpha (float): Weight for content-based scores (0–1).
                           Higher = more content-based influence.
        """
        self.alpha    = alpha
        self.cb_model = ContentBasedRecommender()
        self.cf_model = CollaborativeFilteringRecommender()

    def fit(self, movies_df, ratings_df):
        """Fit both sub-models."""
        self.cb_model.fit(movies_df)
        self.cf_model.fit(ratings_df, movies_df)
        print("✅ Hybrid model ready.")

    def recommend(self, movie_title, user_id=None, n=10):
        """
        Generate hybrid recommendations.

        Args:
            movie_title (str): Query movie title.
            user_id     (int): Optional user ID for personalisation.
            n           (int): Number of recommendations.

        Returns:
            pd.DataFrame: Top-N recommended movies with hybrid score.
        """
        # ── Content-based recs ────────────────────────────────────────────
        cb_recs = self.cb_model.recommend(movie_title, n=n * 2)

        if cb_recs.empty:
            return pd.DataFrame()

        cb_recs = cb_recs.rename(columns={'similarity_score': 'cb_score'})

        # Normalise CB scores to [0, 1]
        if cb_recs['cb_score'].max() > 0:
            cb_recs['cb_score_norm'] = (
                cb_recs['cb_score'] / cb_recs['cb_score'].max()
            )
        else:
            cb_recs['cb_score_norm'] = cb_recs['cb_score']

        # ── Collaborative recs (optional) ─────────────────────────────────
        if user_id is not None:
            cf_recs = self.cf_model.recommend_for_user(user_id, n=n * 2)

            if not cf_recs.empty:
                # Normalise CF scores
                max_pred = cf_recs['predicted_rating'].max()
                if max_pred > 0:
                    cf_recs['cf_score_norm'] = cf_recs['predicted_rating'] / max_pred
                else:
                    cf_recs['cf_score_norm'] = cf_recs['predicted_rating']

                # Merge on title
                merged = cb_recs.merge(
                    cf_recs[['title', 'cf_score_norm']],
                    on='title', how='left'
                )
                merged['cf_score_norm'] = merged['cf_score_norm'].fillna(0)
                merged['hybrid_score'] = (
                    self.alpha * merged['cb_score_norm'] +
                    (1 - self.alpha) * merged['cf_score_norm']
                ).round(4)
            else:
                cb_recs['hybrid_score'] = cb_recs['cb_score_norm']
                merged = cb_recs
        else:
            cb_recs['hybrid_score'] = cb_recs['cb_score_norm']
            merged = cb_recs

        merged = merged.sort_values('hybrid_score', ascending=False).head(n)

        return merged[['title', 'genres', 'avg_rating', 'hybrid_score']].reset_index(drop=True)


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def evaluate_recommendations(ratings_df, cb_model, test_ratio=0.2, n=10):
    """
    Evaluate the Content-Based model using Precision@N and Recall@N.

    Splits ratings into train/test by timestamp (if available) or random.
    A recommendation is counted as a 'hit' if the test user actually
    rated the recommended movie ≥ 4.0 (i.e., it was a good movie).

    Args:
        ratings_df (pd.DataFrame): Full cleaned ratings.
        cb_model   (ContentBasedRecommender): Fitted model.
        test_ratio (float): Fraction of users to use for evaluation.
        n          (int): Recommendation list length.

    Returns:
        dict: {'precision': float, 'recall': float, 'f1': float}
    """
    print("\n⚙️  Evaluating recommendations (this may take a moment)...")

    users     = ratings_df['userId'].unique()
    test_users = np.random.choice(users, size=max(1, int(len(users) * test_ratio)),
                                   replace=False)

    precisions, recalls = [], []

    for user_id in test_users:
        user_ratings = ratings_df[ratings_df['userId'] == user_id]

        # Movies the user liked (rating ≥ 4.0) = ground truth
        liked = set(user_ratings[user_ratings['rating'] >= 4.0]['movieId'])

        if len(liked) < 2:
            continue

        # Use first liked movie as query; rest as ground-truth set
        liked_list = list(liked)
        query_movie_id = liked_list[0]
        ground_truth   = set(liked_list[1:])

        # Get the movie title for the query
        query_rows = cb_model.movies_df[cb_model.movies_df['movieId'] == query_movie_id]
        if query_rows.empty:
            continue

        query_title = query_rows.iloc[0]['clean_title']
        recs = cb_model.recommend(query_title, n=n)

        if recs.empty:
            continue

        # Map recommended titles back to movieIds
        rec_ids = set(
            cb_model.movies_df[
                cb_model.movies_df['title'].isin(recs['title'])
            ]['movieId'].tolist()
        )

        hits      = len(rec_ids & ground_truth)
        precision = hits / len(rec_ids) if rec_ids else 0
        recall    = hits / len(ground_truth) if ground_truth else 0

        precisions.append(precision)
        recalls.append(recall)

    if not precisions:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    avg_p = np.mean(precisions)
    avg_r = np.mean(recalls)
    f1    = 2 * avg_p * avg_r / (avg_p + avg_r) if (avg_p + avg_r) > 0 else 0.0

    metrics = {
        'precision': round(avg_p, 4),
        'recall':    round(avg_r, 4),
        'f1':        round(f1,    4)
    }

    print(f"   Precision@{n} : {metrics['precision']}")
    print(f"   Recall@{n}    : {metrics['recall']}")
    print(f"   F1 Score      : {metrics['f1']}")

    return metrics


# ─────────────────────────────────────────────
# ENTRY POINT (quick demo)
# ─────────────────────────────────────────────

if __name__ == '__main__':
    from data_preprocessing import preprocess_pipeline

    movies_df, ratings_df, _ = preprocess_pipeline()

    # ── Content-Based ─────────────────────────────────────────────────────
    print("\n── Content-Based Recommendations ──")
    cb = ContentBasedRecommender()
    cb.fit(movies_df)
    recs = cb.recommend('The Dark Knight', n=5)
    print(recs[['title', 'genres', 'similarity_score']])

    # ── Collaborative Filtering ───────────────────────────────────────────
    print("\n── Collaborative Filtering (User 1) ──")
    cf = CollaborativeFilteringRecommender()
    cf.fit(ratings_df, movies_df)
    recs_cf = cf.recommend_for_user(1, n=5)
    print(recs_cf[['title', 'genres', 'predicted_rating']])

    # ── Evaluation ────────────────────────────────────────────────────────
    metrics = evaluate_recommendations(ratings_df, cb, n=10)
    print(f"\n📈 Evaluation Metrics: {metrics}")
