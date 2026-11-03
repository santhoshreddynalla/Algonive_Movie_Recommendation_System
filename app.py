# =============================================================================
# app.py
# Movie Recommendation System – Streamlit Web Application
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local modules ─────────────────────────────────────────────────────────────
from data_preprocessing import preprocess_pipeline
from recommendation import (
    ContentBasedRecommender,
    CollaborativeFilteringRecommender,
    HybridRecommender,
    evaluate_recommendations,
)
from sentiment import SentimentAnalyzer, get_sample_reviews


# =============================================================================
# SESSION-STATE CACHE  (load once, reuse across pages)
# =============================================================================

@st.cache_resource(show_spinner="⚙️ Loading data & training models…")
def load_all():
    movies_df, ratings_df, eda_stats = preprocess_pipeline()

    cb = ContentBasedRecommender()
    cb.fit(movies_df)

    cf = CollaborativeFilteringRecommender()
    cf.fit(ratings_df, movies_df)

    hybrid = HybridRecommender(alpha=0.6)
    hybrid.cb_model = cb
    hybrid.cf_model = cf

    sa = SentimentAnalyzer()

    return movies_df, ratings_df, eda_stats, cb, cf, hybrid, sa


movies_df, ratings_df, eda_stats, cb, cf, hybrid, sa = load_all()


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

st.sidebar.title("🎬 Movie Recommender")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to",
    [
        "🏠 Home & Recommendations",
        "📊 Data Exploration",
        "🤝 Collaborative Filtering",
        "💬 Sentiment Analysis",
        "📈 Evaluation Metrics",
        "ℹ️ About",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built with Streamlit · scikit-learn · NLTK · Plotly"
)


# =============================================================================
# PAGE 1 – HOME & RECOMMENDATIONS
# =============================================================================

if page == "🏠 Home & Recommendations":
    st.title("🎬 Movie Recommendation System")
    st.markdown(
        "Get personalised movie recommendations using **Content-Based**, "
        "**Collaborative**, and **Hybrid** filtering."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("🎥 Total Movies",  f"{eda_stats['total_movies']:,}")
    col2.metric("⭐ Total Ratings", f"{eda_stats['total_ratings']:,}")
    col3.metric("👥 Total Users",   f"{eda_stats['total_users']:,}")

    st.markdown("---")

    # ── Movie search ─────────────────────────────────────────────────────────
    st.subheader("🔍 Find Movie Recommendations")

    all_titles = sorted(movies_df["clean_title"].dropna().unique().tolist())
    selected_movie = st.selectbox(
        "Select or type a movie title:",
        options=all_titles,
        index=all_titles.index("The Dark Knight") if "The Dark Knight" in all_titles else 0,
    )

    rec_type = st.radio(
        "Recommendation type:",
        ["Content-Based", "Hybrid (with user personalisation)"],
        horizontal=True,
    )

    n_recs = st.slider("Number of recommendations:", 5, 20, 10)

    user_id_input = None
    if rec_type == "Hybrid (with user personalisation)":
        user_ids = sorted(ratings_df["userId"].unique().tolist())
        user_id_input = st.selectbox("Select User ID:", user_ids)

    if st.button("🚀 Get Recommendations", type="primary"):
        with st.spinner("Finding recommendations…"):
            if rec_type == "Content-Based":
                recs = cb.recommend(selected_movie, n=n_recs)
                score_col = "similarity_score"
            else:
                recs = hybrid.recommend(selected_movie, user_id=user_id_input, n=n_recs)
                score_col = "hybrid_score"

        if recs.empty:
            st.warning("No recommendations found. Try another movie title.")
        else:
            st.success(f"Top {len(recs)} recommendations for **{selected_movie}**")

            # Display table
            display = recs.copy()
            if score_col in display.columns:
                display[score_col] = (display[score_col] * 100).round(1).astype(str) + "%"
            st.dataframe(display, use_container_width=True)

            # Bar chart
            if score_col in recs.columns:
                fig = px.bar(
                    recs,
                    x=score_col,
                    y="title",
                    orientation="h",
                    title=f"Match Score – Top {len(recs)} Recommendations",
                    labels={score_col: "Score", "title": "Movie"},
                    color=score_col,
                    color_continuous_scale="Blues",
                )
                fig.update_layout(yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True)

    # ── Movie info card ───────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🎞️ Selected Movie Info")
    info = cb.get_movie_info(selected_movie)
    if info is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Title",      info.get("clean_title", info.get("title", "N/A")))
        c2.metric("Avg Rating", f"{info.get('avg_rating', 0):.2f} ⭐")
        c3.metric("Genres",     info.get("genres_clean", info.get("genres", "N/A")))


# =============================================================================
# PAGE 2 – DATA EXPLORATION
# =============================================================================

elif page == "📊 Data Exploration":
    st.title("📊 Data Exploration")

    tab1, tab2, tab3 = st.tabs(["Overview", "Genre Distribution", "Top-Rated Movies"])

    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Movies",       eda_stats["total_movies"])
        col2.metric("Ratings",      eda_stats["total_ratings"])
        col3.metric("Users",        eda_stats["total_users"])
        col4.metric("Avg Rating",   eda_stats["avg_rating"])

        st.subheader("Rating Distribution")
        rd = eda_stats["rating_distribution"].reset_index()
        rd.columns = ["Rating", "Count"]
        fig = px.bar(rd, x="Rating", y="Count", title="Rating Distribution",
                     color="Count", color_continuous_scale="Viridis")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Sample Movie Data")
        st.dataframe(
            movies_df[["title", "genres", "avg_rating", "rating_count"]].head(20),
            use_container_width=True,
        )

    with tab2:
        st.subheader("Top Genres")
        genres = eda_stats["top_genres"].reset_index()
        genres.columns = ["Genre", "Count"]
        fig = px.pie(genres, names="Genre", values="Count",
                     title="Genre Distribution", hole=0.3)
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(genres, x="Count", y="Genre", orientation="h",
                      title="Genre Frequency", color="Count",
                      color_continuous_scale="Teal")
        fig2.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.subheader("Top Rated Movies (min. 3 ratings)")
        top = eda_stats["top_rated_movies"].reset_index(drop=True)
        top.index += 1
        st.dataframe(top, use_container_width=True)

        fig = px.bar(
            top.head(10), x="avg_rating", y="title", orientation="h",
            title="Top 10 Rated Movies", color="avg_rating",
            color_continuous_scale="RdYlGn",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 3 – COLLABORATIVE FILTERING
# =============================================================================

elif page == "🤝 Collaborative Filtering":
    st.title("🤝 Collaborative Filtering")
    st.markdown(
        "Recommends movies based on **similar users' preferences** using "
        "K-Nearest Neighbours on the User×Movie rating matrix."
    )

    user_ids = sorted(ratings_df["userId"].unique().tolist())
    user_id  = st.selectbox("Select User ID:", user_ids)
    n_cf     = st.slider("Number of recommendations:", 5, 20, 10)

    if st.button("🔮 Get Collaborative Recommendations", type="primary"):
        with st.spinner("Finding similar users…"):
            recs_cf = cf.recommend_for_user(user_id, n=n_cf)

        if recs_cf.empty:
            st.warning("No recommendations found for this user.")
        else:
            st.success(f"Top {len(recs_cf)} recommendations for User **{user_id}**")
            st.dataframe(recs_cf, use_container_width=True)

            fig = px.bar(
                recs_cf, x="predicted_rating", y="title", orientation="h",
                title="Predicted Rating – Top Recommendations",
                color="predicted_rating", color_continuous_scale="Blues",
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    # User's rating history
    st.markdown("---")
    st.subheader(f"📋 Rating History for User {user_id}")
    user_hist = ratings_df[ratings_df["userId"] == user_id].merge(
        movies_df[["movieId", "title", "genres"]], on="movieId", how="left"
    )[["title", "genres", "rating"]].sort_values("rating", ascending=False)
    st.dataframe(user_hist, use_container_width=True)


# =============================================================================
# PAGE 4 – SENTIMENT ANALYSIS
# =============================================================================

elif page == "💬 Sentiment Analysis":
    st.title("💬 Sentiment Analysis")
    st.markdown(
        "Analyse movie reviews using **VADER** – a lexicon-based sentiment "
        "analysis tool tuned for social media and review text."
    )

    tab1, tab2 = st.tabs(["Single Review", "Batch Analysis"])

    with tab1:
        st.subheader("Analyse a Single Review")
        sample_text = (
            "The Dark Knight is an absolute masterpiece! "
            "Heath Ledger's Joker is unforgettable."
        )
        review_input = st.text_area("Enter a review:", value=sample_text, height=120)

        if st.button("🔍 Analyse Sentiment", type="primary"):
            result = sa.analyse(review_input)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Sentiment", f"{result['emoji']} {result['sentiment']}")
            col2.metric("Compound",  result["compound"])
            col3.metric("Positive",  result["pos"])
            col4.metric("Negative",  result["neg"])

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["compound"],
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Sentiment Compound Score"},
                gauge={
                    "axis": {"range": [-1, 1]},
                    "bar": {"color": "darkblue"},
                    "steps": [
                        {"range": [-1, -0.05], "color": "#FF6B6B"},
                        {"range": [-0.05, 0.05], "color": "#FFE66D"},
                        {"range": [0.05, 1],  "color": "#6BCB77"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": result["compound"],
                    },
                },
            ))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Batch Analysis – Sample Reviews")

        movie_titles = sorted(movies_df["clean_title"].dropna().unique().tolist())
        sel_movie = st.selectbox("Pick a movie for sample reviews:", movie_titles,
                                 key="batch_movie")

        if st.button("📊 Analyse Batch Reviews", type="primary"):
            reviews = get_sample_reviews(sel_movie)
            summary = sa.summarise(reviews)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Reviews", summary["total_reviews"])
            c2.metric("😊 Positive", f"{summary['positive_count']} ({summary['positive_pct']}%)")
            c3.metric("😐 Neutral",  f"{summary['neutral_count']}  ({summary['neutral_pct']}%)")
            c4.metric("😞 Negative", f"{summary['negative_count']} ({summary['negative_pct']}%)")

            st.info(
                f"**Overall Sentiment:** {summary['overall_emoji']} "
                f"{summary['overall_sentiment']}  |  "
                f"Avg Compound: {summary['avg_compound']}"
            )

            # Pie chart
            pie_data = pd.DataFrame({
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Count": [
                    summary["positive_count"],
                    summary["neutral_count"],
                    summary["negative_count"],
                ],
            })
            fig = px.pie(pie_data, names="Sentiment", values="Count",
                         color="Sentiment",
                         color_discrete_map={
                             "Positive": "#6BCB77",
                             "Neutral":  "#FFE66D",
                             "Negative": "#FF6B6B",
                         },
                         title="Sentiment Distribution")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Individual Review Scores")
            st.dataframe(
                summary["df"][["text", "sentiment", "compound", "pos", "neu", "neg"]],
                use_container_width=True,
            )


# =============================================================================
# PAGE 5 – EVALUATION METRICS
# =============================================================================

elif page == "📈 Evaluation Metrics":
    st.title("📈 Evaluation Metrics")
    st.markdown(
        "Evaluate the Content-Based recommender using **Precision@N**, "
        "**Recall@N**, and **F1 Score**."
    )

    n_eval = st.slider("Recommendation list length (N):", 5, 20, 10)

    if st.button("⚙️ Run Evaluation", type="primary"):
        with st.spinner("Evaluating… this may take a few seconds."):
            metrics = evaluate_recommendations(ratings_df, cb, n=n_eval)

        col1, col2, col3 = st.columns(3)
        col1.metric(f"Precision@{n_eval}", metrics["precision"])
        col2.metric(f"Recall@{n_eval}",    metrics["recall"])
        col3.metric("F1 Score",             metrics["f1"])

        # Bar chart
        fig = px.bar(
            x=list(metrics.keys()),
            y=list(metrics.values()),
            labels={"x": "Metric", "y": "Score"},
            title=f"Evaluation Metrics (N={n_eval})",
            color=list(metrics.values()),
            color_continuous_scale="Tealgrn",
            text_auto=".3f",
        )
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "**Precision@N** – fraction of recommended movies that the user actually liked.  \n"
            "**Recall@N** – fraction of liked movies that were successfully recommended.  \n"
            "**F1 Score** – harmonic mean of Precision and Recall."
        )


# =============================================================================
# PAGE 6 – ABOUT
# =============================================================================

elif page == "ℹ️ About":
    st.title("ℹ️ About this Project")

    st.markdown("""
## 🎬 Movie Recommendation System

An end-to-end Machine Learning project that recommends movies using three complementary approaches:

| Technique | Method | Key library |
|-----------|--------|-------------|
| Content-Based | TF-IDF + Cosine Similarity | scikit-learn |
| Collaborative | User-Based KNN | scikit-learn |
| Hybrid | Weighted blend (60/40) | — |
| Sentiment | VADER lexicon | NLTK |

### 📦 Tech Stack
- **Python 3.9+** – Core language
- **Streamlit** – Web UI
- **pandas / NumPy** – Data processing
- **scikit-learn** – ML algorithms
- **NLTK** – NLP / Sentiment analysis
- **Plotly** – Interactive visualisations
- **SciPy** – Sparse matrix support

### 📌 Project Details
- **Domain:** Machine Learning / Recommender Systems
- **Dataset:** MovieLens (or built-in sample data)
- **Internship:** Algonive

### 🔮 Future Enhancements
- Matrix Factorisation (SVD / ALS)
- Neural Collaborative Filtering
- TMDB / OMDB API integration (movie posters)
- Transformer-based review analysis (BERT)
""")
