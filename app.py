# =============================================================================
# app.py
# Movie Recommendation System - Streamlit Web Application
# =============================================================================
# Run with:  streamlit run app.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ── Local modules ──────────────────────────────────────────────────────────
from data_preprocessing import preprocess_pipeline
from recommendation import (
    ContentBasedRecommender,
    CollaborativeFilteringRecommender,
    HybridRecommender,
    evaluate_recommendations
)
from sentiment import SentimentAnalyzer, get_sample_reviews

# ─────────────────────────────────────────────
# PAGE CONFIG (must be first Streamlit call)
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="🎬 Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0e1117; }

    /* Movie card */
    .movie-card {
        background: linear-gradient(135deg, #1e2130, #252b3d);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        border-left: 4px solid #e50914;
        box-shadow: 0 2px 8px rgba(0,0,0,0.4);
    }
    .movie-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 4px;
    }
    .movie-meta {
        font-size: 0.85rem;
        color: #a0a8c0;
    }
    .badge {
        display: inline-block;
        background: #e50914;
        color: white;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 4px;
    }
    .score-bar {
        height: 6px;
        border-radius: 3px;
        background: linear-gradient(90deg, #e50914, #ff6b35);
        margin-top: 6px;
    }

    /* Sentiment badges */
    .sentiment-positive { color: #00d26a; font-weight: 700; }
    .sentiment-neutral  { color: #ffa500; font-weight: 700; }
    .sentiment-negative { color: #e50914; font-weight: 700; }

    /* Section headers */
    .section-header {
        font-size: 1.4rem;
        font-weight: 800;
        color: #ffffff;
        border-bottom: 2px solid #e50914;
        padding-bottom: 8px;
        margin: 20px 0 16px 0;
    }

    /* Metric tiles */
    div[data-testid="metric-container"] {
        background: #1e2130;
        border-radius: 10px;
        padding: 12px;
        border: 1px solid #2d3352;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CACHED DATA & MODEL LOADING
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_and_preprocess():
    """Load and preprocess data (cached so it runs only once)."""
    movies_df, ratings_df, eda_stats = preprocess_pipeline()
    return movies_df, ratings_df, eda_stats


@st.cache_resource(show_spinner=False)
def load_models(movies_df, ratings_df):
    """Build and cache all recommendation models."""
    cb_model = ContentBasedRecommender()
    cb_model.fit(movies_df)

    cf_model = CollaborativeFilteringRecommender()
    cf_model.fit(ratings_df, movies_df)

    hybrid = HybridRecommender(alpha=0.6)
    hybrid.cb_model = cb_model
    hybrid.cf_model = cf_model

    sa = SentimentAnalyzer()

    return cb_model, cf_model, hybrid, sa


# ─────────────────────────────────────────────
# HELPER – Movie Card HTML
# ─────────────────────────────────────────────

def render_movie_card(rank, title, genres, avg_rating, score, score_label="Match"):
    """Render a styled movie card."""
    stars = "⭐" * int(round(avg_rating / 1.0)) if avg_rating > 0 else "N/A"
    rating_str = f"{avg_rating:.1f}/5.0 {stars}" if avg_rating > 0 else "No rating"
    score_pct = int(score * 100)
    genre_badges = "".join(
        f'<span class="badge">{g.strip()}</span>'
        for g in genres.split("|")[:3]
    )

    st.markdown(f"""
    <div class="movie-card">
        <div class="movie-title">#{rank} &nbsp; {title}</div>
        <div class="movie-meta">
            {genre_badges}
            &nbsp;|&nbsp; ⭐ {rating_str}
            &nbsp;|&nbsp; 🎯 {score_label}: <strong>{score_pct}%</strong>
        </div>
        <div class="score-bar" style="width:{score_pct}%;"></div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

def render_sidebar(movies_df):
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/69/IMDB_Logo_2016.svg/575px-IMDB_Logo_2016.svg.png",
        width=100
    )
    st.sidebar.title("🎬 Movie Recommender")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Home & Recommendations",
         "📊 Data Exploration",
         "🤝 Collaborative Filtering",
         "💬 Sentiment Analysis",
         "📈 Evaluation Metrics",
         "ℹ️  About"]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Settings")
    n_recs = st.sidebar.slider("Number of Recommendations", 5, 20, 10)
    algo   = st.sidebar.selectbox(
        "Algorithm",
        ["Content-Based (TF-IDF)", "Hybrid (Content + CF)"]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Dataset:** MovieLens  \n"
        "**Models:** TF-IDF · KNN · VADER  \n"
        "**Built with:** Streamlit · scikit-learn · NLTK"
    )

    return page, n_recs, algo


# ─────────────────────────────────────────────
# PAGE: HOME & RECOMMENDATIONS
# ─────────────────────────────────────────────

def page_home(movies_df, cb_model, hybrid, sa, n_recs, algo):
    st.title("🎬 Movie Recommendation System")
    st.markdown("*Find your next favourite movie using AI-powered recommendations*")
    st.markdown("---")

    # ── Search bar ────────────────────────────────────────────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        movie_input = st.text_input(
            "🔍 Enter a movie name",
            placeholder="e.g. The Dark Knight, Inception, Parasite...",
            label_visibility="collapsed"
        )
    with col2:
        search_btn = st.button("Get Recommendations 🚀", use_container_width=True)

    # Autocomplete suggestions
    if movie_input and len(movie_input) >= 2:
        suggestions = cb_model.search_movies(movie_input, n=6)
        if suggestions:
            st.caption("💡 Suggestions: " + " · ".join(f"**{s}**" for s in suggestions[:5]))

    # ── Recommendation output ─────────────────────────────────────────────
    if search_btn and movie_input:
        with st.spinner(f"🔎 Finding movies similar to **{movie_input}**..."):
            if algo == "Content-Based (TF-IDF)":
                recs = cb_model.recommend(movie_input, n=n_recs)
                score_col, score_label = 'similarity_score', 'Similarity'
            else:
                recs = hybrid.recommend(movie_input, n=n_recs)
                score_col, score_label = 'hybrid_score', 'Hybrid Match'

        if recs.empty:
            st.error(
                f"❌ Movie **'{movie_input}'** not found. "
                "Please check the spelling or try a different title."
            )
        else:
            # Query movie info
            movie_info = cb_model.get_movie_info(movie_input)

            if movie_info is not None:
                st.success(f"✅ Found: **{movie_info.get('title', movie_input)}**")
                info_col1, info_col2, info_col3 = st.columns(3)
                info_col1.metric("🎭 Genre",    movie_info.get('genres', 'N/A').replace('|', ' · '))
                info_col2.metric("⭐ Rating",   f"{movie_info.get('avg_rating', 0):.1f} / 5.0")
                info_col3.metric("📊 Reviews",  int(movie_info.get('rating_count', 0)))

            # Recommendations
            st.markdown(
                f'<div class="section-header">Top {len(recs)} Recommendations</div>',
                unsafe_allow_html=True
            )

            tab_cards, tab_table = st.tabs(["🃏 Card View", "📋 Table View"])

            with tab_cards:
                for i, row in recs.iterrows():
                    render_movie_card(
                        rank=i + 1,
                        title=row['title'],
                        genres=row.get('genres', ''),
                        avg_rating=row.get('avg_rating', 0),
                        score=row.get(score_col, 0),
                        score_label=score_label
                    )

            with tab_table:
                display_df = recs[['title', 'genres', 'avg_rating', score_col]].copy()
                display_df.columns = ['Title', 'Genres', 'Avg Rating', score_label]
                display_df[score_label] = (display_df[score_label] * 100).round(1).astype(str) + "%"
                st.dataframe(display_df, use_container_width=True, hide_index=True)

            # Sentiment for the searched movie
            st.markdown(
                '<div class="section-header">💬 Review Sentiment</div>',
                unsafe_allow_html=True
            )
            reviews = get_sample_reviews(movie_input)
            summary = sa.summarise(reviews)

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Overall", f"{summary['overall_emoji']} {summary['overall_sentiment']}")
            s2.metric("😊 Positive", f"{summary['positive_pct']}%")
            s3.metric("😐 Neutral",  f"{summary['neutral_pct']}%")
            s4.metric("😞 Negative", f"{summary['negative_pct']}%")

            # Sentiment bar chart
            fig = go.Figure(go.Bar(
                x=['Positive', 'Neutral', 'Negative'],
                y=[summary['positive_pct'], summary['neutral_pct'], summary['negative_pct']],
                marker_color=['#00d26a', '#ffa500', '#e50914'],
                text=[f"{v}%" for v in
                      [summary['positive_pct'], summary['neutral_pct'], summary['negative_pct']]],
                textposition='outside'
            ))
            fig.update_layout(
                title=f"Review Sentiment Distribution – {movie_input}",
                yaxis_title="Percentage (%)",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                height=320
            )
            st.plotly_chart(fig, use_container_width=True)

            # Individual review sentiments
            with st.expander("📝 View Individual Review Sentiments"):
                for rev in summary['df'].itertuples():
                    color = {
                        'Positive': 'sentiment-positive',
                        'Neutral':  'sentiment-neutral',
                        'Negative': 'sentiment-negative'
                    }[rev.sentiment]
                    st.markdown(
                        f'<span class="{color}">{rev.emoji} {rev.sentiment}</span>'
                        f' &nbsp; *"{rev.text[:120]}..."* '
                        f'&nbsp; `compound: {rev.compound}`',
                        unsafe_allow_html=True
                    )


# ─────────────────────────────────────────────
# PAGE: DATA EXPLORATION
# ─────────────────────────────────────────────

def page_eda(movies_df, ratings_df, eda_stats):
    st.title("📊 Data Exploration")
    st.markdown("Explore the MovieLens dataset used to train the recommendation models.")
    st.markdown("---")

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🎬 Total Movies",  eda_stats['total_movies'])
    k2.metric("⭐ Total Ratings", f"{eda_stats['total_ratings']:,}")
    k3.metric("👤 Total Users",   eda_stats['total_users'])
    k4.metric("📈 Avg Rating",    eda_stats['avg_rating'])

    st.markdown("---")

    col_left, col_right = st.columns(2)

    # Rating distribution
    with col_left:
        st.subheader("⭐ Rating Distribution")
        rating_dist = eda_stats['rating_distribution']
        fig1 = px.bar(
            x=rating_dist.index.astype(str),
            y=rating_dist.values,
            labels={'x': 'Rating', 'y': 'Count'},
            color=rating_dist.values,
            color_continuous_scale='Reds',
            title="How Users Rate Movies"
        )
        fig1.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            showlegend=False,
            coloraxis_showscale=False
        )
        st.plotly_chart(fig1, use_container_width=True)

    # Genre distribution
    with col_right:
        st.subheader("🎭 Top Genres")
        genre_data = eda_stats['top_genres']
        fig2 = px.bar(
            x=genre_data.values,
            y=genre_data.index,
            orientation='h',
            labels={'x': 'Number of Movies', 'y': 'Genre'},
            color=genre_data.values,
            color_continuous_scale='Blues',
            title="Most Common Genres"
        )
        fig2.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            showlegend=False,
            coloraxis_showscale=False,
            yaxis={'categoryorder': 'total ascending'}
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Top-rated movies
    st.subheader("🏆 Top Rated Movies")
    top_movies = eda_stats['top_rated_movies']
    if not top_movies.empty:
        fig3 = px.bar(
            top_movies,
            x='avg_rating',
            y='title',
            orientation='h',
            color='avg_rating',
            color_continuous_scale='RdYlGn',
            hover_data=['genres', 'rating_count'],
            title="Top Movies by Average Rating"
        )
        fig3.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            showlegend=False,
            coloraxis_showscale=False,
            yaxis={'categoryorder': 'total ascending'},
            height=420
        )
        st.plotly_chart(fig3, use_container_width=True)

    # Raw data preview
    with st.expander("📂 Raw Movies Data (first 20 rows)"):
        st.dataframe(
            movies_df[['title', 'genres', 'avg_rating', 'rating_count']].head(20),
            use_container_width=True
        )


# ─────────────────────────────────────────────
# PAGE: COLLABORATIVE FILTERING
# ─────────────────────────────────────────────

def page_collaborative(cf_model, ratings_df):
    st.title("🤝 Collaborative Filtering")
    st.markdown(
        "User-Based Collaborative Filtering finds users with similar taste "
        "and recommends movies they liked that you haven't seen yet."
    )
    st.markdown("---")

    # Explanation
    with st.expander("ℹ️ How does Collaborative Filtering work?"):
        st.markdown("""
        **Steps:**
        1. Build a **User × Movie** rating matrix
        2. Use **KNN (K-Nearest Neighbours)** with cosine similarity to find similar users
        3. Identify movies those users rated highly that the target user hasn't seen
        4. Rank and return the top recommendations

        **Advantages:**
        - Discovers movies outside the current genre/style
        - Improves with more user data (the cold-start problem aside)

        **Limitations:**
        - Needs sufficient rating history per user
        - Cold-start problem for new users/movies
        """)

    # User selection
    available_users = sorted(ratings_df['userId'].unique())
    user_id = st.selectbox(
        "👤 Select a User ID",
        options=available_users[:50],
        index=0,
        format_func=lambda x: f"User #{x}"
    )

    n_recs = st.slider("Number of Recommendations", 5, 20, 10, key="cf_n")

    if st.button("Get Collaborative Recommendations 🤝", use_container_width=True):
        with st.spinner("Finding similar users..."):
            recs = cf_model.recommend_for_user(user_id, n=n_recs)

        if recs.empty:
            st.warning("Not enough data for this user.")
        else:
            st.success(f"✅ Top {len(recs)} recommendations for **User #{user_id}**")
            st.dataframe(recs, use_container_width=True, hide_index=True)

            # User's actual ratings
            st.subheader("📜 This User's Rating History")
            user_hist = ratings_df[ratings_df['userId'] == user_id].sort_values(
                'rating', ascending=False
            ).head(10)
            st.dataframe(user_hist[['movieId', 'rating']], use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: SENTIMENT ANALYSIS
# ─────────────────────────────────────────────

def page_sentiment(sa):
    st.title("💬 Sentiment Analysis")
    st.markdown(
        "Analyse movie reviews using **VADER** – "
        "a lexicon-based sentiment analyser optimised for social media text."
    )
    st.markdown("---")

    tab_single, tab_batch = st.tabs(["Single Review", "Batch Analysis"])

    # ── Single review ──────────────────────────────────────────────────────
    with tab_single:
        st.subheader("Analyse a Single Review")
        user_review = st.text_area(
            "Enter a movie review:",
            height=150,
            placeholder="Type or paste a movie review here..."
        )

        if st.button("Analyse Sentiment 🔍", key="btn_single"):
            if user_review.strip():
                result = sa.analyse(user_review)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Sentiment", f"{result['emoji']} {result['sentiment']}")
                c2.metric("Compound Score", result['compound'])
                c3.metric("Positive",  result['pos'])
                c4.metric("Negative",  result['neg'])

                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result['compound'],
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "VADER Compound Score"},
                    gauge={
                        'axis': {'range': [-1, 1]},
                        'bar':  {'color': "#e50914"},
                        'steps': [
                            {'range': [-1, -0.05], 'color': '#ff4444'},
                            {'range': [-0.05, 0.05], 'color': '#ffa500'},
                            {'range': [0.05, 1],   'color': '#00d26a'}
                        ],
                        'threshold': {
                            'line': {'color': 'white', 'width': 3},
                            'thickness': 0.75,
                            'value': result['compound']
                        }
                    }
                ))
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white',
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Please enter a review to analyse.")

    # ── Batch analysis ─────────────────────────────────────────────────────
    with tab_batch:
        st.subheader("Analyse Sample Reviews for a Movie")
        movie_for_sentiment = st.text_input(
            "Enter movie name to load sample reviews:",
            placeholder="e.g. The Dark Knight"
        )

        if st.button("Analyse Sample Reviews 📊", key="btn_batch"):
            reviews = get_sample_reviews(movie_for_sentiment)
            summary = sa.summarise(reviews)

            st.success(
                f"Overall Sentiment: {summary['overall_emoji']} **{summary['overall_sentiment']}** "
                f"(avg compound: {summary['avg_compound']})"
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("😊 Positive", f"{summary['positive_count']} ({summary['positive_pct']}%)")
            c2.metric("😐 Neutral",  f"{summary['neutral_count']} ({summary['neutral_pct']}%)")
            c3.metric("😞 Negative", f"{summary['negative_count']} ({summary['negative_pct']}%)")

            # Pie chart
            fig = px.pie(
                names=['Positive', 'Neutral', 'Negative'],
                values=[summary['positive_pct'], summary['neutral_pct'], summary['negative_pct']],
                color_discrete_sequence=['#00d26a', '#ffa500', '#e50914'],
                title="Sentiment Distribution"
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)

            # Full table
            st.dataframe(
                summary['df'][['text', 'sentiment', 'compound', 'pos', 'neu', 'neg']],
                use_container_width=True,
                hide_index=True
            )


# ─────────────────────────────────────────────
# PAGE: EVALUATION METRICS
# ─────────────────────────────────────────────

def page_evaluation(cb_model, ratings_df):
    st.title("📈 Evaluation Metrics")
    st.markdown(
        "Assess the quality of the recommendation engine using "
        "**Precision@N**, **Recall@N**, and **F1 Score**."
    )
    st.markdown("---")

    with st.expander("ℹ️ What do these metrics mean?"):
        st.markdown("""
        | Metric | Formula | Meaning |
        |--------|---------|---------|
        | **Precision@N** | Hits / N | What fraction of N recommendations were actually good? |
        | **Recall@N** | Hits / Relevant | What fraction of good movies were found in the top N? |
        | **F1 Score** | 2·P·R / (P+R) | Harmonic mean of Precision and Recall |

        A **"hit"** = the user actually rated that movie ≥ 4.0 stars.
        """)

    n_eval = st.slider("Recommendation List Size (N)", 5, 20, 10)

    if st.button("Run Evaluation ⚙️", use_container_width=True):
        with st.spinner("Evaluating recommendations on test users..."):
            metrics = evaluate_recommendations(ratings_df, cb_model, n=n_eval)

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Precision@{n_eval}", f"{metrics['precision']:.4f}",
                  delta=f"{metrics['precision']*100:.1f}%")
        c2.metric(f"Recall@{n_eval}",    f"{metrics['recall']:.4f}",
                  delta=f"{metrics['recall']*100:.1f}%")
        c3.metric("F1 Score",            f"{metrics['f1']:.4f}",
                  delta=f"{metrics['f1']*100:.1f}%")

        # Radar chart
        categories = ['Precision', 'Recall', 'F1 Score']
        values     = [metrics['precision'], metrics['recall'], metrics['f1']]

        fig = go.Figure(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor='rgba(229, 9, 20, 0.25)',
            line_color='#e50914',
            name='Metrics'
        ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], color='white'),
                angularaxis=dict(color='white')
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            title="Evaluation Metrics Radar",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────

def page_about():
    st.title("ℹ️ About This Project")
    st.markdown("""
    ## 🎬 Movie Recommendation System

    An end-to-end machine learning project built as part of an **internship programme**,
    demonstrating multiple recommendation strategies on the **MovieLens dataset**.

    ---

    ### 🧠 Techniques Used

    | Technique | Library | Purpose |
    |-----------|---------|---------|
    | TF-IDF Vectorisation | scikit-learn | Convert movie metadata to numeric vectors |
    | Cosine Similarity | scikit-learn | Measure how similar two movies are |
    | K-Nearest Neighbours | scikit-learn | Find users with similar taste |
    | VADER Sentiment | NLTK | Classify reviews as Positive / Neutral / Negative |
    | Hybrid Blending | Custom | Combine content + collaborative scores |

    ---

    ### 📁 Project Structure

    ```
    movie_recommendation_system/
    ├── app.py                  # Streamlit web application
    ├── recommendation.py       # CB + CF + Hybrid models
    ├── sentiment.py            # VADER sentiment analysis
    ├── data_preprocessing.py   # Data loading & cleaning
    ├── requirements.txt        # Python dependencies
    ├── README.md               # Setup & usage guide
    └── data/                   # MovieLens CSV files (optional)
        ├── movies.csv
        └── ratings.csv
    ```

    ---

    ### 🚀 How to Run

    ```bash
    pip install -r requirements.txt
    streamlit run app.py
    ```

    ---

    ### 👨‍💻 Tech Stack
    Python · Streamlit · pandas · scikit-learn · NLTK · Plotly
    """)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # ── Load data ──────────────────────────────────────────────────────────
    with st.spinner("⏳ Loading data and training models..."):
        movies_df, ratings_df, eda_stats = load_and_preprocess()
        cb_model, cf_model, hybrid, sa   = load_models(movies_df, ratings_df)

    # ── Sidebar navigation ─────────────────────────────────────────────────
    page, n_recs, algo = render_sidebar(movies_df)

    # ── Route to page ──────────────────────────────────────────────────────
    if page == "🏠 Home & Recommendations":
        page_home(movies_df, cb_model, hybrid, sa, n_recs, algo)

    elif page == "📊 Data Exploration":
        page_eda(movies_df, ratings_df, eda_stats)

    elif page == "🤝 Collaborative Filtering":
        page_collaborative(cf_model, ratings_df)

    elif page == "💬 Sentiment Analysis":
        page_sentiment(sa)

    elif page == "📈 Evaluation Metrics":
        page_evaluation(cb_model, ratings_df)

    elif page == "ℹ️  About":
        page_about()


if __name__ == '__main__':
    main()
