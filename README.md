# 🎬 Movie Recommendation System

An end-to-end Machine Learning project built with Python and Streamlit that recommends movies using Content-Based Filtering, Collaborative Filtering, and Sentiment Analysis on reviews.

---

## 📁 Project Structure

```
movie_recommendation_system/
├── app.py                  # Streamlit web application (main entry point)
├── recommendation.py       # Content-Based + Collaborative + Hybrid models
├── sentiment.py            # VADER sentiment analysis on reviews
├── data_preprocessing.py   # Data loading, cleaning, and feature engineering
├── requirements.txt        # Python package dependencies
├── README.md               # This file
└── data/                   # (Optional) Place MovieLens CSV files here
    ├── movies.csv
    └── ratings.csv
```

---

## ⚙️ Installation

### Step 1 – Clone or download the project
```bash
git clone <repo-url>
cd movie_recommendation_system
```

### Step 2 – Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 – Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 – (Optional) Add real MovieLens data
Download the MovieLens dataset from [Kaggle](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset) or [GroupLens](https://grouplens.org/datasets/movielens/).

Place `movies.csv` and `ratings.csv` inside a `data/` folder:
```
movie_recommendation_system/
└── data/
    ├── movies.csv
    └── ratings.csv
```

> **Note:** If no data files are found, the app automatically generates realistic sample data — no setup required!

---

## 🚀 Running the Application

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

---

## 🖥️ Application Pages

| Page | Description |
|------|-------------|
| 🏠 Home & Recommendations | Enter a movie name and get top-10 similar movies |
| 📊 Data Exploration | View dataset statistics, genre distribution, top-rated movies |
| 🤝 Collaborative Filtering | Get personalised recommendations by user ID |
| 💬 Sentiment Analysis | Analyse reviews — single or batch — using VADER |
| 📈 Evaluation Metrics | Measure Precision@N, Recall@N, and F1 Score |
| ℹ️ About | Project overview and tech stack |

---

## 🧠 ML Techniques

### 1. Content-Based Filtering (TF-IDF + Cosine Similarity)
- Converts movie genres and titles into TF-IDF vectors
- Computes pairwise cosine similarity between all movies
- Returns the most similar movies for any query title

### 2. Collaborative Filtering (User-Based KNN)
- Builds a User × Movie rating matrix
- Uses K-Nearest Neighbours with cosine metric to find similar users
- Recommends movies liked by similar users that the target hasn't seen

### 3. Hybrid Recommender
- Blends content-based score (60%) and collaborative score (40%)
- Provides more diverse, personalised recommendations

### 4. Sentiment Analysis (VADER)
- Uses NLTK's VADER lexicon for review analysis
- Classifies reviews as Positive / Neutral / Negative
- Works well on short, informal text without model training

---

## 📊 Sample Output

**Query:** "The Dark Knight"

| # | Title | Genres | Rating | Match |
|---|-------|--------|--------|-------|
| 1 | Batman Begins | Action · Crime | 4.2 | 92% |
| 2 | Joker | Crime · Drama | 4.1 | 88% |
| 3 | Inception | Action · Sci-Fi | 4.5 | 85% |
| 4 | The Prestige | Drama · Mystery | 4.3 | 82% |
| 5 | Se7en | Crime · Thriller | 4.4 | 80% |

**Sentiment Result:**
```
😊 Positive: 60% | 😐 Neutral: 30% | 😞 Negative: 10%
Overall: Positive (avg compound: 0.42)
```

---

## 📦 Dependencies

| Package | Version | Use |
|---------|---------|-----|
| streamlit | 1.28.0 | Web UI |
| pandas | 2.0.3 | Data manipulation |
| numpy | 1.24.3 | Numerical computing |
| scikit-learn | 1.3.0 | TF-IDF, KNN, cosine similarity |
| nltk | 3.8.1 | VADER sentiment analysis |
| plotly | 5.17.0 | Interactive charts |
| scipy | 1.11.3 | Sparse matrices |

---

## 🧪 Running Tests (Manual)

```bash
# Test preprocessing module
python data_preprocessing.py

# Test recommendation engine
python recommendation.py

# Test sentiment analysis
python sentiment.py
```

---

## 👨‍🎓 Internship Project Details

- **Project Title:** Movie Recommendation System
- **Domain:** Machine Learning / Recommender Systems
- **Dataset:** MovieLens (GroupLens Research)
- **Language:** Python 3.9+
- **Framework:** Streamlit

---

## 📌 Future Enhancements

- [ ] Matrix Factorisation (SVD / ALS)
- [ ] Deep Learning with Neural Collaborative Filtering
- [ ] Real-time TMDB/OMDB API for posters and metadata
- [ ] User authentication and persistent rating history
- [ ] Transformer-based review analysis (BERT)
- [ ] A/B testing framework for recommendation strategies

---

## 📄 License

This project is created for educational / internship purposes.
