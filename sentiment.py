# =============================================================================
# sentiment.py
# Movie Recommendation System - Sentiment Analysis Module
# =============================================================================
# This module uses NLTK's VADER (Valence Aware Dictionary and sEntiment
# Reasoner) to analyse movie reviews and classify them as:
#   Positive  (compound score ≥  0.05)
#   Neutral   (compound score between -0.05 and 0.05)
#   Negative  (compound score ≤ -0.05)
# =============================================================================

import nltk
import re
import string
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# NLTK DOWNLOADS (run once)
# ─────────────────────────────────────────────

def download_nltk_resources():
    """Download all NLTK resources needed by this module."""
    resources = ['vader_lexicon', 'punkt', 'punkt_tab', 'stopwords', 'wordnet']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"⚠️  Could not download NLTK resource '{resource}': {e}")

download_nltk_resources()

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# ─────────────────────────────────────────────
# TEXT CLEANING
# ─────────────────────────────────────────────

def clean_text(text):
    """
    Clean raw review text for analysis.

    Steps:
      1. Convert to lowercase.
      2. Remove URLs.
      3. Remove HTML tags.
      4. Remove punctuation (except apostrophes – needed for VADER contractions).
      5. Remove extra whitespace.

    Note: We do NOT remove stop-words before VADER because VADER relies
          on context words like "not", "very", "but" for accurate scoring.

    Args:
        text (str): Raw review string.

    Returns:
        str: Cleaned text.
    """
    if not isinstance(text, str) or text.strip() == '':
        return ''

    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)          # Remove URLs
    text = re.sub(r'<[^>]+>', '', text)                  # Remove HTML tags
    text = re.sub(r'[^\w\s\']', ' ', text)               # Remove punctuation (keep apostrophe)
    text = re.sub(r'\s+', ' ', text).strip()             # Collapse whitespace

    return text


def preprocess_for_classification(text):
    """
    Deeper text preprocessing for token-level analysis / word clouds.

    Steps (applied AFTER VADER scoring):
      1. clean_text()
      2. Tokenise
      3. Remove stop-words
      4. Lemmatise

    Args:
        text (str): Raw review text.

    Returns:
        list[str]: List of processed tokens.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    tokens = word_tokenize(cleaned)

    try:
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = set()

    lemmatizer = WordNetLemmatizer()
    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if t not in stop_words and len(t) > 2 and t.isalpha()
    ]
    return tokens


# ─────────────────────────────────────────────
# SENTIMENT ANALYSER CLASS
# ─────────────────────────────────────────────

class SentimentAnalyzer:
    """
    Sentiment analysis using VADER – designed for short social-media-style text
    but works well for movie reviews.

    VADER scores text on four dimensions:
      - pos      : proportion of positive sentiment
      - neu      : proportion of neutral sentiment
      - neg      : proportion of negative sentiment
      - compound : overall normalised score in [-1, +1]

    Classification thresholds (standard VADER guidelines):
      compound ≥  0.05  → Positive
      compound ≤ -0.05  → Negative
      otherwise          → Neutral
    """

    POSITIVE_THRESHOLD =  0.05
    NEGATIVE_THRESHOLD = -0.05

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    # ── Single review ──────────────────────────────────────────────────────

    def analyse(self, text):
        """
        Analyse a single review string.

        Args:
            text (str): Review text.

        Returns:
            dict with keys:
                text         (str)   : Original text (truncated to 200 chars)
                cleaned_text (str)   : Cleaned version
                compound     (float) : VADER compound score
                pos          (float) : Positive component
                neu          (float) : Neutral component
                neg          (float) : Negative component
                sentiment    (str)   : 'Positive', 'Neutral', or 'Negative'
                emoji        (str)   : Visual indicator
                confidence   (float) : Absolute compound score (0–1)
        """
        cleaned = clean_text(text)

        if not cleaned:
            return self._empty_result(text)

        scores = self.vader.polarity_scores(cleaned)
        compound = scores['compound']

        sentiment = (
            'Positive' if compound >= self.POSITIVE_THRESHOLD
            else 'Negative' if compound <= self.NEGATIVE_THRESHOLD
            else 'Neutral'
        )

        emoji_map = {'Positive': '😊', 'Neutral': '😐', 'Negative': '😞'}

        return {
            'text':         text[:200],
            'cleaned_text': cleaned[:200],
            'compound':     round(compound, 4),
            'pos':          round(scores['pos'], 4),
            'neu':          round(scores['neu'], 4),
            'neg':          round(scores['neg'], 4),
            'sentiment':    sentiment,
            'emoji':        emoji_map[sentiment],
            'confidence':   round(abs(compound), 4)
        }

    def _empty_result(self, text=''):
        return {
            'text': text, 'cleaned_text': '',
            'compound': 0.0, 'pos': 0.0, 'neu': 1.0, 'neg': 0.0,
            'sentiment': 'Neutral', 'emoji': '😐', 'confidence': 0.0
        }

    # ── Batch analysis ────────────────────────────────────────────────────

    def analyse_batch(self, texts):
        """
        Analyse a list of reviews.

        Args:
            texts (list[str]): Review strings.

        Returns:
            pd.DataFrame: One row per review with all score columns.
        """
        results = [self.analyse(t) for t in texts]
        return pd.DataFrame(results)

    # ── Summary stats ─────────────────────────────────────────────────────

    def summarise(self, texts):
        """
        Analyse multiple reviews and return aggregate statistics.

        Args:
            texts (list[str]): Review strings.

        Returns:
            dict:
                total_reviews       (int)
                positive_count      (int)
                neutral_count       (int)
                negative_count      (int)
                positive_pct        (float)
                neutral_pct         (float)
                negative_pct        (float)
                avg_compound        (float)
                overall_sentiment   (str)
                overall_emoji       (str)
                df                  (pd.DataFrame) – full results
        """
        df = self.analyse_batch(texts)

        counts = df['sentiment'].value_counts()
        total  = len(df)

        pos = int(counts.get('Positive', 0))
        neu = int(counts.get('Neutral',  0))
        neg = int(counts.get('Negative', 0))

        avg_compound = round(df['compound'].mean(), 4)

        overall = (
            'Positive' if avg_compound >= self.POSITIVE_THRESHOLD
            else 'Negative' if avg_compound <= self.NEGATIVE_THRESHOLD
            else 'Neutral'
        )
        emoji_map = {'Positive': '😊', 'Neutral': '😐', 'Negative': '😞'}

        return {
            'total_reviews':     total,
            'positive_count':    pos,
            'neutral_count':     neu,
            'negative_count':    neg,
            'positive_pct':      round(pos / total * 100, 1) if total > 0 else 0,
            'neutral_pct':       round(neu / total * 100, 1) if total > 0 else 0,
            'negative_pct':      round(neg / total * 100, 1) if total > 0 else 0,
            'avg_compound':      avg_compound,
            'overall_sentiment': overall,
            'overall_emoji':     emoji_map[overall],
            'df':                df
        }


# ─────────────────────────────────────────────
# SAMPLE REVIEWS DATABASE
# ─────────────────────────────────────────────

# A dictionary of movie-title → list of sample reviews.
# These are used when real review data is unavailable.
SAMPLE_REVIEWS = {
    "default": [
        "This movie was absolutely fantastic! A must watch for everyone.",
        "Incredible storytelling and amazing performances by the cast.",
        "One of the best films I have seen in years. Truly outstanding.",
        "The plot was a bit slow at times but overall a decent watch.",
        "Not bad, but not great either. Average film, nothing special.",
        "I expected more. The ending was disappointing and predictable.",
        "Terrible movie. Complete waste of time. Do not bother watching.",
        "Some scenes were great but the script was very poorly written.",
        "A masterpiece of modern cinema. Deserves every award it got.",
        "The special effects were breathtaking and the acting was superb!"
    ],
    "the dark knight": [
        "The Dark Knight is a cinematic masterpiece! Heath Ledger is phenomenal.",
        "Best superhero movie ever made. The Joker stole every single scene.",
        "Absolutely brilliant film. The writing and direction are flawless.",
        "A bit too long and dark for my taste, but Ledger is unforgettable.",
        "Incredible movie. The bank heist opening alone is worth the watch.",
        "Not my favourite Batman but I can see why people love it so much.",
        "Overrated in my opinion. Good but not the greatest movie ever made.",
        "Heath Ledger's performance is beyond any acting I have ever seen.",
        "Dark, intense, and captivating from start to finish. A true classic.",
        "The score by Hans Zimmer elevates every single scene perfectly."
    ],
    "inception": [
        "Mind-blowing concept executed to near perfection. Truly original.",
        "Inception kept me on the edge of my seat the entire time.",
        "Confusing at times but visually stunning and intellectually stimulating.",
        "One of Nolan's best. The layered dream sequences are brilliant.",
        "Too complex for its own good but DiCaprio delivers a great performance.",
        "A masterpiece of imagination. The practical effects are incredible.",
        "Watched it three times and noticed something new each viewing.",
        "The ambiguous ending is frustrating but also genius filmmaking.",
        "Amazing movie but I needed a diagram to follow the plot!",
        "One of the most original blockbusters Hollywood has ever produced."
    ],
    "the matrix": [
        "Revolutionary. Changed science fiction and action movies forever.",
        "The philosophical depth combined with amazing action is unmatched.",
        "Mind-bending storytelling with groundbreaking special effects.",
        "An absolute classic. The red pill blue pill choice is iconic.",
        "Keanu Reeves was perfectly cast. The film aged remarkably well.",
        "Some of the sequels let it down but the original is flawless.",
        "One of the most influential films in Hollywood history. Essential.",
        "The bullet-time effect was game-changing when this was released.",
        "Still holds up twenty years later. A true science-fiction classic.",
        "The perfect blend of action, philosophy, and stunning visual effects."
    ]
}


def get_sample_reviews(movie_title):
    """
    Return sample reviews for a movie title, falling back to default reviews.

    Args:
        movie_title (str): Movie title to look up.

    Returns:
        list[str]: List of review strings.
    """
    key = movie_title.lower().strip()
    return SAMPLE_REVIEWS.get(key, SAMPLE_REVIEWS["default"])


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    analyser = SentimentAnalyzer()

    sample_reviews = [
        "This movie was absolutely brilliant and I loved every moment!",
        "Terrible film. Waste of money and two hours of my life.",
        "It was okay, nothing special but not bad either.",
        "One of the greatest performances I have ever witnessed.",
        "The plot was confusing and the acting was wooden and flat.",
    ]

    print("=" * 55)
    print("   SENTIMENT ANALYSIS – SAMPLE RESULTS")
    print("=" * 55)

    for review in sample_reviews:
        result = analyser.analyse(review)
        print(f"\n📝 Review : {result['text']}")
        print(f"   Sentiment : {result['emoji']} {result['sentiment']}")
        print(f"   Compound  : {result['compound']}")
        print(f"   Pos/Neu/Neg : {result['pos']} / {result['neu']} / {result['neg']}")

    print("\n\n── Batch Summary ──")
    summary = analyser.summarise(sample_reviews)
    print(f"Total     : {summary['total_reviews']}")
    print(f"Positive  : {summary['positive_count']} ({summary['positive_pct']}%)")
    print(f"Neutral   : {summary['neutral_count']}  ({summary['neutral_pct']}%)")
    print(f"Negative  : {summary['negative_count']} ({summary['negative_pct']}%)")
    print(f"Overall   : {summary['overall_emoji']} {summary['overall_sentiment']}")
