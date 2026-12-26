# BookWise — Real-Time Multilingual Book Recommender

A real-time, multilingual book recommendation system powered by the **Open Library API** (zero API key required, covering millions of published books across **Hindi, English, Bengali, Tamil, Marathi, Urdu, Telugu, Malayalam, Gujarati, Punjabi, Japanese, French, Spanish**, and more), a persistent **SQLite** catalog (`books_catalog.db`), and a **hybrid ML recommender** driven by both **user input** and **recent reads**.

## Key Features

- **Real-Time Published Book Database (`live_book_api.py` + `book_database.py`)**
  - Searches live published books from **Open Library** (plus optional **Google Books API** enrichment when `GOOGLE_BOOKS_API_KEY` is set).
  - Supports **every major language**, with automatic Unicode script detection (Devanagari/Hindi, Bengali, Tamil, Telugu, Gujarati, Malayalam, Kannada, Punjabi, Urdu, Japanese, Korean, Chinese, Cyrillic, etc.) and ISO language normalization.
  - Every discovered book is automatically persisted in `books_catalog.db` (SQLite) with real covers, authors, ISBN, page count, publication year, subjects, average rating, edition count, Open Library link, and real Amazon India search link.
- **Hybrid Personalized Recommender (`recommender.py`)**
  - **User Input**: Natural-language mood, topic, title, author, or genre query in English or Hindi (Devanagari/transliterated), scored with Unicode word + character n-gram TF-IDF similarity.
  - **Recent Reads**: Persistent per-profile reading history stored in SQLite. Weights recent reads by **recency decay** and **1–5★ personal rating** (positive boost for liked books, gentle negative adjustment for disliked books), matching authors, subjects/genres, languages, and publication era.
  - **Real-Time Web Discovery**: Automatically queries Open Library for new books related to the user's input and recent reads, saving them to SQLite before ranking.
  - **Quality & Diversity**: Combines Bayesian-smoothed ratings, edition popularity, and author diversity re-ranking.
  - **Explainable Matches**: Shows match % and human-readable reasons (e.g., *Same author as “Godan”*, *Matches your input*, *Similar themes*).
  - Optional demographic boost compatible with the legacy `BookRecommendationModel` (`book_recommendation_model.pkl`) if installed scikit-learn matches.
- **Modern Streamlit UI (`streamlit_app.py`)**
  - **For You**: Input prompt, quick English & Hindi mood chips, language/genre/year filters, rich book cards with covers, **Mark as Read**, **More Like This**, and **Synopsis** loader.
  - **Live Book Search**: Search millions of published books worldwide by language and sort order; auto-saved to SQLite.
  - **My Recent Reads**: View your **Reading Taste Profile**, edit ratings/notes, remove books, filter by language, and quick-add books.
  - **Real-Time Catalog**: Live DB statistics, language/genre/decade charts, sync log, and on-demand Open Library syncing.

## Project Structure

- `book_database.py` — SQLite schema & CRUD for published books, recent reads, user profiles, and sync history.
- `live_book_api.py` — Open Library (+ optional Google Books) live client, language detection, genre mapping, and seeding helpers.
- `recommender.py` — Hybrid multilingual recommender engine + taste profile analyzer.
- `seed_database.py` — CLI script to pre-populate `books_catalog.db` with real Hindi, English, and global books.
- `streamlit_app.py` — Streamlit web application.
- `model_training.py`, `book_dataset_generator.py`, `book_recommendations_dataset.csv`, `book_recommendation_model.pkl` — Legacy demographic model files preserved for compatibility.

## Quick Start

```bash
pip install -r requirements.txt

# (Optional) Pre-seed the real-time SQLite database; streamlit_app.py also auto-seeds on first run
python seed_database.py

# Run the app
streamlit run streamlit_app.py
```

### Optional: Enable Google Books Enrichment

Set an environment variable before launching Streamlit if you also want Google Books API results merged alongside Open Library:

```bash
export GOOGLE_BOOKS_API_KEY="your-key-here"
streamlit run streamlit_app.py
```
