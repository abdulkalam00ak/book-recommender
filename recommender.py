"""Hybrid real-time book recommender combining user input, recent reads, live API discovery, and quality priors."""

from __future__ import annotations

import logging
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from book_database import BookDatabase, LANGUAGE_LABELS
from live_book_api import LiveBookAPI, normalize_language_code

logger = logging.getLogger(__name__)


def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _book_document_text(book: Dict[str, Any]) -> str:
    """Build a rich text representation of a book (supports English, Hindi/Devanagari, and all scripts)."""
    title = str(book.get("title") or "")
    author = str(book.get("author") or "")
    genre = str(book.get("genre") or "")
    lang = str(book.get("language_name") or "")
    subjects = " ".join(str(s) for s in (book.get("subjects") or []))
    desc = str(book.get("description") or "")
    # Slightly repeat title, author, and genre to give them higher TF-IDF weight
    return f"{title} {title} {author} {author} {genre} {genre} {lang} {subjects} {desc}".strip()


def _bayesian_rating(avg_rating: Optional[float], ratings_count: int, prior_mean: float = 3.85, min_votes: float = 12.0) -> float:
    if avg_rating is None or avg_rating <= 0:
        return prior_mean
    v = float(max(0, ratings_count))
    r = float(max(1.0, min(5.0, avg_rating)))
    return (v / (v + min_votes)) * r + (min_votes / (v + min_votes)) * prior_mean


def _popularity_score(edition_count: int, ratings_count: int) -> float:
    """Normalize popularity to [0, 1] using log damping."""
    ed = math.log1p(max(0, edition_count))
    rc = math.log1p(max(0, ratings_count))
    raw = 0.45 * min(ed / math.log1p(300), 1.0) + 0.55 * min(rc / math.log1p(500), 1.0)
    return max(0.0, min(1.0, raw))


def _recency_weight(read_at: Optional[str]) -> float:
    """Exponential decay favoring recently read books while preserving older favorites."""
    dt = _parse_iso_datetime(read_at)
    if dt is None:
        return 0.75
    days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
    return 0.35 + 0.65 * math.exp(-days / 45.0)


def _fold_title(title: str) -> str:
    """Normalize titles so transliteration variants like Godan/Godaan/Godāna deduplicate cleanly."""
    import re
    import unicodedata

    t = unicodedata.normalize("NFKD", str(title or "").lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"[^a-z0-9\u0900-\u097f]+", " ", t).strip()
    # Collapse doubled Latin vowels (aa->a, ee->i, oo->u) for Indian transliteration matching
    t = re.sub(r"aa+", "a", t)
    t = re.sub(r"ee+", "i", t)
    t = re.sub(r"oo+", "u", t)
    return t


def _is_study_guide_or_summary(title: str) -> bool:
    low = str(title or "").strip().lower()
    return low.startswith((
        "summary of ",
        "summary:",
        "workbook for ",
        "study guide for ",
        "analysis of ",
        "trivia :",
        "trivia:",
        "trivia on ",
        "quiz on ",
        "companion to ",
    ))


def _rating_weight(user_rating: Optional[float]) -> float:
    """Map 1-5 user rating to signed preference weight."""
    if user_rating is None:
        return 0.85  # Assumed positive if user added it without rating
    r = float(user_rating)
    if r >= 4.5:
        return 1.30
    if r >= 4.0:
        return 1.05
    if r >= 3.0:
        return 0.60
    if r >= 2.0:
        return -0.25
    return -0.55


class HybridBookRecommender:
    """Multilingual hybrid recommender driven by user input, recent reads, and a live SQLite+API catalog."""

    def __init__(
        self,
        db: BookDatabase,
        api: Optional[LiveBookAPI] = None,
        legacy_model_path: str | Path | None = None,
    ):
        self.db = db
        self.api = api or LiveBookAPI()
        self.legacy_model = self._try_load_legacy_model(legacy_model_path)

    def _try_load_legacy_model(self, model_path: str | Path | None):
        """Optionally load legacy demographic RandomForest model if present and sklearn-compatible."""
        if model_path is None:
            model_path = Path(__file__).resolve().parent / "book_recommendation_model.pkl"
        path = Path(model_path)
        if not path.exists():
            return None
        try:
            from model_training import BookRecommendationModel

            m = BookRecommendationModel()
            m.load_model(str(path))
            # Quick smoke check for scikit-learn version compatibility
            _ = m.predict_rating(25, "Male", "sci_fi", 2020, 300, 400)
            return m
        except Exception as exc:
            logger.info("Legacy demographic model skipped (using hybrid engine): %s", exc)
            return None

    def _legacy_demographic_score(self, book: Dict[str, Any], user_age: Optional[int], user_gender: Optional[str]) -> Optional[float]:
        if self.legacy_model is None or user_age is None or not user_gender:
            return None
        genre_map = {
            "dark fantasy": "dark_fantasy",
            "children & fairy tales": "fairy_tales",
            "hindi literature": "hindi_novels",
            "science fiction": "sci_fi",
        }
        mapped = genre_map.get(str(book.get("genre") or "").lower())
        if mapped is None and book.get("language_code") == "hin":
            mapped = "hindi_novels"
        if mapped is None:
            return None
        try:
            pred = self.legacy_model.predict_rating(
                int(user_age),
                str(user_gender),
                mapped,
                int(book.get("publication_year") or 2015),
                int(book.get("pages") or 300),
                450,
            )
            return (float(pred) - 1.0) / 4.0  # Normalize [1,5] -> [0,1]
        except Exception:
            return None

    def compute_taste_profile(self, recent_reads: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize a user's reading profile from their recent reads."""
        if not recent_reads:
            return {
                "total_read": 0,
                "avg_user_rating": None,
                "top_languages": [],
                "top_genres": [],
                "top_authors": [],
                "top_subjects": [],
                "avg_year": None,
            }

        lang_weights: Counter[str] = Counter()
        genre_weights: Counter[str] = Counter()
        author_weights: Counter[str] = Counter()
        subject_weights: Counter[str] = Counter()
        ratings: List[float] = []
        years: List[Tuple[int, float]] = []

        for r in recent_reads:
            rw = _rating_weight(r.get("user_rating")) * _recency_weight(r.get("read_at"))
            if r.get("user_rating") is not None:
                ratings.append(float(r["user_rating"]))
            if rw <= 0:
                continue

            lc = str(r.get("language_code") or "und")
            lang_name = LANGUAGE_LABELS.get(lc, r.get("language_name") or lc.upper())
            lang_weights[lang_name] += rw

            genre = str(r.get("genre") or "Fiction")
            genre_weights[genre] += rw

            for author in (r.get("authors") or [r.get("author")]):
                a = str(author or "").strip()
                if a and a.lower() not in ("unknown author", "various"):
                    author_weights[a] += rw

            for subj in (r.get("subjects") or []):
                s = str(subj).strip()
                if s and s.lower() not in ("fiction", "general", "accessible book"):
                    subject_weights[s] += rw

            yr = r.get("publication_year")
            if yr and 1500 <= int(yr) <= 2030:
                years.append((int(yr), rw))

        avg_year = None
        if years:
            total_w = sum(w for _, w in years)
            if total_w > 0:
                avg_year = int(round(sum(y * w for y, w in years) / total_w))

        return {
            "total_read": len(recent_reads),
            "avg_user_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
            "top_languages": [(k, round(v, 2)) for k, v in lang_weights.most_common(5)],
            "top_genres": [(k, round(v, 2)) for k, v in genre_weights.most_common(6)],
            "top_authors": [(k, round(v, 2)) for k, v in author_weights.most_common(6)],
            "top_subjects": [(k, round(v, 2)) for k, v in subject_weights.most_common(10)],
            "avg_year": avg_year,
        }

    def recommend(
        self,
        user_query: str = "",
        user_id: str = "default",
        recent_reads: Optional[Sequence[Dict[str, Any]]] = None,
        preferred_languages: Optional[Sequence[str]] = None,
        preferred_genres: Optional[Sequence[str]] = None,
        user_age: Optional[int] = None,
        user_gender: Optional[str] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        exclude_read: bool = True,
        live_expand: bool = True,
        n_recommendations: int = 10,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Generate personalized book recommendations with explanations and metadata."""
        reads = list(recent_reads) if recent_reads is not None else self.db.get_recent_reads(user_id=user_id)
        langs = [normalize_language_code(l) for l in (preferred_languages or []) if l and l != "all"]
        genres = [str(g).strip() for g in (preferred_genres or []) if g]
        query = (user_query or "").strip()

        live_added = 0
        if live_expand and (query or reads):
            try:
                live_added = self.api.discover_for_context(
                    self.db,
                    user_query=query,
                    recent_reads=reads,
                    preferred_languages=langs,
                    max_queries=3 if query else 2,
                    per_query_limit=12,
                )
            except Exception as exc:
                logger.warning("Live expansion failed (falling back to local DB): %s", exc)

        # Fetch candidate pool from SQLite (prefer authentic primary language when filtered)
        candidates = self.db.get_all_books(
            languages=langs or None,
            genres=genres or None,
            primary_language_only=bool(langs),
        )
        # If strict primary language + genre filter returns too few, relax genre first, then include translations
        if len(candidates) < max(5, n_recommendations) and genres:
            candidates = self.db.get_all_books(languages=langs or None, primary_language_only=bool(langs))
        if len(candidates) < max(5, n_recommendations) and langs:
            candidates = self.db.get_all_books(languages=langs or None, genres=genres or None, primary_language_only=False)

        if min_year is not None or max_year is not None:
            filtered = []
            for b in candidates:
                yr = b.get("publication_year")
                if yr is None:
                    filtered.append(b)
                    continue
                if min_year is not None and int(yr) < int(min_year):
                    continue
                if max_year is not None and int(yr) > int(max_year):
                    continue
                filtered.append(b)
            if filtered:
                candidates = filtered

        read_ids = {str(r["book_id"]) for r in reads}
        read_titles = {_fold_title(r.get("title") or "") for r in reads if _fold_title(r.get("title") or "")}
        if exclude_read and read_ids:
            candidates = [
                b for b in candidates
                if str(b["book_id"]) not in read_ids
                and _fold_title(b.get("title") or "") not in read_titles
            ]

        if not candidates:
            return [], {"live_added": live_added, "candidates_scored": 0, "taste_profile": self.compute_taste_profile(reads)}

        # Build TF-IDF space across candidates + recent reads (supports Hindi/Devanagari + English)
        candidate_docs = [_book_document_text(b) for b in candidates]
        read_docs = [_book_document_text(r) for r in reads]
        all_docs = candidate_docs + read_docs

        word_vec = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=1,
            max_features=12000,
            sublinear_tf=True,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=15000,
            sublinear_tf=True,
        )

        tfidf_word = word_vec.fit_transform(all_docs)
        tfidf_char = char_vec.fit_transform(all_docs)
        n_cand = len(candidates)
        cand_word = tfidf_word[:n_cand]
        cand_char = tfidf_char[:n_cand]

        # Query similarity vector
        query_sims = np.zeros(n_cand, dtype=float)
        if query:
            q_w = word_vec.transform([query])
            q_c = char_vec.transform([query])
            sim_w = cosine_similarity(cand_word, q_w).ravel()
            sim_c = cosine_similarity(cand_char, q_c).ravel()
            query_sims = 0.68 * sim_w + 0.32 * sim_c
            # Normalize max softly if there's meaningful signal
            q_max = float(query_sims.max()) if len(query_sims) else 0.0
            if q_max > 0.05:
                query_sims = np.clip(query_sims / max(q_max, 0.35), 0.0, 1.0)

        # Recent reads similarity vector (rating-weighted & recency-decayed)
        history_sims = np.zeros(n_cand, dtype=float)
        liked_authors: Dict[str, Tuple[float, str]] = {}
        liked_subjects: Counter[str] = Counter()
        liked_genres: Counter[str] = Counter()
        liked_langs: Counter[str] = Counter()
        year_weights: List[Tuple[int, float]] = []
        subject_source_title: Dict[str, str] = {}
        genre_source_title: Dict[str, str] = {}

        if reads:
            read_word = tfidf_word[n_cand:]
            read_char = tfidf_char[n_cand:]
            weights = np.array(
                [_rating_weight(r.get("user_rating")) * _recency_weight(r.get("read_at")) for r in reads],
                dtype=float,
            )
            pos_mask = weights > 0
            if pos_mask.any():
                pos_weights = weights[pos_mask]
                pos_weights = pos_weights / pos_weights.sum()
                # Weighted cosine similarity per positive read
                sim_mat_w = cosine_similarity(cand_word, read_word[pos_mask])
                sim_mat_c = cosine_similarity(cand_char, read_char[pos_mask])
                sim_mat = 0.65 * sim_mat_w + 0.35 * sim_mat_c
                history_sims = sim_mat.dot(pos_weights)

            # Negative adjustment for disliked recent reads (< 3 stars)
            neg_mask = weights < 0
            if neg_mask.any():
                neg_weights = np.abs(weights[neg_mask])
                neg_weights = neg_weights / neg_weights.sum()
                neg_sim = cosine_similarity(cand_word, read_word[neg_mask]).dot(neg_weights)
                history_sims = np.clip(history_sims - 0.35 * neg_sim, -0.5, 1.0)

            h_max = float(history_sims.max()) if len(history_sims) else 0.0
            if h_max > 0.04:
                history_sims = np.clip(history_sims / max(h_max, 0.32), 0.0, 1.0)
            else:
                history_sims = np.clip(history_sims, 0.0, 1.0)

            for r, w in zip(reads, weights):
                title = str(r.get("title") or "")
                for a in (r.get("authors") or [r.get("author")]):
                    a_clean = str(a or "").strip()
                    if a_clean and a_clean.lower() not in ("unknown author", "various"):
                        key = a_clean.lower()
                        prev_w, _ = liked_authors.get(key, (0.0, title))
                        liked_authors[key] = (prev_w + w, title if w >= prev_w else liked_authors.get(key, (0, title))[1])
                if w > 0:
                    g = str(r.get("genre") or "")
                    if g:
                        liked_genres[g.lower()] += w
                        genre_source_title.setdefault(g.lower(), title)
                    lc = str(r.get("language_code") or "und")
                    if lc != "und":
                        liked_langs[lc] += w
                    for s in (r.get("subjects") or []):
                        s_low = str(s).strip().lower()
                        if len(s_low) >= 4 and s_low not in ("fiction", "general", "literature"):
                            liked_subjects[s_low] += w
                            subject_source_title.setdefault(s_low, title)
                    yr = r.get("publication_year")
                    if yr and 1500 <= int(yr) <= 2030:
                        year_weights.append((int(yr), w))

        preferred_avg_year = None
        if year_weights:
            tw = sum(w for _, w in year_weights)
            if tw > 0:
                preferred_avg_year = sum(y * w for y, w in year_weights) / tw

        has_query = bool(query)
        has_history = bool(reads)

        # Dynamic blending weights depending on available signals
        if has_query and has_history:
            w_query, w_history, w_meta, w_quality = 0.42, 0.28, 0.16, 0.14
        elif has_query:
            w_query, w_history, w_meta, w_quality = 0.62, 0.00, 0.10, 0.28
        elif has_history:
            w_query, w_history, w_meta, w_quality = 0.00, 0.44, 0.34, 0.22
        else:
            w_query, w_history, w_meta, w_quality = 0.00, 0.00, 0.05, 0.95

        query_tokens = [t.lower() for t in query.split() if len(t) >= 2]
        scored: List[Dict[str, Any]] = []

        for idx, book in enumerate(candidates):
            reasons: List[str] = []

            q_score = float(query_sims[idx])
            if has_query:
                low_title = str(book.get("title") or "").lower()
                low_author = str(book.get("author") or "").lower()
                if query.lower() in low_title or query.lower() in low_author:
                    q_score = min(1.0, q_score + 0.35)
                    reasons.append(f"Direct match for “{query}”")
                elif q_score >= 0.45:
                    matched = [t for t in query_tokens if t in low_title or t in low_author or t in str(book.get("subjects")).lower()]
                    if matched:
                        reasons.append(f"Matches your input ({', '.join(matched[:3])})")
                    else:
                        reasons.append("Closely matches your search mood/topic")

            h_score = float(history_sims[idx])
            meta_score = 0.0

            if has_history:
                # Author affinity
                best_author_w = 0.0
                best_author_src = ""
                for a in (book.get("authors") or [book.get("author")]):
                    key = str(a or "").strip().lower()
                    if key in liked_authors:
                        aw, src_t = liked_authors[key]
                        if abs(aw) > abs(best_author_w):
                            best_author_w = aw
                            best_author_src = src_t
                if best_author_w > 0:
                    meta_score += 0.42
                    reasons.append(f"Same author as “{best_author_src}”")
                elif best_author_w < 0:
                    meta_score -= 0.35

                # Genre affinity
                bg = str(book.get("genre") or "").lower()
                if bg in liked_genres:
                    total_gw = sum(liked_genres.values()) or 1.0
                    g_share = min(1.0, (liked_genres[bg] / total_gw) * 2.0)
                    meta_score += 0.25 * g_share
                    src = genre_source_title.get(bg)
                    if src and len(reasons) < 3:
                        reasons.append(f"Because you read “{src}” ({book.get('genre')})")

                # Subject overlap
                subj_hits = []
                for s in (book.get("subjects") or []):
                    sl = str(s).strip().lower()
                    if sl in liked_subjects:
                        subj_hits.append(str(s).strip())
                if subj_hits:
                    meta_score += min(0.22, 0.08 * len(subj_hits))
                    if len(reasons) < 3:
                        reasons.append(f"Similar themes: {', '.join(subj_hits[:2])}")

                # Language affinity (only boost when user didn't already filter strictly)
                bl = str(book.get("language_code") or "und")
                if not langs and bl in liked_langs:
                    total_lw = sum(liked_langs.values()) or 1.0
                    meta_score += 0.14 * min(1.0, (liked_langs[bl] / total_lw) * 1.8)
                    if len(reasons) < 3:
                        reasons.append(f"Matches your preferred language ({book.get('language_name')})")

                # Era proximity
                by = book.get("publication_year")
                if preferred_avg_year and by and 1500 <= int(by) <= 2030:
                    diff = abs(int(by) - preferred_avg_year)
                    if diff <= 15:
                        meta_score += 0.08
                meta_score = max(-0.4, min(1.0, meta_score))

            if has_query and genres and book.get("genre") in genres:
                meta_score = min(1.0, meta_score + 0.25)

            # Quality & real-world popularity
            bayes = _bayesian_rating(book.get("avg_rating"), int(book.get("ratings_count") or 0))
            rating_norm = (bayes - 1.0) / 4.0  # [0, 1]
            pop_norm = _popularity_score(int(book.get("edition_count") or 1), int(book.get("ratings_count") or 0))
            quality_score = 0.62 * rating_norm + 0.38 * pop_norm

            # Optional gentle demographic blend from legacy RandomForest model
            demo_score = self._legacy_demographic_score(book, user_age, user_gender)
            if demo_score is not None:
                quality_score = 0.85 * quality_score + 0.15 * demo_score

            final_score = (
                w_query * q_score
                + w_history * h_score
                + w_meta * meta_score
                + w_quality * quality_score
            )
            # Demote unofficial summaries / workbooks unless explicitly requested
            if _is_study_guide_or_summary(book.get("title", "")) and "summary" not in query.lower():
                final_score *= 0.45

            # Ensure well-reasoned fallback explanation
            if not reasons:
                if book.get("avg_rating") and int(book.get("ratings_count") or 0) >= 5:
                    reasons.append(f"Acclaimed {book.get('language_name', '').split(' ')[0]} book ({book['avg_rating']:.1f}★)")
                elif int(book.get("edition_count") or 1) >= 10:
                    reasons.append(f"Widely published classic ({book['edition_count']} editions)")
                else:
                    reasons.append(f"Popular in {book.get('genre', 'Fiction')}")

            match_pct = int(round(max(25.0, min(99.0, 25.0 + final_score * 74.0))))

            item = dict(book)
            item["match_score"] = round(float(final_score), 4)
            item["match_pct"] = match_pct
            item["bayesian_rating"] = round(bayes, 2)
            item["reasons"] = reasons[:3]
            item["score_breakdown"] = {
                "query": round(q_score, 3),
                "recent_reads": round(h_score, 3),
                "metadata_affinity": round(meta_score, 3),
                "quality": round(quality_score, 3),
            }
            scored.append(item)

        scored.sort(key=lambda x: (x["match_score"], x.get("ratings_count") or 0, x.get("edition_count") or 1), reverse=True)

        # Diversity & deduplication pass
        author_counts: Counter[str] = Counter()
        seen_folded_titles: set[str] = set()
        final_list: List[Dict[str, Any]] = []
        overflow: List[Dict[str, Any]] = []

        # Cold-start balance: showcase both Hindi & English + global gems when no filter/query/history is set
        balance_cold_start = (not has_query and not has_history and not langs)

        if balance_cold_start:
            hin_pool = [x for x in scored if x.get("language_code") == "hin"]
            eng_pool = [x for x in scored if x.get("language_code") == "eng"]
            other_pool = [x for x in scored if x.get("language_code") not in ("hin", "eng")]
            target_hin = max(1, n_recommendations // 3)
            target_other = max(1, n_recommendations // 6) if other_pool else 0
            target_eng = max(1, n_recommendations - target_hin - target_other)
            buckets = [(eng_pool, target_eng), (hin_pool, target_hin), (other_pool, target_other)]
            for pool, cap in buckets:
                picked = 0
                for item in pool:
                    ft = _fold_title(item.get("title") or "")
                    a_key = str(item.get("author") or "").split(",")[0].strip().lower()
                    if ft and ft in seen_folded_titles:
                        continue
                    if author_counts[a_key] >= 1:
                        overflow.append(item)
                        continue
                    final_list.append(item)
                    if ft:
                        seen_folded_titles.add(ft)
                    author_counts[a_key] += 1
                    picked += 1
                    if picked >= cap:
                        break
            # Interleave English / Hindi nicely for visual balance
            eng_picked = [b for b in final_list if b.get("language_code") == "eng"]
            hin_picked = [b for b in final_list if b.get("language_code") == "hin"]
            oth_picked = [b for b in final_list if b.get("language_code") not in ("eng", "hin")]
            interleaved: List[Dict[str, Any]] = []
            while eng_picked or hin_picked or oth_picked:
                if eng_picked:
                    interleaved.append(eng_picked.pop(0))
                if hin_picked:
                    interleaved.append(hin_picked.pop(0))
                if oth_picked and (len(interleaved) % 3 == 2 or (not eng_picked and not hin_picked)):
                    interleaved.append(oth_picked.pop(0))
            final_list = interleaved[:n_recommendations]
        else:
            for item in scored:
                ft = _fold_title(item.get("title") or "")
                if ft and ft in seen_folded_titles:
                    continue
                a_key = str(item.get("author") or "").split(",")[0].strip().lower()
                query_mentions_author = has_query and a_key and a_key in query.lower()

                if not query_mentions_author and author_counts[a_key] >= 2:
                    overflow.append(item)
                    continue

                final_list.append(item)
                if ft:
                    seen_folded_titles.add(ft)
                author_counts[a_key] += 1
                if len(final_list) >= n_recommendations:
                    break

        if len(final_list) < n_recommendations:
            for item in overflow + scored:
                ft = _fold_title(item.get("title") or "")
                if ft and ft in seen_folded_titles:
                    continue
                if item.get("book_id") in {x.get("book_id") for x in final_list}:
                    continue
                final_list.append(item)
                if ft:
                    seen_folded_titles.add(ft)
                if len(final_list) >= n_recommendations:
                    break

        meta = {
            "live_added": live_added,
            "candidates_scored": len(candidates),
            "used_legacy_model": self.legacy_model is not None and user_age is not None,
            "taste_profile": self.compute_taste_profile(reads),
        }
        return final_list, meta

    def recommend_similar_to_book(
        self,
        book_id: str,
        n_recommendations: int = 8,
        live_expand: bool = True,
    ) -> List[Dict[str, Any]]:
        """Find published books similar to a specific book (one-click 'More Like This')."""
        target = self.db.get_book(book_id)
        if not target:
            return []
        pseudo_read = dict(target)
        pseudo_read["user_rating"] = 5.0
        pseudo_read["read_at"] = datetime.now(timezone.utc).isoformat()
        recs, _ = self.recommend(
            user_query="",
            recent_reads=[pseudo_read],
            preferred_languages=None,
            exclude_read=True,
            live_expand=live_expand,
            n_recommendations=n_recommendations,
        )
        return recs
