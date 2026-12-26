"""Real-time published book fetcher powered by Open Library (zero-key) and optional Google Books."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote_plus

import requests

from book_database import BookDatabase, LANGUAGE_LABELS, make_amazon_search_link

logger = logging.getLogger(__name__)

OPEN_LIBRARY_SEARCH_URL = "https://openlibrary.org/search.json"
OPEN_LIBRARY_BASE_URL = "https://openlibrary.org"
GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"

SEARCH_FIELDS = (
    "key,title,author_name,language,first_publish_year,subject,"
    "number_of_pages_median,ratings_average,ratings_count,cover_i,"
    "isbn,edition_count"
)

HEADERS = {
    "User-Agent": "BookRecommenderApp/2.0 (multilingual real-time book recommender)",
    "Accept": "application/json",
}

# Normalize 2-letter / 3-letter ISO codes to canonical Open Library 3-letter codes
ISO_LANG_MAP: Dict[str, str] = {
    "en": "eng",
    "eng": "eng",
    "hi": "hin",
    "hin": "hin",
    "bn": "ben",
    "ben": "ben",
    "ta": "tam",
    "tam": "tam",
    "te": "tel",
    "tel": "tel",
    "mr": "mar",
    "mar": "mar",
    "ur": "urd",
    "urd": "urd",
    "gu": "guj",
    "guj": "guj",
    "ml": "mal",
    "mal": "mal",
    "kn": "kan",
    "kan": "kan",
    "pa": "pan",
    "pan": "pan",
    "sa": "san",
    "san": "san",
    "or": "ori",
    "ori": "ori",
    "as": "asm",
    "asm": "asm",
    "ne": "nep",
    "nep": "nep",
    "fr": "fra",
    "fre": "fra",
    "fra": "fra",
    "es": "spa",
    "spa": "spa",
    "de": "deu",
    "ger": "deu",
    "deu": "deu",
    "ja": "jpn",
    "jpn": "jpn",
    "ko": "kor",
    "kor": "kor",
    "zh": "zho",
    "chi": "zho",
    "zho": "zho",
    "ar": "ara",
    "ara": "ara",
    "ru": "rus",
    "rus": "rus",
    "pt": "por",
    "por": "por",
    "it": "ita",
    "ita": "ita",
    "nl": "nld",
    "dut": "nld",
    "nld": "nld",
    "tr": "tur",
    "tur": "tur",
    "fa": "per",
    "fas": "per",
    "per": "per",
}

# Genre mapping from Open Library subject tags
GENRE_RULES: List[Tuple[str, Sequence[str]]] = [
    ("Science Fiction", ("science fiction", "sci-fi", "cyberpunk", "space opera", "dystopia", "time travel", "alien", "robotics")),
    ("Dark Fantasy", ("dark fantasy", "grimdark", "gothic", "horror", "vampire", "supernatural", "occult")),
    ("Fantasy", ("fantasy", "magic", "dragons", "mythology", "epic fantasy", "high fantasy", "wizard")),
    ("Children & Fairy Tales", ("fairy tale", "children", "juvenile", "picture book", "fable", "nursery", "bedtime")),
    ("Young Adult", ("young adult", "coming of age", "teen")),
    ("Mystery & Thriller", ("mystery", "thriller", "detective", "crime", "suspense", "espionage", "murder", "noir")),
    ("Romance", ("romance", "love stor", "romantic")),
    ("Poetry", ("poetry", "poem", "verse", "ghazal", "shayari", "kavita", "haiku")),
    ("Drama", ("drama", "plays", "theater", "theatre", "tragedy")),
    ("Biography & Memoir", ("biography", "autobiography", "memoir", "letters", "diaries")),
    ("Self-Help & Productivity", ("self-help", "personal development", "productivity", "motivation", "success", "mindfulness", "habit", "psychology")),
    ("History", ("history", "historical", "civilization", "war", "world war", "india--history", "empire")),
    ("Philosophy & Spirituality", ("philosophy", "spirituality", "religion", "vedanta", "yoga", "buddhism", "hinduism", "ethics", "metaphysics")),
    ("Business & Economics", ("business", "economics", "finance", "investing", "entrepreneur", "management", "leadership")),
    ("Science & Technology", ("science", "physics", "biology", "astronomy", "computer", "mathematics", "technology", "nature")),
    ("Hindi Literature", ("hindi fiction", "hindi literature", "hindi poetry", "hindi drama", "hindi language", "hindi novels", "hindi stories")),
    ("Classics", ("classic", "nobel prize", "pulitzer", "award winner", "world literature")),
    ("Fiction", ("fiction", "novel", "short stories", "literature", "contemporary")),
]


def detect_script_language(text: str) -> Optional[str]:
    """Detect likely language code from Unicode script ranges in title/description."""
    if not text:
        return None
    if re.search(r"[\u0900-\u097F]", text):
        return "hin"  # Devanagari (Hindi / Marathi / Sanskrit / Nepali)
    if re.search(r"[\u0980-\u09FF]", text):
        return "ben"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "tam"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "tel"
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "guj"
    if re.search(r"[\u0D00-\u0D7F]", text):
        return "mal"
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kan"
    if re.search(r"[\u0A00-\u0A7F]", text):
        return "pan"
    if re.search(r"[\u3040-\u30FF]", text):
        return "jpn"
    if re.search(r"[\uAC00-\uD7AF]", text):
        return "kor"
    if re.search(r"[\u4E00-\u9FFF]", text):
        return "zho"
    if re.search(r"[\u0600-\u06FF]", text):
        return "urd"
    if re.search(r"[\u0400-\u04FF]", text):
        return "rus"
    return None


def normalize_language_code(code: str) -> str:
    c = (code or "").strip().lower()
    return ISO_LANG_MAP.get(c, c if len(c) == 3 else "und")


def infer_genre(subjects: Sequence[str], title: str = "", default_lang: str = "und") -> str:
    blob = " | ".join(subjects).lower() + " | " + title.lower()
    for genre, keywords in GENRE_RULES:
        if genre == "Hindi Literature" and default_lang != "hin":
            continue
        if any(kw in blob for kw in keywords):
            return genre
    if default_lang == "hin":
        return "Hindi Literature"
    return "Fiction"


def _pick_language(
    raw_langs: Sequence[str],
    title: str,
    subjects: Sequence[str],
    preferred_lang: Optional[str] = None,
) -> Tuple[str, List[str]]:
    normalized = [normalize_language_code(l) for l in (raw_langs or []) if l]
    normalized = [l for l in dict.fromkeys(normalized) if l and l != "und"]

    script_lang = detect_script_language(title)
    subj_blob = " ".join(subjects).lower()

    if script_lang == "hin":
        # Respect Marathi/Sanskrit/Nepali tags if present on Devanagari titles
        for candidate in ("mar", "san", "nep", "hin"):
            if candidate in normalized:
                return candidate, list(dict.fromkeys([candidate] + normalized))
        return "hin", list(dict.fromkeys(["hin"] + normalized))

    if script_lang and script_lang not in normalized:
        normalized.insert(0, script_lang)

    if preferred_lang:
        pref = normalize_language_code(preferred_lang)
        if pref in normalized:
            return pref, list(dict.fromkeys([pref] + normalized))

    # Hindi subject signals (transliterated titles like Godan, Raag Darbari, Gunahon Ka Devta)
    if any(tag in subj_blob for tag in ("hindi fiction", "hindi literature", "hindi poetry", "hindi drama", "hindi novels")):
        if "hin" not in normalized:
            normalized.insert(0, "hin")
        return "hin", normalized

    if script_lang:
        return script_lang, normalized

    if "eng" in normalized and len(normalized) > 1 and any(l in ("hin", "ben", "tam", "tel", "mar", "urd", "guj", "mal", "kan", "pan") for l in normalized):
        # Prefer the Indian original/edition language when Open Library mixes both
        for l in normalized:
            if l in ("hin", "ben", "tam", "tel", "mar", "urd", "guj", "mal", "kan", "pan"):
                return l, normalized

    if normalized:
        return normalized[0], normalized

    if preferred_lang:
        pref = normalize_language_code(preferred_lang)
        if pref != "und":
            return pref, [pref]

    return "eng", ["eng"]


def _clean_subjects(subjects: Sequence[str], max_items: int = 20) -> List[str]:
    cleaned: List[str] = []
    seen = set()
    noise_prefixes = ("accessible book", "protected daisy", "in library", "lending library", "nyt:", "open_syllabus")
    for raw in subjects or []:
        s = str(raw).strip()
        if not s or len(s) > 60:
            continue
        low = s.lower()
        if low.startswith(noise_prefixes):
            continue
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(s)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _parse_openlibrary_doc(doc: Dict[str, Any], preferred_lang: Optional[str] = None) -> Optional[Dict[str, Any]]:
    key = str(doc.get("key") or "").strip()
    title = str(doc.get("title") or "").strip()
    if not key or not title:
        return None

    work_id = key.split("/")[-1]
    authors = [str(a).strip() for a in (doc.get("author_name") or []) if str(a).strip()]
    author_display = ", ".join(authors[:3]) if authors else "Unknown Author"

    subjects = _clean_subjects(doc.get("subject") or [])
    lang_code, all_langs = _pick_language(doc.get("language") or [], title, subjects, preferred_lang=preferred_lang)
    lang_name = LANGUAGE_LABELS.get(lang_code, lang_code.upper())
    genre = infer_genre(subjects, title=title, default_lang=lang_code)

    cover_id = doc.get("cover_i")
    cover_url = f"https://covers.openlibrary.org/b/id/{cover_id}-M.jpg" if cover_id else ""

    isbn_list = doc.get("isbn") or []
    isbn = str(isbn_list[0]) if isbn_list else ""
    # Prefer ISBN-13 if available
    for item in isbn_list[:15]:
        s = str(item)
        if len(s) == 13 and s.isdigit():
            isbn = s
            break

    avg_rating = doc.get("ratings_average")
    if avg_rating is not None:
        try:
            avg_rating = round(float(avg_rating), 2)
        except (TypeError, ValueError):
            avg_rating = None

    year = doc.get("first_publish_year")
    try:
        year = int(year) if year is not None else None
    except (TypeError, ValueError):
        year = None

    pages = doc.get("number_of_pages_median")
    try:
        pages = int(pages) if pages is not None else None
    except (TypeError, ValueError):
        pages = None

    return {
        "book_id": f"ol:{work_id}",
        "source": "openlibrary",
        "title": title,
        "author": author_display,
        "authors": authors,
        "language_code": lang_code,
        "languages": all_langs,
        "language_name": lang_name,
        "genre": genre,
        "subjects": subjects,
        "description": "",
        "isbn": isbn,
        "pages": pages,
        "publication_year": year,
        "cover_url": cover_url,
        "avg_rating": avg_rating,
        "ratings_count": int(doc.get("ratings_count") or 0),
        "edition_count": max(1, int(doc.get("edition_count") or 1)),
        "openlibrary_url": f"{OPEN_LIBRARY_BASE_URL}{key}",
        "amazon_link": make_amazon_search_link(title, author_display),
    }


class LiveBookAPI:
    """Client for real-time published book discovery across all languages."""

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.google_api_key = os.environ.get("GOOGLE_BOOKS_API_KEY", "").strip()

    def search_books(
        self,
        query: str,
        language_code: Optional[str] = None,
        sort: Optional[str] = None,
        limit: int = 20,
        page: int = 1,
        prefer_lang_filter: bool = True,
    ) -> List[Dict[str, Any]]:
        """Search Open Library (plus optional Google Books if key present) for real published books."""
        q = (query or "").strip()
        lang_norm = normalize_language_code(language_code) if language_code and language_code != "all" else None

        if not q and not lang_norm:
            q = "bestseller"

        # Open Library Solr uses ISO 639-2/B codes for some languages (fre, ger, chi, dut)
        ol_query_lang_map = {"fra": "fre", "deu": "ger", "zho": "chi", "nld": "dut", "fas": "per"}
        query_lang = ol_query_lang_map.get(lang_norm, lang_norm) if lang_norm else None

        # If query has Devanagari or non-ASCII, search directly; otherwise optionally scope language
        parts = []
        if q:
            parts.append(q)
        if query_lang and prefer_lang_filter and f"language:{query_lang}" not in q.lower():
            parts.append(f"language:{query_lang}")

        final_query = " ".join(parts).strip()
        params: Dict[str, Any] = {
            "q": final_query,
            "limit": min(max(1, int(limit)), 50),
            "page": max(1, int(page)),
            "fields": SEARCH_FIELDS,
        }
        if sort in ("rating", "new", "old", "editions"):
            params["sort"] = sort

        results: List[Dict[str, Any]] = []
        try:
            resp = self.session.get(OPEN_LIBRARY_SEARCH_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            docs = payload.get("docs") or []
            if not docs and query_lang and q and f"language:{query_lang}" in final_query and prefer_lang_filter:
                fallback_params = dict(params, q=q)
                resp2 = self.session.get(OPEN_LIBRARY_SEARCH_URL, params=fallback_params, timeout=self.timeout)
                resp2.raise_for_status()
                docs = (resp2.json().get("docs")) or []
            for doc in docs:
                parsed = _parse_openlibrary_doc(doc, preferred_lang=lang_norm)
                if parsed:
                    results.append(parsed)
        except requests.RequestException as exc:
            logger.warning("Open Library search failed for %r: %s", final_query, exc)
        except ValueError as exc:
            logger.warning("Invalid JSON from Open Library for %r: %s", final_query, exc)

        # Optional Google Books enrichment when user provides an API key
        if self.google_api_key and len(results) < limit:
            gb_results = self._search_google_books(q, lang_norm, limit=min(10, limit))
            existing_titles = {(b["title"].lower(), b["author"].lower()) for b in results}
            for b in gb_results:
                sig = (b["title"].lower(), b["author"].lower())
                if sig not in existing_titles:
                    results.append(b)
                    existing_titles.add(sig)

        return results

    def _search_google_books(
        self, query: str, lang_norm: Optional[str] = None, limit: int = 10
    ) -> List[Dict[str, Any]]:
        if not self.google_api_key or not query:
            return []
        params: Dict[str, Any] = {
            "q": query,
            "maxResults": min(max(1, limit), 20),
            "key": self.google_api_key,
        }
        # Google Books expects ISO 639-1 2-letter code
        lang_2 = {v: k for k, v in ISO_LANG_MAP.items() if len(k) == 2}
        if lang_norm and lang_norm in lang_2:
            params["langRestrict"] = lang_2[lang_norm]

        try:
            resp = self.session.get(GOOGLE_BOOKS_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Google Books search failed: %s", exc)
            return []

        parsed: List[Dict[str, Any]] = []
        for item in data.get("items") or []:
            info = item.get("volumeInfo") or {}
            title = str(info.get("title") or "").strip()
            vid = str(item.get("id") or "").strip()
            if not title or not vid:
                continue
            authors = [str(a).strip() for a in (info.get("authors") or []) if str(a).strip()]
            author_display = ", ".join(authors[:3]) if authors else "Unknown Author"
            subjects = _clean_subjects(info.get("categories") or [])
            raw_lang = info.get("language") or lang_norm or "eng"
            lang_code = normalize_language_code(raw_lang)
            year = None
            pub_date = str(info.get("publishedDate") or "")
            m = re.match(r"(\d{4})", pub_date)
            if m:
                year = int(m.group(1))
            isbn = ""
            for ident in info.get("industryIdentifiers") or []:
                if ident.get("type") == "ISBN_13":
                    isbn = str(ident.get("identifier") or "")
                    break
                if not isbn and ident.get("identifier"):
                    isbn = str(ident.get("identifier"))
            img_links = info.get("imageLinks") or {}
            cover_url = str(img_links.get("thumbnail") or img_links.get("smallThumbnail") or "").replace("http://", "https://")
            parsed.append(
                {
                    "book_id": f"gb:{vid}",
                    "source": "google_books",
                    "title": title,
                    "author": author_display,
                    "authors": authors,
                    "language_code": lang_code,
                    "languages": [lang_code],
                    "language_name": LANGUAGE_LABELS.get(lang_code, lang_code.upper()),
                    "genre": infer_genre(subjects, title=title, default_lang=lang_code),
                    "subjects": subjects,
                    "description": str(info.get("description") or "").strip(),
                    "isbn": isbn,
                    "pages": info.get("pageCount"),
                    "publication_year": year,
                    "cover_url": cover_url,
                    "avg_rating": info.get("averageRating"),
                    "ratings_count": int(info.get("ratingsCount") or 0),
                    "edition_count": 1,
                    "openlibrary_url": str(info.get("infoLink") or ""),
                    "amazon_link": make_amazon_search_link(title, author_display),
                }
            )
        return parsed

    def fetch_work_description(self, book_id: str) -> str:
        """Fetch full synopsis/description for an Open Library work."""
        if not book_id.startswith("ol:"):
            return ""
        work_id = book_id.split(":", 1)[1]
        url = f"{OPEN_LIBRARY_BASE_URL}/works/{work_id}.json"
        try:
            resp = self.session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            desc = data.get("description")
            if isinstance(desc, dict):
                return str(desc.get("value") or "").strip()
            if isinstance(desc, str):
                return desc.strip()
        except (requests.RequestException, ValueError):
            return ""
        return ""

    def search_and_store(
        self,
        db: BookDatabase,
        query: str,
        language_code: Optional[str] = None,
        sort: Optional[str] = None,
        limit: int = 20,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Search live API, persist every discovered book to SQLite, and return (books, newly_added)."""
        books = self.search_books(
            query=query,
            language_code=language_code,
            sort=sort,
            limit=limit,
        )
        added = 0
        if books:
            added = db.upsert_books(books)
            db.log_sync(query=query or "browse", language_code=language_code or "all", books_added=added)
        return books, added

    def discover_for_context(
        self,
        db: BookDatabase,
        user_query: str = "",
        recent_reads: Optional[Sequence[Dict[str, Any]]] = None,
        preferred_languages: Optional[Sequence[str]] = None,
        max_queries: int = 4,
        per_query_limit: int = 12,
    ) -> int:
        """Expand the local DB in real time using the user's input and recent reads."""
        queries: List[Tuple[str, Optional[str]]] = []
        langs = [normalize_language_code(l) for l in (preferred_languages or []) if l and l != "all"]

        q_clean = (user_query or "").strip()
        if q_clean:
            if langs:
                for lc in langs[:2]:
                    queries.append((q_clean, lc))
            else:
                # Auto-detect script (e.g. Hindi Devanagari query)
                script_lang = detect_script_language(q_clean)
                queries.append((q_clean, script_lang))

        if recent_reads:
            # Sort liked recent reads first
            liked = sorted(
                recent_reads,
                key=lambda r: (float(r.get("user_rating") or 4.0), str(r.get("read_at") or "")),
                reverse=True,
            )
            seen_authors = set()
            seen_subjects = set()
            for r in liked[:5]:
                if float(r.get("user_rating") or 4.0) < 3.0:
                    continue
                author = str(r.get("author") or "").split(",")[0].strip()
                read_lang = r.get("language_code")
                target_lang = langs[0] if langs else (read_lang if read_lang and read_lang != "und" else None)

                if author and author.lower() not in ("unknown author", "various") and author.lower() not in seen_authors:
                    seen_authors.add(author.lower())
                    queries.append((f"author:\"{author}\"", target_lang))

                for subj in (r.get("subjects") or [])[:2]:
                    s_clean = str(subj).strip()
                    if len(s_clean) >= 4 and s_clean.lower() not in seen_subjects and s_clean.lower() not in ("fiction", "general", "literature"):
                        seen_subjects.add(s_clean.lower())
                        queries.append((f"subject:\"{s_clean}\"", target_lang))

        # Deduplicate while preserving order
        unique_queries: List[Tuple[str, Optional[str]]] = []
        seen_q = set()
        for q, l in queries:
            sig = (q.lower(), l or "all")
            if sig not in seen_q:
                seen_q.add(sig)
                unique_queries.append((q, l))

        total_added = 0
        for q, l in unique_queries[:max_queries]:
            _, added = self.search_and_store(db, query=q, language_code=l, limit=per_query_limit)
            total_added += added
        return total_added


# Curated queries to seed a rich, REAL published catalog spanning Hindi, English, and global languages
DEFAULT_SEED_QUERIES: List[Tuple[str, Optional[str], int]] = [
    # --- Hindi classics, novels, poetry & modern bestsellers ---
    ("subject:\"Hindi fiction\"", "hin", 25),
    ("subject:\"Hindi literature\"", "hin", 20),
    ("subject:\"Hindi poetry\"", "hin", 15),
    ("Premchand", "hin", 18),
    ("Godan", "hin", 6),
    ("गुनाहों का देवता", "hin", 5),
    ("तमस", "hin", 5),
    ("Raag Darbari", "hin", 5),
    ("Madhushala", "hin", 5),
    ("Kamayani", "hin", 5),
    ("Dharmavir Bharati", "hin", 8),
    ("Mahadevi Verma", "hin", 8),
    ("Phanishwar Nath Renu", "hin", 8),
    ("Divya Prakash Dubey", "hin", 8),
    ("Manav Kaul", "hin", 8),
    ("Vinod Kumar Shukla", "hin", 8),
    # --- English fiction & genres ---
    ("subject:\"science fiction\"", "eng", 20),
    ("subject:\"dark fantasy\"", "eng", 18),
    ("subject:\"fantasy\"", "eng", 20),
    ("subject:\"mystery\" bestseller", "eng", 20),
    ("subject:\"romance\"", "eng", 18),
    ("subject:\"fairy tales\"", "eng", 18),
    ("subject:\"young adult\"", "eng", 16),
    ("subject:\"self-help\"", "eng", 18),
    ("subject:\"biography\"", "eng", 16),
    ("subject:\"history\" India world", "eng", 16),
    ("subject:\"philosophy\"", "eng", 15),
    ("subject:\"business\" psychology", "eng", 15),
    # --- Indian English authors ---
    ("R.K. Narayan", "eng", 10),
    ("Ruskin Bond", "eng", 10),
    ("Arundhati Roy", "eng", 6),
    ("Jhumpa Lahiri", "eng", 8),
    ("Vikram Seth", "eng", 6),
    ("Amish Tripathi", "eng", 8),
    ("Salman Rushdie", "eng", 8),
    ("Chetan Bhagat", "eng", 6),
    # --- Other Indian & world languages ---
    ("Tagore", "ben", 12),
    ("subject:\"Tamil fiction\"", "tam", 10),
    ("subject:\"Marathi literature\"", "mar", 10),
    ("subject:\"Urdu poetry\"", "urd", 10),
    ("subject:\"Telugu fiction\"", "tel", 8),
    ("subject:\"Malayalam fiction\"", "mal", 8),
    ("subject:\"Gujarati literature\"", "guj", 8),
    ("Haruki Murakami", "jpn", 10),
    ("Albert Camus", "fra", 8),
    ("Gabriel Garcia Marquez", "spa", 10),
]


def seed_real_books(
    db: BookDatabase,
    api: Optional[LiveBookAPI] = None,
    queries: Optional[Sequence[Tuple[str, Optional[str], int]]] = None,
    progress_callback=None,
) -> Dict[str, Any]:
    """Fetch and persist real published books from Open Library across Hindi, English, and more."""
    client = api or LiveBookAPI(timeout=12.0)
    seed_plan = list(queries or DEFAULT_SEED_QUERIES)
    total_added = 0
    total_fetched = 0

    for idx, (query, lang, limit) in enumerate(seed_plan, start=1):
        books, added = client.search_and_store(db, query=query, language_code=lang, limit=limit)
        total_fetched += len(books)
        total_added += added
        if progress_callback:
            progress_callback(idx, len(seed_plan), query, lang or "all", added)

    return {
        "queries_run": len(seed_plan),
        "total_fetched": total_fetched,
        "total_added": total_added,
        "catalog_size": db.book_count(),
    }
