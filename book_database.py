"""Persistent SQLite database for real published books, user profiles, and recent reads."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.parse import quote_plus

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "books_catalog.db"

LANGUAGE_LABELS: Dict[str, str] = {
    "eng": "English",
    "hin": "Hindi (हिन्दी)",
    "ben": "Bengali (বাংলা)",
    "tam": "Tamil (தமிழ்)",
    "tel": "Telugu (తెలుగు)",
    "mar": "Marathi (मराठी)",
    "urd": "Urdu (اردو)",
    "guj": "Gujarati (ગુજરાતી)",
    "mal": "Malayalam (മലയാളം)",
    "kan": "Kannada (ಕನ್ನಡ)",
    "pan": "Punjabi (ਪੰਜਾਬੀ)",
    "san": "Sanskrit (संस्कृत)",
    "ori": "Odia (ଓଡ଼ିଆ)",
    "asm": "Assamese (অসমীয়া)",
    "nep": "Nepali (नेपाली)",
    "fra": "French (Français)",
    "spa": "Spanish (Español)",
    "deu": "German (Deutsch)",
    "jpn": "Japanese (日本語)",
    "kor": "Korean (한국어)",
    "zho": "Chinese (中文)",
    "ara": "Arabic (العربية)",
    "rus": "Russian (Русский)",
    "por": "Portuguese (Português)",
    "ita": "Italian (Italiano)",
    "nld": "Dutch (Nederlands)",
    "tur": "Turkish (Türkçe)",
    "per": "Persian (فارسی)",
    "und": "Other / Unknown",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def make_amazon_search_link(title: str, author: str = "") -> str:
    query = f"{title} {author}".strip()
    return f"https://www.amazon.in/s?k={quote_plus(query)}"


def _safe_json_loads(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return fallback


def _row_to_book(row: sqlite3.Row) -> Dict[str, Any]:
    data = dict(row)
    data["authors"] = _safe_json_loads(data.pop("authors_json", None), [])
    data["languages"] = _safe_json_loads(data.pop("languages_json", None), [])
    data["subjects"] = _safe_json_loads(data.pop("subjects_json", None), [])
    if not data["authors"] and data.get("author"):
        data["authors"] = [a.strip() for a in str(data["author"]).split(",") if a.strip()]
    if not data["languages"] and data.get("language_code"):
        data["languages"] = [data["language_code"]]
    return data


class BookDatabase:
    """Thread-friendly SQLite wrapper for the real-time book catalog and reading history."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (
                    book_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL DEFAULT 'openlibrary',
                    title TEXT NOT NULL,
                    author TEXT NOT NULL DEFAULT 'Unknown Author',
                    authors_json TEXT NOT NULL DEFAULT '[]',
                    language_code TEXT NOT NULL DEFAULT 'und',
                    languages_json TEXT NOT NULL DEFAULT '[]',
                    language_name TEXT NOT NULL DEFAULT 'Other / Unknown',
                    genre TEXT NOT NULL DEFAULT 'Fiction',
                    subjects_json TEXT NOT NULL DEFAULT '[]',
                    description TEXT NOT NULL DEFAULT '',
                    isbn TEXT NOT NULL DEFAULT '',
                    pages INTEGER,
                    publication_year INTEGER,
                    cover_url TEXT NOT NULL DEFAULT '',
                    avg_rating REAL,
                    ratings_count INTEGER NOT NULL DEFAULT 0,
                    edition_count INTEGER NOT NULL DEFAULT 1,
                    openlibrary_url TEXT NOT NULL DEFAULT '',
                    amazon_link TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_books_language ON books(language_code);
                CREATE INDEX IF NOT EXISTS idx_books_genre ON books(genre);
                CREATE INDEX IF NOT EXISTS idx_books_year ON books(publication_year);
                CREATE INDEX IF NOT EXISTS idx_books_popularity ON books(ratings_count DESC, edition_count DESC);

                CREATE TABLE IF NOT EXISTS recent_reads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    book_id TEXT NOT NULL,
                    user_rating REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    read_at TEXT NOT NULL,
                    UNIQUE(user_id, book_id),
                    FOREIGN KEY(book_id) REFERENCES books(book_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_recent_reads_user ON recent_reads(user_id, read_at DESC);

                CREATE TABLE IF NOT EXISTS sync_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    language_code TEXT NOT NULL DEFAULT 'all',
                    source TEXT NOT NULL DEFAULT 'openlibrary',
                    books_added INTEGER NOT NULL DEFAULT 0,
                    synced_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pdf_library (
                    pdf_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    author TEXT NOT NULL DEFAULT 'Unknown Author',
                    language_code TEXT NOT NULL DEFAULT 'und',
                    file_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    total_pages INTEGER NOT NULL DEFAULT 1,
                    current_page INTEGER NOT NULL DEFAULT 1,
                    bookmarks_json TEXT NOT NULL DEFAULT '[]',
                    notes_json TEXT NOT NULL DEFAULT '[]',
                    added_at TEXT NOT NULL,
                    last_read_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_pdf_library_user ON pdf_library(user_id, last_read_at DESC);
                """
            )

    def upsert_book(self, book: Dict[str, Any]) -> bool:
        """Insert or update a single book. Returns True if newly inserted."""
        return self.upsert_books([book]) > 0

    def upsert_books(self, books: Iterable[Dict[str, Any]]) -> int:
        """Insert or update a batch of books. Returns count of newly inserted records."""
        now = utc_now_iso()
        inserted = 0
        with self._connect() as conn:
            for raw in books:
                book_id = str(raw.get("book_id") or "").strip()
                title = str(raw.get("title") or "").strip()
                if not book_id or not title:
                    continue

                authors = raw.get("authors") or []
                if isinstance(authors, str):
                    authors = [a.strip() for a in authors.split(",") if a.strip()]
                author_display = str(raw.get("author") or (", ".join(authors[:3]) if authors else "Unknown Author")).strip()
                if not authors and author_display and author_display != "Unknown Author":
                    authors = [a.strip() for a in author_display.split(",") if a.strip()]

                language_code = str(raw.get("language_code") or "und").strip().lower()
                languages = raw.get("languages") or [language_code]
                if isinstance(languages, str):
                    languages = [languages]
                languages = list(dict.fromkeys(str(l).strip().lower() for l in languages if l))
                if language_code not in languages:
                    languages.insert(0, language_code)

                language_name = str(
                    raw.get("language_name") or LANGUAGE_LABELS.get(language_code, language_code.upper())
                )
                genre = str(raw.get("genre") or "General").strip()
                subjects = raw.get("subjects") or []
                if isinstance(subjects, str):
                    subjects = [s.strip() for s in subjects.split(",") if s.strip()]
                subjects = [str(s).strip() for s in subjects if str(s).strip()][:25]

                amazon_link = str(raw.get("amazon_link") or make_amazon_search_link(title, author_display))

                existing = conn.execute(
                    "SELECT book_id, description, cover_url, isbn, pages, publication_year, avg_rating, ratings_count, edition_count, subjects_json, language_code, languages_json FROM books WHERE book_id = ?",
                    (book_id,),
                ).fetchone()

                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO books (
                            book_id, source, title, author, authors_json,
                            language_code, languages_json, language_name,
                            genre, subjects_json, description, isbn,
                            pages, publication_year, cover_url,
                            avg_rating, ratings_count, edition_count,
                            openlibrary_url, amazon_link, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            book_id,
                            str(raw.get("source") or "openlibrary"),
                            title,
                            author_display,
                            json.dumps(authors, ensure_ascii=False),
                            language_code,
                            json.dumps(languages, ensure_ascii=False),
                            language_name,
                            genre,
                            json.dumps(subjects, ensure_ascii=False),
                            str(raw.get("description") or ""),
                            str(raw.get("isbn") or ""),
                            raw.get("pages"),
                            raw.get("publication_year"),
                            str(raw.get("cover_url") or ""),
                            raw.get("avg_rating"),
                            int(raw.get("ratings_count") or 0),
                            max(1, int(raw.get("edition_count") or 1)),
                            str(raw.get("openlibrary_url") or ""),
                            amazon_link,
                            now,
                            now,
                        ),
                    )
                    inserted += 1
                else:
                    # Merge richer metadata without wiping existing non-empty fields
                    existing_subjects = _safe_json_loads(existing["subjects_json"], [])
                    merged_subjects = list(dict.fromkeys(existing_subjects + subjects))[:25]
                    existing_langs = _safe_json_loads(existing["languages_json"], [])
                    merged_langs = list(dict.fromkeys(existing_langs + languages))

                    # Keep a concrete language_code over 'und'
                    final_lang = existing["language_code"]
                    if final_lang == "und" and language_code != "und":
                        final_lang = language_code
                    final_lang_name = LANGUAGE_LABELS.get(final_lang, language_name)

                    new_desc = str(raw.get("description") or "").strip()
                    final_desc = new_desc if len(new_desc) > len(existing["description"] or "") else (existing["description"] or "")
                    final_cover = existing["cover_url"] or str(raw.get("cover_url") or "")
                    final_isbn = existing["isbn"] or str(raw.get("isbn") or "")
                    final_pages = existing["pages"] or raw.get("pages")
                    final_year = existing["publication_year"] or raw.get("publication_year")

                    new_count = int(raw.get("ratings_count") or 0)
                    old_count = int(existing["ratings_count"] or 0)
                    if new_count >= old_count and raw.get("avg_rating") is not None:
                        final_rating = raw.get("avg_rating")
                        final_rcount = new_count
                    else:
                        final_rating = existing["avg_rating"]
                        final_rcount = old_count

                    final_editions = max(int(existing["edition_count"] or 1), int(raw.get("edition_count") or 1))

                    conn.execute(
                        """
                        UPDATE books SET
                            language_code = ?,
                            languages_json = ?,
                            language_name = ?,
                            subjects_json = ?,
                            description = ?,
                            isbn = ?,
                            pages = ?,
                            publication_year = ?,
                            cover_url = ?,
                            avg_rating = ?,
                            ratings_count = ?,
                            edition_count = ?,
                            updated_at = ?
                        WHERE book_id = ?
                        """,
                        (
                            final_lang,
                            json.dumps(merged_langs, ensure_ascii=False),
                            final_lang_name,
                            json.dumps(merged_subjects, ensure_ascii=False),
                            final_desc,
                            final_isbn,
                            final_pages,
                            final_year,
                            final_cover,
                            final_rating,
                            final_rcount,
                            final_editions,
                            now,
                            book_id,
                        ),
                    )
        return inserted

    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
            return _row_to_book(row) if row else None

    def get_all_books(
        self,
        languages: Optional[Sequence[str]] = None,
        genres: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        primary_language_only: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []

        if languages:
            lang_checks = []
            for code in languages:
                c = code.strip().lower()
                if primary_language_only:
                    lang_checks.append("language_code = ?")
                    params.append(c)
                else:
                    lang_checks.append("(language_code = ? OR languages_json LIKE ?)")
                    params.extend([c, f'%"{c}"%'])
            clauses.append("(" + " OR ".join(lang_checks) + ")")

        if genres:
            placeholders = ",".join("?" for _ in genres)
            clauses.append(f"genre IN ({placeholders})")
            params.extend(genres)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM books {where} ORDER BY ratings_count DESC, edition_count DESC, updated_at DESC"
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_book(r) for r in rows]

    def search_local_books(
        self,
        query: str = "",
        languages: Optional[Sequence[str]] = None,
        genres: Optional[Sequence[str]] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []

        if query and query.strip():
            terms = [t.strip() for t in query.strip().split() if t.strip()]
            for term in terms[:6]:
                like = f"%{term}%"
                clauses.append(
                    "(title LIKE ? OR author LIKE ? OR genre LIKE ? OR subjects_json LIKE ? OR description LIKE ?)"
                )
                params.extend([like, like, like, like, like])

        if languages:
            lang_checks = []
            for code in languages:
                c = code.strip().lower()
                lang_checks.append("(language_code = ? OR languages_json LIKE ?)")
                params.extend([c, f'%"{c}"%'])
            clauses.append("(" + " OR ".join(lang_checks) + ")")

        if genres:
            placeholders = ",".join("?" for _ in genres)
            clauses.append(f"genre IN ({placeholders})")
            params.extend(genres)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM books {where} "
            "ORDER BY ratings_count DESC, edition_count DESC, avg_rating DESC LIMIT ?"
        )
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_book(r) for r in rows]

    # ---------- Recent Reads ----------

    def add_recent_read(
        self,
        book_id: str,
        user_id: str = "default",
        user_rating: Optional[float] = None,
        notes: str = "",
        read_at: Optional[str] = None,
    ) -> None:
        timestamp = read_at or utc_now_iso()
        rating_val = float(user_rating) if user_rating is not None else None
        if rating_val is not None:
            rating_val = max(1.0, min(5.0, rating_val))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO recent_reads (user_id, book_id, user_rating, notes, read_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, book_id) DO UPDATE SET
                    user_rating = COALESCE(excluded.user_rating, recent_reads.user_rating),
                    notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE recent_reads.notes END,
                    read_at = excluded.read_at
                """,
                (user_id, book_id, rating_val, notes.strip(), timestamp),
            )

    def update_recent_read(
        self,
        book_id: str,
        user_id: str = "default",
        user_rating: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> None:
        updates: List[str] = []
        params: List[Any] = []
        if user_rating is not None:
            updates.append("user_rating = ?")
            params.append(max(1.0, min(5.0, float(user_rating))))
        if notes is not None:
            updates.append("notes = ?")
            params.append(notes.strip())
        if not updates:
            return
        params.extend([user_id, book_id])
        with self._connect() as conn:
            conn.execute(
                f"UPDATE recent_reads SET {', '.join(updates)} WHERE user_id = ? AND book_id = ?",
                params,
            )

    def remove_recent_read(self, book_id: str, user_id: str = "default") -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM recent_reads WHERE user_id = ? AND book_id = ?",
                (user_id, book_id),
            )

    def get_recent_reads(self, user_id: str = "default", limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT b.*, rr.user_rating, rr.notes, rr.read_at, rr.user_id
                FROM recent_reads rr
                JOIN books b ON b.book_id = rr.book_id
                WHERE rr.user_id = ?
                ORDER BY rr.read_at DESC
                LIMIT ?
                """,
                (user_id, int(limit)),
            ).fetchall()
            result = []
            for r in rows:
                book = _row_to_book(r)
                result.append(book)
            return result

    def get_user_profiles(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT user_id FROM recent_reads ORDER BY user_id ASC"
            ).fetchall()
            profiles = [r["user_id"] for r in rows if r["user_id"]]
        if "default" not in profiles:
            profiles.insert(0, "default")
        return profiles

    # ---------- Sync logs & Analytics ----------

    def log_sync(
        self,
        query: str,
        language_code: str = "all",
        books_added: int = 0,
        source: str = "openlibrary",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sync_log (query, language_code, source, books_added, synced_at) VALUES (?, ?, ?, ?, ?)",
                (query, language_code or "all", source, int(books_added), utc_now_iso()),
            )

    def get_recent_syncs(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sync_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_catalog_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
            total_authors = conn.execute("SELECT COUNT(DISTINCT author) FROM books").fetchone()[0]
            total_reads = conn.execute("SELECT COUNT(*) FROM recent_reads").fetchone()[0]
            rated_row = conn.execute(
                "SELECT AVG(avg_rating), COUNT(*) FROM books WHERE avg_rating IS NOT NULL AND avg_rating > 0"
            ).fetchone()
            lang_rows = conn.execute(
                "SELECT language_code, language_name, COUNT(*) as count FROM books GROUP BY language_code, language_name ORDER BY count DESC"
            ).fetchall()
            genre_rows = conn.execute(
                "SELECT genre, COUNT(*) as count FROM books GROUP BY genre ORDER BY count DESC"
            ).fetchall()
            decade_rows = conn.execute(
                """
                SELECT (publication_year / 10) * 10 AS decade, COUNT(*) AS count
                FROM books
                WHERE publication_year IS NOT NULL AND publication_year >= 1800 AND publication_year <= 2030
                GROUP BY decade
                ORDER BY decade ASC
                """
            ).fetchall()
            last_sync = conn.execute(
                "SELECT synced_at FROM sync_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return {
                "total_books": total_books,
                "total_authors": total_authors,
                "total_recent_reads": total_reads,
                "avg_rating": round(float(rated_row[0]), 2) if rated_row[0] is not None else 0.0,
                "rated_books_count": int(rated_row[1]),
                "languages": [dict(r) for r in lang_rows],
                "genres": [dict(r) for r in genre_rows],
                "decades": [dict(r) for r in decade_rows],
                "last_sync": last_sync["synced_at"] if last_sync else None,
            }

    def get_available_languages(self) -> List[tuple[str, str, int]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT language_code, language_name, COUNT(*) as cnt FROM books GROUP BY language_code, language_name ORDER BY cnt DESC"
            ).fetchall()
            return [(r["language_code"], r["language_name"], r["cnt"]) for r in rows]

    def get_available_genres(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT genre, COUNT(*) as cnt FROM books GROUP BY genre ORDER BY cnt DESC"
            ).fetchall()
            return [r["genre"] for r in rows]

    def book_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM books").fetchone()[0])

    # ---------- Personal PDF Book Library ----------

    def _row_to_pdf(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["bookmarks"] = _safe_json_loads(d.pop("bookmarks_json", None), [])
        d["notes"] = _safe_json_loads(d.pop("notes_json", None), [])
        return d

    def add_pdf_book(
        self,
        pdf_id: str,
        title: str,
        file_path: str,
        total_pages: int,
        author: str = "Unknown Author",
        language_code: str = "eng",
        file_size: int = 0,
        user_id: str = "default",
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pdf_library (
                    pdf_id, user_id, title, author, language_code,
                    file_path, file_size, total_pages, current_page,
                    bookmarks_json, notes_json, added_at, last_read_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, '[]', '[]', ?, ?)
                ON CONFLICT(pdf_id) DO UPDATE SET
                    title = excluded.title,
                    author = excluded.author,
                    file_path = excluded.file_path,
                    file_size = excluded.file_size,
                    total_pages = excluded.total_pages,
                    last_read_at = excluded.last_read_at
                """,
                (
                    pdf_id,
                    user_id,
                    title.strip() or "Untitled Book",
                    author.strip() or "Unknown Author",
                    language_code or "und",
                    str(file_path),
                    int(file_size),
                    max(1, int(total_pages)),
                    now,
                    now,
                ),
            )

    def get_pdf_books(self, user_id: str = "default") -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pdf_library WHERE user_id = ? ORDER BY last_read_at DESC",
                (user_id,),
            ).fetchall()
            return [self._row_to_pdf(r) for r in rows]

    def get_pdf_book(self, pdf_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pdf_library WHERE pdf_id = ?", (pdf_id,)).fetchone()
            return self._row_to_pdf(row) if row else None

    def update_pdf_progress(self, pdf_id: str, current_page: int) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT total_pages FROM pdf_library WHERE pdf_id = ?", (pdf_id,)).fetchone()
            if not row:
                return
            clamped = max(1, min(int(row["total_pages"]), int(current_page)))
            conn.execute(
                "UPDATE pdf_library SET current_page = ?, last_read_at = ? WHERE pdf_id = ?",
                (clamped, utc_now_iso(), pdf_id),
            )

    def toggle_pdf_bookmark(self, pdf_id: str, page_num: int) -> bool:
        """Toggle bookmark on page_num. Returns True if bookmarked, False if removed."""
        book = self.get_pdf_book(pdf_id)
        if not book:
            return False
        bookmarks = sorted({int(p) for p in book.get("bookmarks", [])})
        page_int = int(page_num)
        if page_int in bookmarks:
            bookmarks.remove(page_int)
            added = False
        else:
            bookmarks.append(page_int)
            bookmarks.sort()
            added = True
        with self._connect() as conn:
            conn.execute(
                "UPDATE pdf_library SET bookmarks_json = ? WHERE pdf_id = ?",
                (json.dumps(bookmarks), pdf_id),
            )
        return added

    def add_pdf_note(self, pdf_id: str, page_num: int, text: str) -> None:
        book = self.get_pdf_book(pdf_id)
        if not book or not text.strip():
            return
        notes = list(book.get("notes", []))
        notes.insert(
            0,
            {
                "id": f"n_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
                "page": int(page_num),
                "text": text.strip(),
                "created_at": utc_now_iso(),
            },
        )
        with self._connect() as conn:
            conn.execute(
                "UPDATE pdf_library SET notes_json = ? WHERE pdf_id = ?",
                (json.dumps(notes, ensure_ascii=False), pdf_id),
            )

    def delete_pdf_note(self, pdf_id: str, note_id: str) -> None:
        book = self.get_pdf_book(pdf_id)
        if not book:
            return
        notes = [n for n in book.get("notes", []) if str(n.get("id")) != str(note_id)]
        with self._connect() as conn:
            conn.execute(
                "UPDATE pdf_library SET notes_json = ? WHERE pdf_id = ?",
                (json.dumps(notes, ensure_ascii=False), pdf_id),
            )

    def delete_pdf_book(self, pdf_id: str) -> Optional[str]:
        """Remove PDF record from SQLite and return its file_path for cleanup."""
        with self._connect() as conn:
            row = conn.execute("SELECT file_path FROM pdf_library WHERE pdf_id = ?", (pdf_id,)).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM pdf_library WHERE pdf_id = ?", (pdf_id,))
            return str(row["file_path"])

