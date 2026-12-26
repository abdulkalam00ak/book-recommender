"""CLI script to seed the real-time SQLite catalog with published Hindi, English, and global books."""

from __future__ import annotations

from book_database import BookDatabase
from live_book_api import seed_real_books


def main() -> None:
    db = BookDatabase()
    print(f"Starting catalog size: {db.book_count()} books")

    def on_progress(idx: int, total: int, query: str, lang: str, added: int) -> None:
        print(f"[{idx:02d}/{total:02d}] ({lang}) {query[:48]:<48} -> +{added} new")

    summary = seed_real_books(db, progress_callback=on_progress)
    print("\nSeed complete!")
    print(f"  Queries run   : {summary['queries_run']}")
    print(f"  Total fetched : {summary['total_fetched']}")
    print(f"  Newly added   : {summary['total_added']}")
    print(f"  Catalog total : {summary['catalog_size']}")

    stats = db.get_catalog_stats()
    print("\nLanguages in DB:")
    for lang in stats["languages"][:12]:
        print(f"  - {lang['language_name']}: {lang['count']}")


if __name__ == "__main__":
    main()
