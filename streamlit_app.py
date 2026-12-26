"""Multilingual Real-Time Book Recommender powered by Open Library, SQLite, and hybrid ML ranking."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from book_database import BookDatabase, LANGUAGE_LABELS
from discover_categories import (
    CATEGORY_PROFILES,
    EMOTION_PROFILES,
    LEARN_LANGUAGE_OPTIONS,
    find_by_category_or_emotion,
)
from live_book_api import LiveBookAPI, seed_real_books
from pdf_reader import (
    PAPER_STYLES,
    build_literary_text_html,
    build_open_spread_html,
    build_printed_scroll_html,
    ensure_sample_book_pdf,
    format_file_size,
    get_pdf_toc,
    import_pdf_bytes,
    search_pdf_text,
)
from recommender import HybridBookRecommender

st.set_page_config(
    page_title="BookWise • Real-Time Multilingual Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Curated Language Filter Choices ----------
MAJOR_LANGUAGES: List[tuple[str, str]] = [
    ("hin", "Hindi (हिन्दी)"),
    ("eng", "English"),
    ("ben", "Bengali (বাংলা)"),
    ("tam", "Tamil (தமிழ்)"),
    ("tel", "Telugu (తెలుగు)"),
    ("mar", "Marathi (मराठी)"),
    ("urd", "Urdu (اردو)"),
    ("guj", "Gujarati (ગુજરાતી)"),
    ("mal", "Malayalam (മലയാളം)"),
    ("kan", "Kannada (ಕನ್ನಡ)"),
    ("pan", "Punjabi (ਪੰਜਾਬੀ)"),
    ("san", "Sanskrit (संस्कृत)"),
    ("fra", "French (Français)"),
    ("spa", "Spanish (Español)"),
    ("deu", "German (Deutsch)"),
    ("jpn", "Japanese (日本語)"),
    ("kor", "Korean (한국어)"),
    ("zho", "Chinese (中文)"),
    ("ara", "Arabic (العربية)"),
    ("rus", "Russian (Русский)"),
]

QUICK_PROMPTS = [
    ("Emotional Hindi novels", "emotional Hindi classic novel Premchand family drama"),
    ("हिन्दी कविता व उपन्यास", "हिन्दी साहित्य उपन्यास कविता"),
    ("Epic Sci-Fi", "science fiction space opera dystopia future"),
    ("Dark Fantasy", "dark fantasy magic kingdom epic adventure"),
    ("Indian English Fiction", "India contemporary fiction literature family history"),
    ("Mystery & Thriller", "mystery detective thriller suspense murder"),
    ("Self-Help & Psychology", "psychology habits productivity self-help mindset"),
    ("Classics & Philosophy", "classic literature philosophy meaning life"),
]

# ---------- Fable-Inspired Theme Styles (Pearl #F7F4EE • Graphite #292229 • Iris #4D0C98) ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700&family=Noto+Serif+Devanagari:wght@600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', 'Noto Sans Devanagari', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #292229;
    }
    .stApp {
        background-color: #F7F4EE;
    }
    section[data-testid="stSidebar"] {
        background-color: #EFEAE1 !important;
        border-right: 1px solid #E2DBD0;
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }
    /* Pill-shaped Fable buttons */
    .stButton > button {
        border-radius: 999px !important;
        font-weight: 600 !important;
        border-color: #D7D0C6 !important;
        transition: transform 0.12s ease, box-shadow 0.15s ease, background-color 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(41, 34, 41, 0.10);
    }
    .stButton > button[kind="primary"] {
        background-color: #292229 !important;
        color: #FFFFFF !important;
        border: 1px solid #292229 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #4D0C98 !important;
        border-color: #4D0C98 !important;
    }
    /* Fable Editorial Hero with Cover Shelf Ribbon */
    .fable-hero {
        background: #FFFFFF;
        border: 1px solid #E6DFD5;
        border-radius: 26px;
        padding: 1.9rem 2.1rem 1.55rem 2.1rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 12px 32px -18px rgba(35, 8, 65, 0.18);
        position: relative;
        overflow: hidden;
    }
    .fable-hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1.4rem;
    }
    .fable-hero-copy {
        flex: 1 1 420px;
        min-width: 0;
    }
    .fable-eyebrow {
        display: inline-block;
        background: #EDDEFF;
        color: #4D0C98;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        padding: 0.28rem 0.8rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-family: 'Fraunces', 'Noto Serif Devanagari', Georgia, serif;
        font-size: 2.35rem;
        font-weight: 700;
        margin: 0 0 0.45rem 0;
        color: #070607;
        line-height: 1.1;
        letter-spacing: -0.025em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #4B4649;
        margin: 0;
        line-height: 1.55;
        max-width: 560px;
    }
    .fable-cover-mosaic {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.55rem;
        flex: 0 1 390px;
        padding: 0.4rem 0;
    }
    .mosaic-cover {
        width: 72px;
        height: 108px;
        object-fit: cover;
        border-radius: 10px;
        border: 2px solid #FFFFFF;
        box-shadow: 0 10px 20px -8px rgba(35, 8, 65, 0.35);
    }
    .mosaic-cover.m1 { transform: rotate(-6deg) translateY(6px); }
    .mosaic-cover.m2 { transform: rotate(-2deg) translateY(-4px); width: 78px; height: 118px; }
    .mosaic-cover.m3 { transform: rotate(2deg) translateY(-8px); width: 82px; height: 124px; z-index: 2; }
    .mosaic-cover.m4 { transform: rotate(5deg) translateY(-2px); width: 76px; height: 114px; }
    .mosaic-cover.m5 { transform: rotate(8deg) translateY(8px); }
    /* Fable Pastel Bento Strip */
    .fable-bento {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.65rem;
        margin-top: 1.25rem;
    }
    @media (max-width: 768px) {
        .fable-bento { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .bento-tile {
        border-radius: 16px;
        padding: 0.72rem 0.95rem;
        border: 1px solid rgba(41, 34, 41, 0.08);
    }
    .bento-iris { background: #EDDEFF; color: #230841; }
    .bento-amber { background: #FFF6DB; color: #634C04; }
    .bento-olive { background: #E9F3CE; color: #364702; }
    .bento-rose { background: #FFEAEF; color: #6D1D3F; }
    .bento-val {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.38rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .bento-lbl {
        font-size: 0.75rem;
        font-weight: 600;
        opacity: 0.82;
        margin-top: 0.15rem;
    }
    /* Fable Book Cards */
    .book-card-wrap {
        background: #FFFFFF;
        border: 1px solid #E6DFD5;
        border-radius: 20px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 4px 16px -8px rgba(41, 34, 41, 0.10);
        display: flex;
        gap: 1.15rem;
        align-items: flex-start;
    }
    .book-cover-img {
        width: 88px;
        min-width: 88px;
        height: 132px;
        object-fit: cover;
        border-radius: 10px;
        background: #F1ECE3;
        border: 1px solid #E1DDD6;
        box-shadow: 0 6px 14px -6px rgba(41, 34, 41, 0.28);
    }
    .book-cover-fallback {
        width: 88px;
        min-width: 88px;
        height: 132px;
        border-radius: 10px;
        background: linear-gradient(150deg, #230841 0%, #4D0C98 62%, #9042E9 100%);
        color: #FFFFFF;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        padding: 0.5rem;
        text-align: center;
        font-family: 'Fraunces', 'Noto Serif Devanagari', Georgia, serif;
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.25;
        box-shadow: 0 6px 14px -6px rgba(77, 12, 152, 0.35);
    }
    .book-cover-fallback.lang-hin {
        background: linear-gradient(150deg, #B84208 0%, #F25B0E 58%, #FAC826 100%);
    }
    .book-body { flex: 1; min-width: 0; }
    .book-top-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        flex-wrap: wrap;
    }
    .book-title {
        font-family: 'Fraunces', 'Noto Serif Devanagari', Georgia, serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: #070607;
        margin: 0;
        line-height: 1.25;
        letter-spacing: -0.01em;
    }
    .book-author {
        font-size: 0.9rem;
        color: #746E72;
        margin: 0.2rem 0 0.52rem 0;
        font-weight: 500;
    }
    .match-pill {
        background: #EDDEFF;
        color: #4D0C98;
        border: 1px solid #CCA7F7;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-bottom: 0.48rem;
    }
    .chip {
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        display: inline-block;
    }
    .chip-hin { background: #FFF6DB; color: #7A5E06; border: 1px solid #F4D46F; }
    .chip-eng { background: #EDDEFF; color: #4D0C98; border: 1px solid #CCA7F7; }
    .chip-other { background: #E4F5FF; color: #00479B; border: 1px solid #7AC3ED; }
    .chip-genre { background: #F7F4EE; color: #4B4649; border: 1px solid #E1DDD6; }
    .chip-reason { background: #FFEFE3; color: #A63C06; border: 1px solid #F7D1B6; font-weight: 500; }
    .book-meta {
        font-size: 0.81rem;
        color: #746E72;
        margin-bottom: 0.42rem;
    }
    .book-links {
        display: flex;
        gap: 0.55rem;
        flex-wrap: wrap;
        margin-top: 0.48rem;
    }
    .book-link-btn {
        font-size: 0.78rem;
        font-weight: 600;
        text-decoration: none;
        padding: 0.28rem 0.82rem;
        border-radius: 999px;
        border: 1px solid #D7D0C6;
        color: #292229 !important;
        background: #F7F4EE;
    }
    .book-link-btn:hover {
        background: #292229;
        color: #FFFFFF !important;
        text-decoration: none;
    }
    .book-link-amazon {
        background: #FFF6DB;
        border-color: #F4D46F;
        color: #634C04 !important;
    }
    .book-link-amazon:hover {
        background: #FAC826;
        color: #070607 !important;
    }
    .profile-box {
        background: #FFFFFF;
        border: 1px solid #E6DFD5;
        border-radius: 20px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px -8px rgba(41, 34, 41, 0.08);
    }
    .reader-shelf-card {
        background: #FFFFFF;
        border: 1px solid #E6DFD5;
        border-left: 6px solid #4D0C98;
        border-radius: 16px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 4px 14px -8px rgba(35, 8, 65, 0.12);
    }
    .small-note {
        font-size: 0.82rem;
        color: #746E72;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        color: #746E72;
        font-size: 0.92rem;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #4D0C98 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #4D0C98 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Singletons & Initial Seeding ----------
@st.cache_resource
def get_services():
    db = BookDatabase()
    api = LiveBookAPI(timeout=10.0)
    recommender = HybridBookRecommender(db=db, api=api)
    return db, api, recommender


def ensure_seeded(db: BookDatabase, api: LiveBookAPI) -> None:
    if db.book_count() > 0:
        return
    with st.status("Initializing real-time book database from Open Library (Hindi, English & global books)...", expanded=True) as status:
        progress = st.progress(0.0)
        msg = st.empty()

        def on_progress(idx: int, total: int, query: str, lang: str, added: int) -> None:
            progress.progress(idx / total)
            msg.write(f"Syncing `{lang}` — {query} (+{added} books)")

        summary = seed_real_books(db, api=api, progress_callback=on_progress)
        status.update(
            label=f"Real-time database ready with {summary['catalog_size']} published books!",
            state="complete",
            expanded=False,
        )


def _language_chip_class(code: str) -> str:
    if code == "hin":
        return "chip-hin"
    if code == "eng":
        return "chip-eng"
    return "chip-other"


def _render_book_card_html(book: Dict[str, Any], rank: Optional[int] = None, show_match: bool = False) -> str:
    title = html.escape(str(book.get("title") or "Untitled"))
    author = html.escape(str(book.get("author") or "Unknown Author"))
    lang_code = str(book.get("language_code") or "und")
    lang_name = html.escape(str(book.get("language_name") or LANGUAGE_LABELS.get(lang_code, "Other")))
    genre = html.escape(str(book.get("genre") or "Fiction"))
    cover_url = html.escape(str(book.get("cover_url") or ""))
    year = book.get("publication_year")
    pages = book.get("pages")
    avg_rating = book.get("avg_rating")
    ratings_count = int(book.get("ratings_count") or 0)
    editions = int(book.get("edition_count") or 1)
    isbn = html.escape(str(book.get("isbn") or ""))
    ol_url = html.escape(str(book.get("openlibrary_url") or ""))
    amazon_url = html.escape(str(book.get("amazon_link") or ""))

    prefix = f"{rank}. " if rank is not None else ""
    fallback_short = html.escape(str(book.get("title") or "Book")[:34])
    fallback_cls = "book-cover-fallback lang-hin" if lang_code == "hin" else "book-cover-fallback"

    if cover_url:
        cover_html = f'<img src="{cover_url}" alt="Cover" class="book-cover-img" loading="lazy" />'
    else:
        cover_html = f'<div class="{fallback_cls}">{fallback_short}</div>'

    match_html = ""
    if show_match and book.get("match_pct") is not None:
        match_html = f'<span class="match-pill">{int(book["match_pct"])}% match</span>'

    meta_parts = []
    if avg_rating and float(avg_rating) > 0:
        meta_parts.append(f"⭐ <strong>{float(avg_rating):.2f}</strong> ({ratings_count:,} ratings)")
    else:
        meta_parts.append("⭐ New / Unrated")
    if year:
        meta_parts.append(f"📅 {int(year)}")
    if pages:
        meta_parts.append(f"📄 {int(pages)} pp.")
    meta_parts.append(f"🌍 {editions:,} ed.")
    if isbn:
        meta_parts.append(f"ISBN {isbn}")
    meta_html = " &nbsp;•&nbsp; ".join(meta_parts)

    reasons_html = ""
    if book.get("reasons"):
        reason_chips = "".join(
            f'<span class="chip chip-reason">✨ {html.escape(str(r))}</span>'
            for r in book["reasons"][:3]
        )
        reasons_html = f'<div class="chip-row">{reason_chips}</div>'

    user_read_badge = ""
    if book.get("user_rating") is not None:
        user_read_badge = f'<span class="chip chip-hin">Your rating: {float(book["user_rating"]):.1f}★</span>'

    links = []
    if amazon_url:
        links.append(f'<a href="{amazon_url}" target="_blank" rel="noopener" class="book-link-btn book-link-amazon">🛒 Search on Amazon</a>')
    if ol_url:
        links.append(f'<a href="{ol_url}" target="_blank" rel="noopener" class="book-link-btn">📘 Open Library</a>')
    links_html = f'<div class="book-links">{"".join(links)}</div>' if links else ""

    return "".join(
        [
            '<div class="book-card-wrap">',
            cover_html,
            '<div class="book-body">',
            '<div class="book-top-row">',
            '<div>',
            f'<div class="book-title">{prefix}{title}</div>',
            f'<div class="book-author">by {author}</div>',
            '</div>',
            match_html,
            '</div>',
            '<div class="chip-row">',
            f'<span class="chip {_language_chip_class(lang_code)}">{lang_name}</span>',
            f'<span class="chip chip-genre">{genre}</span>',
            user_read_badge,
            '</div>',
            f'<div class="book-meta">{meta_html}</div>',
            reasons_html,
            links_html,
            '</div>',
            '</div>',
        ]
    )


def render_book_with_actions(
    book: Dict[str, Any],
    db: BookDatabase,
    user_id: str,
    already_read_ids: set[str],
    key_prefix: str,
    rank: Optional[int] = None,
    show_match: bool = False,
) -> None:
    st.markdown(_render_book_card_html(book, rank=rank, show_match=show_match), unsafe_allow_html=True)

    book_id = str(book["book_id"])
    is_read = book_id in already_read_ids
    rating_state_key = f"{key_prefix}_rate_open_{book_id}"

    col_a, col_b, col_c, col_spacer = st.columns([1.35, 1.25, 1.0, 3.0])
    with col_a:
        if is_read:
            st.caption("✅ In your Recent Reads")
        else:
            if st.button("📖 Mark as Read", key=f"{key_prefix}_mark_{book_id}", use_container_width=True):
                st.session_state[rating_state_key] = not st.session_state.get(rating_state_key, False)
    with col_b:
        if st.button("🔁 More Like This", key=f"{key_prefix}_sim_{book_id}", use_container_width=True):
            st.session_state["similar_target_id"] = book_id
            st.session_state["similar_target_title"] = book.get("title", "Book")
            st.rerun()
    with col_c:
        desc_key = f"{key_prefix}_desc_{book_id}"
        if st.button("📝 Synopsis", key=f"{key_prefix}_syn_{book_id}", use_container_width=True):
            st.session_state[desc_key] = not st.session_state.get(desc_key, False)

    if st.session_state.get(rating_state_key, False) and not is_read:
        with st.container(border=True):
            rc1, rc2, rc3 = st.columns([1.3, 2.2, 1.0])
            with rc1:
                my_rating = st.slider("Your rating", 1.0, 5.0, 4.5, 0.5, key=f"{key_prefix}_sl_{book_id}")
            with rc2:
                my_note = st.text_input("Quick note (optional)", placeholder="Loved the characters / prose...", key=f"{key_prefix}_nt_{book_id}")
            with rc3:
                st.write("")
                if st.button("Save Read", type="primary", key=f"{key_prefix}_sv_{book_id}", use_container_width=True):
                    db.upsert_book(book)
                    db.add_recent_read(book_id=book_id, user_id=user_id, user_rating=my_rating, notes=my_note)
                    st.session_state[rating_state_key] = False
                    st.toast(f"Added “{book.get('title')}” to Recent Reads!", icon="📚")
                    st.rerun()

    if st.session_state.get(f"{key_prefix}_desc_{book_id}", False):
        desc = str(book.get("description") or "").strip()
        if not desc and book_id.startswith("ol:"):
            _, api, _ = get_services()
            with st.spinner("Loading synopsis from Open Library..."):
                desc = api.fetch_work_description(book_id)
                if desc:
                    updated = dict(book)
                    updated["description"] = desc
                    db.upsert_book(updated)
        if desc:
            st.info(desc[:900] + ("…" if len(desc) > 900 else ""))
        else:
            st.caption("No synopsis available for this edition on Open Library.")


def main() -> None:
    db, api, recommender = get_services()
    ensure_seeded(db, api)

    # ---------- Sidebar ----------
    st.sidebar.markdown("### 👤 Reader Profile")
    profiles = db.get_user_profiles()
    if "active_profile" not in st.session_state:
        st.session_state["active_profile"] = "default"
    if st.session_state["active_profile"] not in profiles:
        profiles.append(st.session_state["active_profile"])

    selected_profile = st.sidebar.selectbox(
        "Active reader",
        profiles,
        index=profiles.index(st.session_state["active_profile"]),
        format_func=lambda p: "Default Reader" if p == "default" else p,
    )
    st.session_state["active_profile"] = selected_profile

    with st.sidebar.expander("➕ Switch / Create Profile"):
        new_profile = st.text_input("Profile name", placeholder="e.g. aarav, priya")
        if st.button("Switch Profile", use_container_width=True) and new_profile.strip():
            clean = new_profile.strip().lower().replace(" ", "_")
            st.session_state["active_profile"] = clean
            st.rerun()

    user_id = st.session_state["active_profile"]
    recent_reads = db.get_recent_reads(user_id=user_id)
    read_ids = {str(r["book_id"]) for r in recent_reads}

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🌐 Language & Genre Filters")

    available_langs = db.get_available_languages()
    lang_options: List[tuple[str, str]] = []
    seen_codes = set()
    for code, name, cnt in available_langs:
        lang_options.append((code, f"{name} ({cnt})"))
        seen_codes.add(code)
    for code, label in MAJOR_LANGUAGES:
        if code not in seen_codes:
            lang_options.append((code, f"{label} (live)"))

    selected_lang_codes = st.sidebar.multiselect(
        "Preferred Languages",
        options=[c for c, _ in lang_options],
        format_func=lambda c: dict(lang_options).get(c, LANGUAGE_LABELS.get(c, c.upper())),
        placeholder="All languages (Hindi, English, ...)",
    )

    available_genres = db.get_available_genres()
    selected_genres = st.sidebar.multiselect(
        "Preferred Genres",
        options=available_genres,
        placeholder="All genres",
    )

    year_range = st.sidebar.slider("Publication Year Range", 1800, 2026, (1850, 2026))
    num_recs = st.sidebar.slider("Recommendations to show", 4, 20, 8)
    exclude_read = st.sidebar.checkbox("Exclude books I already read", value=True)
    live_expand = st.sidebar.checkbox(
        "Real-time web discovery",
        value=True,
        help="Automatically queries Open Library based on your input & recent reads and saves new published books to your database.",
    )

    with st.sidebar.expander("🎯 Optional Demographic Boost"):
        use_demo = st.checkbox("Use age & gender preference", value=False)
        user_age = st.slider("Age", 5, 80, 24) if use_demo else None
        user_gender = st.selectbox("Gender", ["Male", "Female"]) if use_demo else None

    stats = db.get_catalog_stats()
    ensure_sample_book_pdf(db, user_id=user_id)
    pdf_books = db.get_pdf_books(user_id=user_id)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"📚 **{stats['total_books']:,}** published books in SQLite DB  \n"
        f"🌍 **{len(stats['languages'])}** languages  \n"
        f"📕 **{len(pdf_books)}** PDFs on your reading desk  \n"
        f"📖 **{len(recent_reads)}** recent reads saved"
    )

    # ---------- Hero Banner (Fable-Inspired Editorial Card + Cover Mosaic + Bento Strip) ----------
    lang_map = {l["language_code"]: l["count"] for l in stats["languages"]}
    hindi_cnt = lang_map.get("hin", 0)
    english_cnt = lang_map.get("eng", 0)
    other_cnt = max(0, stats["total_books"] - hindi_cnt - english_cnt)

    # Pull 5 real book covers from SQLite (mixing Hindi & English like Fable's cover ribbon!)
    mosaic_eng = [b for b in db.get_all_books(languages=["eng"], primary_language_only=True, limit=20) if b.get("cover_url")]
    mosaic_hin = [b for b in db.get_all_books(languages=["hin"], primary_language_only=True, limit=20) if b.get("cover_url")]
    mosaic_picks = []
    if mosaic_eng:
        mosaic_picks.append(mosaic_eng[0])
    if mosaic_hin:
        mosaic_picks.append(mosaic_hin[0])
    if len(mosaic_eng) > 1:
        mosaic_picks.append(mosaic_eng[1])
    if len(mosaic_hin) > 1:
        mosaic_picks.append(mosaic_hin[1])
    if len(mosaic_eng) > 2:
        mosaic_picks.append(mosaic_eng[2])
    mosaic_html = "".join(
        f'<img src="{html.escape(b["cover_url"])}" alt="{html.escape(b["title"])}" class="mosaic-cover m{idx}" />'
        for idx, b in enumerate(mosaic_picks[:5], start=1)
    )

    hero_html = "".join(
        [
            '<div class="fable-hero">',
            '<div class="fable-hero-top">',
            '<div class="fable-hero-copy">',
            '<span class="fable-eyebrow">BookWise &bull; Personal Reading Sanctuary</span>',
            '<h1 class="hero-title">The modern sanctuary for every reader.</h1>',
            '<p class="hero-subtitle">Organize the books you own, read imported PDFs like printed editions, and match stories to your exact emotion &mdash; across <strong>Hindi, English &amp; world languages</strong>.</p>',
            '</div>',
            f'<div class="fable-cover-mosaic">{mosaic_html}</div>',
            '</div>',
            '<div class="fable-bento">',
            f'<div class="bento-tile bento-iris"><div class="bento-val">{stats["total_books"]:,}</div><div class="bento-lbl">Published Books in Library</div></div>',
            f'<div class="bento-tile bento-amber"><div class="bento-val">{hindi_cnt:,}</div><div class="bento-lbl">Hindi (हिन्दी) Titles</div></div>',
            f'<div class="bento-tile bento-olive"><div class="bento-val">{english_cnt:,}</div><div class="bento-lbl">English &amp; +{other_cnt} Global</div></div>',
            f'<div class="bento-tile bento-rose"><div class="bento-val">{len(pdf_books)} / {len(recent_reads)}</div><div class="bento-lbl">PDF Desk / Recent Reads</div></div>',
            '</div>',
            '</div>',
        ]
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # ---------- Handle One-Click "More Like This" Modal Section ----------
    if st.session_state.get("similar_target_id"):
        target_id = st.session_state["similar_target_id"]
        target_title = st.session_state.get("similar_target_title", "Book")
        with st.container(border=True):
            hc1, hc2 = st.columns([5, 1])
            with hc1:
                st.markdown(f"### 🔁 Books Similar to “{target_title}”")
            with hc2:
                if st.button("✖ Close", use_container_width=True):
                    st.session_state.pop("similar_target_id", None)
                    st.session_state.pop("similar_target_title", None)
                    st.rerun()
            with st.spinner("Finding similar published books..."):
                sim_books = recommender.recommend_similar_to_book(
                    target_id,
                    n_recommendations=6,
                    live_expand=live_expand,
                )
            if sim_books:
                for idx, sbook in enumerate(sim_books, 1):
                    render_book_with_actions(sbook, db, user_id, read_ids, key_prefix="sim", rank=idx, show_match=True)
            else:
                st.info("No similar books found yet. Try searching on Open Library in the Live Search tab.")

    # ---------- Tabs ----------
    tab_for_you, tab_explore, tab_pdf_reader, tab_search, tab_reads, tab_catalog = st.tabs(
        [
            "✨ For You",
            "🧭 Categories & Emotions",
            f"📕 PDF Book Reader ({len(pdf_books)})",
            "🔎 Live Book Search",
            f"📖 Recent Reads ({len(recent_reads)})",
            "📊 Catalog",
        ]
    )

    # ==========================================================
    # TAB 1: Personalized Recommendations
    # ==========================================================
    with tab_for_you:
        if "rec_query" not in st.session_state:
            st.session_state["rec_query"] = ""

        st.markdown("#### What do you feel like reading?")
        q_col1, q_col2 = st.columns([4.5, 1.3])
        with q_col1:
            user_query = st.text_input(
                "Describe a book, mood, topic, title, or author (English or हिन्दी)",
                value=st.session_state["rec_query"],
                placeholder="e.g., emotional Hindi novel by Premchand, space adventure, गुनाहों का देवता, mystery thriller...",
                label_visibility="collapsed",
                key="query_input_widget",
            )
            st.session_state["rec_query"] = user_query
        with q_col2:
            get_recs_clicked = st.button("✨ Recommend Books", type="primary", use_container_width=True)

        # Quick suggestion chips
        st.caption("Try a quick prompt:")
        chip_cols = st.columns(4)
        for i, (label, prompt_val) in enumerate(QUICK_PROMPTS):
            with chip_cols[i % 4]:
                if st.button(label, key=f"qp_{i}", use_container_width=True):
                    st.session_state["rec_query"] = prompt_val
                    st.session_state["force_recommend"] = True
                    st.rerun()

        # Recent reads context banner
        if recent_reads:
            recent_names = ", ".join(
                f"“{r['title']}”" + (f" ({float(r['user_rating']):.1f}★)" if r.get("user_rating") else "")
                for r in recent_reads[:4]
            )
            more = f" +{len(recent_reads) - 4} more" if len(recent_reads) > 4 else ""
            st.success(f"📖 Personalizing using your recent reads: {recent_names}{more}")
        else:
            st.info(
                "💡 **Tip:** Add a few books you recently read (Hindi, English, or any language) in **Live Book Search** "
                "or click **Mark as Read** on any card below — recommendations will adapt to your taste immediately!"
            )

        # Auto-compute recommendations on initial load or when button clicked / filters change
        cache_sig = (
            user_query.strip(),
            user_id,
            tuple(sorted(read_ids)),
            tuple(sorted(selected_lang_codes)),
            tuple(sorted(selected_genres)),
            year_range,
            num_recs,
            exclude_read,
            live_expand,
            user_age,
            user_gender,
        )
        should_refresh = (
            get_recs_clicked
            or st.session_state.pop("force_recommend", False)
            or st.session_state.get("last_rec_sig") != cache_sig
        )

        if should_refresh:
            with st.spinner("Scoring catalog & discovering live published books..." if live_expand else "Generating personalized recommendations..."):
                recs, meta = recommender.recommend(
                    user_query=user_query,
                    user_id=user_id,
                    recent_reads=recent_reads,
                    preferred_languages=selected_lang_codes or None,
                    preferred_genres=selected_genres or None,
                    user_age=user_age,
                    user_gender=user_gender,
                    min_year=year_range[0],
                    max_year=year_range[1],
                    exclude_read=exclude_read,
                    live_expand=live_expand,
                    n_recommendations=num_recs,
                )
                st.session_state["last_recs"] = recs
                st.session_state["last_rec_meta"] = meta
                st.session_state["last_rec_sig"] = cache_sig

        recs = st.session_state.get("last_recs", [])
        meta = st.session_state.get("last_rec_meta", {})

        if recs:
            live_added = int(meta.get("live_added") or 0)
            scored_cnt = int(meta.get("candidates_scored") or len(recs))
            status_bits = [f"Showing **{len(recs)}** recommendations ranked from **{scored_cnt:,}** real published books"]
            if live_added > 0:
                status_bits.append(f"• **+{live_added}** brand-new books discovered live from Open Library & saved to DB!")
            st.caption(" ".join(status_bits))

            for idx, book in enumerate(recs, 1):
                render_book_with_actions(
                    book,
                    db,
                    user_id,
                    read_ids,
                    key_prefix="rec",
                    rank=idx,
                    show_match=True,
                )
        else:
            st.warning("No books matched your current filters. Try broadening the language/genre filters or search in Live Book Search.")

    # ==========================================================
    # TAB 2: Discover by Category, Goal & Novel Emotion
    # ==========================================================
    with tab_explore:
        st.markdown("#### 🧭 Find Books by What You Want to Learn — or How You Want to Feel")
        st.caption(
            "Choose a **learning goal / category** (like *Learn a Language* or *Build Habits*), or pick the **emotion** "
            "you want a novel to spark (*Heartbreaking*, *Chilling*, *Cozy & Relaxing*, *Inspiring*, and more)."
        )

        mode = st.radio(
            "Browse mode",
            options=["category", "emotion"],
            format_func=lambda m: (
                "🎯 By Category / Learning Goal (Language, Habits, Money, Wisdom...)"
                if m == "category"
                else "💫 By Novel Emotion / Mood (Heartbreak, Chills, Relaxing...)"
            ),
            horizontal=True,
            label_visibility="collapsed",
            key="explore_mode",
        )

        if mode == "category":
            profiles_dict = CATEGORY_PROFILES
            state_key = "selected_category_key"
            default_key = "build_habits"
            btn_cols = st.columns(5)
            for idx, (pkey, prof) in enumerate(profiles_dict.items()):
                with btn_cols[idx % 5]:
                    is_active = st.session_state.get(state_key, default_key) == pkey
                    if st.button(
                        f"{prof.icon} {prof.label}",
                        key=f"cat_btn_{pkey}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state[state_key] = pkey
                        st.rerun()
        else:
            profiles_dict = EMOTION_PROFILES
            state_key = "selected_emotion_key"
            default_key = "heartbreak"
            btn_cols = st.columns(4)
            for idx, (pkey, prof) in enumerate(profiles_dict.items()):
                with btn_cols[idx % 4]:
                    is_active = st.session_state.get(state_key, default_key) == pkey
                    if st.button(
                        f"{prof.icon} {prof.label}",
                        key=f"emo_btn_{pkey}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state[state_key] = pkey
                        st.rerun()

        active_key = st.session_state.get(state_key, default_key)
        if active_key not in profiles_dict:
            active_key = default_key
        active_profile = profiles_dict[active_key]

        # Highlight banner for active goal or emotion (zero-indentation compact HTML)
        banner_html = "".join(
            [
                f'<div style="background:{active_profile.accent_bg};border:1px solid {active_profile.accent_border};border-radius:20px;padding:1.05rem 1.35rem;margin:0.9rem 0 0.85rem 0;">',
                f'<div style="font-size:1.12rem;font-weight:700;color:{active_profile.accent_fg};margin-bottom:0.2rem;">{active_profile.icon} {html.escape(active_profile.label)}</div>',
                f'<div style="font-size:0.92rem;color:#1E293B;font-weight:500;">{html.escape(active_profile.tagline)}</div>',
                f'<div style="font-size:0.82rem;color:#475569;margin-top:0.2rem;">{html.escape(active_profile.help_text)}</div>',
                '</div>',
            ]
        )
        st.markdown(banner_html, unsafe_allow_html=True)

        # Extra controls row (Target language selector for "Learn a Language", filter, count)
        target_learn_lang: Optional[str] = None
        if active_profile.key == "learn_language":
            lc1, lc2, lc3 = st.columns([2.2, 1.5, 1.0])
            with lc1:
                learn_keys = list(LEARN_LANGUAGE_OPTIONS.keys())
                target_learn_lang = st.selectbox(
                    "Which language do you want to learn?",
                    options=learn_keys,
                    index=learn_keys.index("hin"),
                    format_func=lambda k: f"Learn {LEARN_LANGUAGE_OPTIONS[k]['label']}",
                    key="explore_target_learn_lang",
                )
            with lc2:
                explore_book_lang = st.selectbox(
                    "Book edition language",
                    options=["all", "eng", "hin"],
                    format_func=lambda c: {"all": "All Languages", "eng": "English", "hin": "Hindi (हिन्दी)"}[c],
                    key="explore_book_lang_learn",
                )
            with lc3:
                explore_limit = st.selectbox("Show", [6, 8, 12, 16], index=1, key="explore_limit_learn")
        else:
            ec1, ec2, ec3 = st.columns([2.0, 1.2, 1.5])
            with ec1:
                exp_lang_opts = [("all", "All Languages (Hindi, English & More)")] + MAJOR_LANGUAGES
                explore_book_lang = st.selectbox(
                    "Filter book language",
                    options=[c for c, _ in exp_lang_opts],
                    format_func=lambda c: dict(exp_lang_opts).get(c, c),
                    key=f"explore_lang_{active_profile.key}",
                )
            with ec2:
                explore_limit = st.selectbox("Show", [6, 8, 12, 16], index=1, key=f"explore_limit_{active_profile.key}")
            with ec3:
                st.write("")
                st.write("")
                force_sync_btn = st.button("🔄 Refresh from Open Library", key=f"exp_sync_{active_profile.key}", use_container_width=True)
                if force_sync_btn:
                    st.session_state["explore_force_sync"] = True

        # Effective language filter combines sidebar filter unless overridden locally
        eff_langs: Optional[List[str]] = None
        if explore_book_lang != "all":
            eff_langs = [explore_book_lang]
        elif selected_lang_codes and active_profile.key != "learn_language":
            eff_langs = selected_lang_codes

        explore_sig = (
            active_profile.key,
            target_learn_lang or "",
            tuple(sorted(eff_langs or [])),
            explore_limit,
            tuple(sorted(read_ids)),
        )
        do_explore_sync = bool(st.session_state.pop("explore_force_sync", False))
        if do_explore_sync or st.session_state.get("last_explore_sig") != explore_sig:
            with st.spinner(f"Finding the best books for {active_profile.label}..."):
                exp_books, exp_added = find_by_category_or_emotion(
                    profile=active_profile,
                    db=db,
                    api=api,
                    target_language=target_learn_lang,
                    filter_languages=eff_langs,
                    recent_reads=recent_reads,
                    live_sync=live_expand or do_explore_sync,
                    limit=int(explore_limit),
                )
            st.session_state["last_explore_books"] = exp_books
            st.session_state["last_explore_added"] = exp_added
            st.session_state["last_explore_sig"] = explore_sig
            if exp_added > 0:
                st.rerun()

        exp_books = st.session_state.get("last_explore_books", [])
        exp_added = int(st.session_state.get("last_explore_added") or 0)
        if exp_books:
            cap_bits = [f"Showing **{len(exp_books)}** top published books for **{active_profile.label}**"]
            if active_profile.key == "learn_language" and target_learn_lang:
                cap_bits.append(f"({LEARN_LANGUAGE_OPTIONS[target_learn_lang]['label']})")
            if exp_added > 0:
                cap_bits.append(f"• **+{exp_added}** newly synced from Open Library!")
            st.caption(" ".join(cap_bits))
            for idx, book in enumerate(exp_books, 1):
                render_book_with_actions(
                    book,
                    db,
                    user_id,
                    read_ids,
                    key_prefix=f"exp_{active_profile.key}",
                    rank=idx,
                    show_match=True,
                )
        else:
            st.info(
                "No books matched this exact language filter yet. Try switching the language filter to "
                "**All Languages** or enable **Real-time web discovery** in the sidebar."
            )

    # ==========================================================
    # TAB 3: Personal PDF Book Reader (Printed-Book Experience)
    # ==========================================================
    with tab_pdf_reader:
        st.markdown("#### 📕 My Printed-Book PDF Reader")
        st.caption(
            "Import any PDF book (English, Hindi, scanned or text) and read every page on warm **Fable Pearl** book paper — "
            "scroll continuously, drag to move, open a **2-page hardcover spread**, or read in **reflowed serif literary typography**."
        )

        # ---- Import PDF Expander ----
        with st.expander("📥 Import a PDF Book onto My Reading Desk", expanded=False):
            uploaded_pdf = st.file_uploader(
                "Choose a PDF file",
                type=["pdf"],
                accept_multiple_files=False,
                key="pdf_uploader_widget",
            )
            ic1, ic2, ic3 = st.columns([2.2, 2.0, 1.3])
            with ic1:
                imp_title = st.text_input("Book title (optional — auto-detected)", placeholder="e.g. Godan, Atomic Habits", key="pdf_imp_title")
            with ic2:
                imp_author = st.text_input("Author (optional — auto-detected)", placeholder="e.g. Munshi Premchand", key="pdf_imp_author")
            with ic3:
                imp_lang_opts = [("", "Auto-detect")] + MAJOR_LANGUAGES
                imp_lang = st.selectbox(
                    "Language",
                    options=[c for c, _ in imp_lang_opts],
                    format_func=lambda c: dict(imp_lang_opts).get(c, c),
                    key="pdf_imp_lang",
                )
            if st.button("📚 Add PDF to My Shelf & Open", type="primary", disabled=uploaded_pdf is None):
                if uploaded_pdf is not None:
                    try:
                        with st.spinner("Importing & preparing printed book pages..."):
                            imported = import_pdf_bytes(
                                db=db,
                                file_bytes=uploaded_pdf.getvalue(),
                                original_filename=uploaded_pdf.name,
                                user_id=user_id,
                                custom_title=imp_title,
                                custom_author=imp_author,
                                custom_language=imp_lang,
                            )
                        st.session_state["active_pdf_id"] = imported["pdf_id"]
                        st.session_state[f"pdf_page_{imported['pdf_id']}"] = 1
                        st.toast(f"Imported “{imported['title']}” ({imported['total_pages']} pages)!", icon="📕")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not import this PDF: {exc}")

        pdf_books = db.get_pdf_books(user_id=user_id)
        if not pdf_books:
            st.info("No PDF books yet. Upload a PDF above to start reading it like a printed book!")
        else:
            # Select active PDF book
            pdf_map = {p["pdf_id"]: p for p in pdf_books}
            if st.session_state.get("active_pdf_id") not in pdf_map:
                st.session_state["active_pdf_id"] = pdf_books[0]["pdf_id"]

            sc_sel, sc_del = st.columns([5.2, 1.0])
            with sc_sel:
                active_pdf_id = st.selectbox(
                    "Choose a book from your PDF shelf",
                    options=list(pdf_map.keys()),
                    index=list(pdf_map.keys()).index(st.session_state["active_pdf_id"]),
                    format_func=lambda pid: (
                        f"{pdf_map[pid]['title']} — {pdf_map[pid]['author']} "
                        f"({pdf_map[pid]['current_page']}/{pdf_map[pid]['total_pages']} pp.)"
                    ),
                    key="pdf_shelf_selector",
                )
                st.session_state["active_pdf_id"] = active_pdf_id
            active_pdf = pdf_map[active_pdf_id]
            total_pages = int(active_pdf["total_pages"])
            bookmarks = sorted({int(x) for x in active_pdf.get("bookmarks", [])})
            notes = list(active_pdf.get("notes", []))

            with sc_del:
                st.write("")
                st.write("")
                if st.button("🗑️ Remove", key=f"rm_pdf_{active_pdf_id}", use_container_width=True):
                    removed_path = db.delete_pdf_book(active_pdf_id)
                    if removed_path:
                        from pathlib import Path as _P
                        try:
                            _P(removed_path).unlink(missing_ok=True)
                        except OSError:
                            pass
                    st.session_state.pop("active_pdf_id", None)
                    st.toast("Removed PDF from your reading desk.", icon="🗑️")
                    st.rerun()

            # Persist current page in session state
            pg_state_key = f"pdf_page_{active_pdf_id}"
            if pg_state_key not in st.session_state:
                st.session_state[pg_state_key] = max(1, min(total_pages, int(active_pdf["current_page"])))
            cur_page = max(1, min(total_pages, int(st.session_state[pg_state_key])))
            pct_done = int(round((cur_page / max(1, total_pages)) * 100))

            # Shelf Progress Summary Card (compact single-line HTML)
            lang_lbl = html.escape(LANGUAGE_LABELS.get(active_pdf.get("language_code", "eng"), "English"))
            shelf_card_html = "".join(
                [
                    '<div class="reader-shelf-card">',
                    '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.6rem;">',
                    '<div>',
                    f'<div style="font-family:\'Playfair Display\',Georgia,serif;font-size:1.15rem;font-weight:700;color:#292229;">{html.escape(active_pdf["title"])}</div>',
                    f'<div style="font-size:0.84rem;color:#746E72;">by {html.escape(active_pdf["author"])} &nbsp;&bull;&nbsp; {lang_lbl} &nbsp;&bull;&nbsp; {total_pages} pages &nbsp;&bull;&nbsp; {format_file_size(int(active_pdf.get("file_size") or 0))} &nbsp;&bull;&nbsp; {len(bookmarks)} bookmarks &nbsp;&bull;&nbsp; {len(notes)} notes</div>',
                    '</div>',
                    f'<span class="match-pill">Page {cur_page} of {total_pages} ({pct_done}%)</span>',
                    '</div>',
                    '<div style="height:6px;background:#EDE7DC;border-radius:999px;margin-top:0.6rem;overflow:hidden;">',
                    f'<div style="height:100%;width:{pct_done}%;background:#4D0C98;border-radius:999px;"></div>',
                    '</div>',
                    '</div>',
                ]
            )
            st.markdown(shelf_card_html, unsafe_allow_html=True)

            # ---- Reading Desk Controls ----
            rc1, rc2, rc3, rc4 = st.columns([2.2, 1.8, 1.4, 1.2])
            with rc1:
                view_mode = st.selectbox(
                    "Reading View",
                    options=["scroll", "spread", "single", "text"],
                    format_func=lambda v: {
                        "scroll": "📜 Scroll Book",
                        "spread": "📖 Open Book Spread",
                        "single": "📄 Single Page",
                        "text": "🖋️ Literary Text",
                    }[v],
                    key="pdf_view_mode",
                )
            with rc2:
                paper_style = st.selectbox(
                    "Book Paper Tone",
                    options=list(PAPER_STYLES.keys()),
                    format_func=lambda k: PAPER_STYLES[k]["label"],
                    key="pdf_paper_style",
                )
            with rc3:
                if view_mode == "text":
                    font_px = st.slider("Font Size (px)", 14, 28, 18, 1, key="pdf_font_px")
                    zoom_pct = 100
                else:
                    zoom_pct = st.slider("Zoom (%)", 70, 165, 100, 5, key="pdf_zoom_pct")
                    font_px = 18
            with rc4:
                if view_mode == "scroll":
                    load_all_default = total_pages <= 15
                    show_all_pages = st.checkbox("All pages", value=load_all_default, key=f"pdf_all_{active_pdf_id}")
                    window_size = 10
                else:
                    show_all_pages = False
                    window_size = 10
                is_bm = cur_page in bookmarks
                if st.button("🔖 Unmark" if is_bm else "🔖 Bookmark", key="pdf_bm_btn", use_container_width=True):
                    added_bm = db.toggle_pdf_bookmark(active_pdf_id, cur_page)
                    st.toast(f"{'Bookmarked' if added_bm else 'Removed bookmark on'} page {cur_page}", icon="🔖")
                    st.rerun()

            # ---- Navigation Bar ----
            step = 2 if view_mode == "spread" else (window_size if (view_mode == "scroll" and not show_all_pages) else 1)
            nc1, nc2, nc3, nc4, nc5 = st.columns([0.9, 1.0, 2.2, 1.0, 0.9])
            with nc1:
                if st.button("⏮ Start", disabled=cur_page <= 1, use_container_width=True, key="pdf_nav_start"):
                    st.session_state[pg_state_key] = 1
                    db.update_pdf_progress(active_pdf_id, 1)
                    st.rerun()
            with nc2:
                if st.button("◀ Prev", disabled=cur_page <= 1, use_container_width=True, key="pdf_nav_prev"):
                    np_val = max(1, cur_page - step)
                    st.session_state[pg_state_key] = np_val
                    db.update_pdf_progress(active_pdf_id, np_val)
                    st.rerun()
            with nc3:
                jumped = st.number_input(
                    "Jump to page",
                    min_value=1,
                    max_value=total_pages,
                    value=cur_page,
                    step=1,
                    label_visibility="collapsed",
                    key=f"pdf_jump_input_{active_pdf_id}",
                )
                if int(jumped) != cur_page:
                    st.session_state[pg_state_key] = int(jumped)
                    db.update_pdf_progress(active_pdf_id, int(jumped))
                    st.rerun()
            with nc4:
                if st.button("Next ▶", disabled=cur_page >= total_pages, use_container_width=True, key="pdf_nav_next"):
                    np_val = min(total_pages, cur_page + step)
                    st.session_state[pg_state_key] = np_val
                    db.update_pdf_progress(active_pdf_id, np_val)
                    st.rerun()
            with nc5:
                if st.button("End ⏭", disabled=cur_page >= total_pages, use_container_width=True, key="pdf_nav_end"):
                    st.session_state[pg_state_key] = total_pages
                    db.update_pdf_progress(active_pdf_id, total_pages)
                    st.rerun()

            # Save progress whenever viewing
            if int(active_pdf["current_page"]) != cur_page:
                db.update_pdf_progress(active_pdf_id, cur_page)

            # ---- Render the Printed Book Canvas ----
            if view_mode == "scroll":
                if show_all_pages:
                    s_pg, e_pg = 1, min(total_pages, 40)
                    if total_pages > 40:
                        st.caption(f"Showing first 40 of {total_pages} pages to keep scrolling smooth. Use **Jump to page** or uncheck **All pages** to move chapter-by-chapter.")
                        s_pg = cur_page
                        e_pg = min(total_pages, cur_page + 39)
                else:
                    s_pg = cur_page
                    e_pg = min(total_pages, cur_page + window_size - 1)
                dpi_val = 125 if (e_pg - s_pg) >= 8 else 145
                book_html = build_printed_scroll_html(
                    active_pdf,
                    start_page=s_pg,
                    end_page=e_pg,
                    paper_style_key=paper_style,
                    zoom_pct=zoom_pct,
                    dpi=dpi_val,
                    height_px=760,
                )
                components.html(book_html, height=770, scrolling=False)
            elif view_mode == "spread":
                spread_html = build_open_spread_html(
                    active_pdf,
                    left_page=cur_page,
                    paper_style_key=paper_style,
                    dpi=145,
                    height_px=590,
                )
                components.html(spread_html, height=600, scrolling=True)
            elif view_mode == "single":
                single_html = build_printed_scroll_html(
                    active_pdf,
                    start_page=cur_page,
                    end_page=cur_page,
                    paper_style_key=paper_style,
                    zoom_pct=zoom_pct,
                    dpi=170,
                    height_px=740,
                )
                components.html(single_html, height=750, scrolling=False)
            else:
                text_html = build_literary_text_html(
                    active_pdf,
                    page_num=cur_page,
                    paper_style_key=paper_style,
                    font_size_px=font_px,
                    line_height=1.82,
                    height_px=680,
                )
                components.html(text_html, height=690, scrolling=False)

            # ---- Companion Tools Row (Search, TOC, Bookmarks, Margin Notes) ----
            st.markdown("---")
            ct1, ct2, ct3 = st.columns([1.15, 1.15, 1.5])
            with ct1:
                st.markdown("**🔍 Search Inside This Book**")
                pq = st.text_input("Find word or quote", placeholder="Search text across every page...", label_visibility="collapsed", key=f"pdf_q_{active_pdf_id}")
                if pq.strip():
                    hits = search_pdf_text(active_pdf["file_path"], pq.strip(), max_hits=10)
                    if hits:
                        for h in hits:
                            if st.button(f"p. {h['page']} — {h['snippet'][:42]}…", key=f"pdf_hit_{active_pdf_id}_{h['page']}", use_container_width=True):
                                st.session_state[pg_state_key] = h["page"]
                                db.update_pdf_progress(active_pdf_id, h["page"])
                                st.rerun()
                    else:
                        st.caption("No matches found (scanned PDFs without OCR won't have searchable text).")

                toc = get_pdf_toc(active_pdf["file_path"])
                if toc:
                    st.markdown("**📑 Chapters**")
                    for idx_t, (lvl, ttitle, tpg) in enumerate(toc[:12]):
                        indent = "· " * max(0, lvl - 1)
                        if st.button(f"{indent}{ttitle[:30]} (p.{tpg})", key=f"toc_{active_pdf_id}_{idx_t}", use_container_width=True):
                            st.session_state[pg_state_key] = min(total_pages, tpg)
                            db.update_pdf_progress(active_pdf_id, min(total_pages, tpg))
                            st.rerun()

            with ct2:
                st.markdown(f"**🔖 Bookmarks ({len(bookmarks)})**")
                if bookmarks:
                    for bpg in bookmarks:
                        bc1, bc2 = st.columns([3, 1])
                        with bc1:
                            if st.button(f"Open Page {bpg}", key=f"bm_go_{active_pdf_id}_{bpg}", use_container_width=True):
                                st.session_state[pg_state_key] = bpg
                                db.update_pdf_progress(active_pdf_id, bpg)
                                st.rerun()
                        with bc2:
                            if st.button("✖", key=f"bm_rm_{active_pdf_id}_{bpg}", use_container_width=True):
                                db.toggle_pdf_bookmark(active_pdf_id, bpg)
                                st.rerun()
                else:
                    st.caption("Click **🔖 Bookmark** above to save pages you want to revisit.")

            with ct3:
                st.markdown(f"**📝 Margin Notes & Quotes ({len(notes)})**")
                new_note_txt = st.text_area(
                    f"Add note for Page {cur_page}",
                    placeholder=f"Save a favorite quote or thought from page {cur_page}...",
                    height=80,
                    key=f"pdf_note_in_{active_pdf_id}",
                )
                if st.button("Save Note to Page", key=f"pdf_note_sv_{active_pdf_id}") and new_note_txt.strip():
                    db.add_pdf_note(active_pdf_id, cur_page, new_note_txt)
                    st.toast(f"Saved note on page {cur_page}!", icon="📝")
                    st.rerun()

                for note in notes[:6]:
                    with st.container(border=True):
                        nc_a, nc_b = st.columns([4, 1])
                        with nc_a:
                            st.caption(f"**Page {note['page']}** · {str(note.get('created_at',''))[:10]}")
                            st.write(note["text"])
                        with nc_b:
                            if st.button("Go", key=f"n_go_{note['id']}", use_container_width=True):
                                st.session_state[pg_state_key] = int(note["page"])
                                db.update_pdf_progress(active_pdf_id, int(note["page"]))
                                st.rerun()
                            if st.button("Del", key=f"n_del_{note['id']}", use_container_width=True):
                                db.delete_pdf_note(active_pdf_id, note["id"])
                                st.rerun()

    # ==========================================================
    # TAB 4: Live Book Search (Real-Time Open Library)
    # ==========================================================
    with tab_search:
        st.markdown("#### 🔎 Search Millions of Real Published Books (Worldwide)")
        st.caption(
            "Every book you find here is fetched **live from Open Library** (Hindi, English, Bengali, Tamil, Marathi, Urdu, "
            "Japanese, French, Spanish & more) and **automatically saved** into your real-time SQLite database."
        )

        sc1, sc2, sc3, sc4 = st.columns([3.5, 1.5, 1.3, 1.1])
        with sc1:
            live_query = st.text_input(
                "Search title, author, subject, or ISBN",
                placeholder="e.g. Godan, गुनाहों का देवता, Atomic Habits, Murakami, Premchand, Harry Potter...",
                label_visibility="collapsed",
                key="live_search_input",
            )
        with sc2:
            search_lang_opts = [("all", "All Languages")] + MAJOR_LANGUAGES
            search_lang = st.selectbox(
                "Language",
                options=[c for c, _ in search_lang_opts],
                format_func=lambda c: dict(search_lang_opts).get(c, c),
                label_visibility="collapsed",
                key="live_search_lang",
            )
        with sc3:
            search_sort = st.selectbox(
                "Sort by",
                options=["relevance", "rating", "editions", "new"],
                format_func=lambda s: {
                    "relevance": "Relevance",
                    "rating": "Top Rated",
                    "editions": "Most Popular",
                    "new": "Newest",
                }[s],
                label_visibility="collapsed",
                key="live_search_sort",
            )
        with sc4:
            do_live_search = st.button("Search Live", type="primary", use_container_width=True)

        if do_live_search and live_query.strip():
            with st.spinner("Searching Open Library in real time..."):
                results, newly_added = api.search_and_store(
                    db=db,
                    query=live_query.strip(),
                    language_code=None if search_lang == "all" else search_lang,
                    sort=None if search_sort == "relevance" else search_sort,
                    limit=20,
                )
                st.session_state["live_search_results"] = results
                st.session_state["live_search_added"] = newly_added
                st.session_state["live_search_term"] = live_query.strip()
                if newly_added > 0:
                    st.rerun()
        elif do_live_search and not live_query.strip():
            st.warning("Please enter a book title, author name, or topic to search.")

        live_results = st.session_state.get("live_search_results", [])
        if live_results:
            added_n = int(st.session_state.get("live_search_added") or 0)
            term = st.session_state.get("live_search_term", "")
            st.success(
                f"Found **{len(live_results)}** real published books for “{term}” — "
                f"**{added_n}** newly added to your local SQLite catalog."
            )
            for idx, book in enumerate(live_results, 1):
                render_book_with_actions(book, db, user_id, read_ids, key_prefix="live", rank=idx, show_match=False)
        elif st.session_state.get("live_search_term"):
            st.info("No books returned for that query. Try a different spelling or switch language to 'All Languages'.")

    # ==========================================================
    # TAB 3: My Recent Reads & Taste Profile
    # ==========================================================
    with tab_reads:
        st.markdown("#### 📖 Your Reading History & Taste Profile")
        taste = recommender.compute_taste_profile(recent_reads)

        if recent_reads:
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            pc1, pc2, pc3, pc4 = st.columns(4)
            pc1.metric("Books Read", taste["total_read"])
            pc2.metric("Avg Personal Rating", f"{taste['avg_user_rating']:.2f}★" if taste["avg_user_rating"] else "—")
            pc3.metric("Top Language", taste["top_languages"][0][0] if taste["top_languages"] else "—")
            pc4.metric("Preferred Era", f"~{taste['avg_year']}" if taste["avg_year"] else "—")

            detail_cols = st.columns(3)
            with detail_cols[0]:
                st.markdown("**Favorite Languages**")
                if taste["top_languages"]:
                    st.write(" • ".join(f"{name}" for name, _ in taste["top_languages"][:4]))
                else:
                    st.caption("Rate books 3★+ to build profile")
            with detail_cols[1]:
                st.markdown("**Favorite Genres**")
                if taste["top_genres"]:
                    st.write(" • ".join(f"{g}" for g, _ in taste["top_genres"][:4]))
                else:
                    st.caption("—")
            with detail_cols[2]:
                st.markdown("**Favorite Authors**")
                if taste["top_authors"]:
                    st.write(" • ".join(f"{a}" for a, _ in taste["top_authors"][:4]))
                else:
                    st.caption("—")
            st.markdown("</div>", unsafe_allow_html=True)

        # Quick Add Recent Read directly inside this tab
        with st.expander("➕ Quick Add a Book You Recently Read (Live Search)", expanded=not bool(recent_reads)):
            qa1, qa2, qa3 = st.columns([3.5, 1.5, 1.1])
            with qa1:
                qa_query = st.text_input("Book title or author", placeholder="e.g. Gunahon Ka Devta, Dune, गोदान, The Alchemist", label_visibility="collapsed", key="qa_query")
            with qa2:
                qa_lang = st.selectbox(
                    "Language",
                    options=["all"] + [c for c, _ in MAJOR_LANGUAGES],
                    format_func=lambda c: "All Languages" if c == "all" else dict(MAJOR_LANGUAGES).get(c, c),
                    label_visibility="collapsed",
                    key="qa_lang",
                )
            with qa3:
                qa_btn = st.button("Find Book", use_container_width=True, key="qa_find_btn")

            if qa_btn and qa_query.strip():
                with st.spinner("Searching real published books..."):
                    # Combine local hits + live API
                    found_live, _ = api.search_and_store(
                        db=db,
                        query=qa_query.strip(),
                        language_code=None if qa_lang == "all" else qa_lang,
                        limit=8,
                    )
                    st.session_state["qa_results"] = found_live

            for b in st.session_state.get("qa_results", [])[:6]:
                c_info, c_rate, c_add = st.columns([3.8, 1.4, 1.1])
                with c_info:
                    yr = f" ({b['publication_year']})" if b.get("publication_year") else ""
                    st.markdown(f"**{b['title']}**{yr} — *{b['author']}*  `{b['language_name']}`")
                with c_rate:
                    rval = st.selectbox("Rating", [5.0, 4.5, 4.0, 3.5, 3.0, 2.0, 1.0], index=1, key=f"qa_r_{b['book_id']}", label_visibility="collapsed")
                with c_add:
                    if st.button("Add", key=f"qa_add_{b['book_id']}", use_container_width=True, disabled=b["book_id"] in read_ids):
                        db.upsert_book(b)
                        db.add_recent_read(b["book_id"], user_id=user_id, user_rating=rval)
                        st.toast(f"Added “{b['title']}” to Recent Reads!", icon="✅")
                        st.rerun()

        if recent_reads:
            st.markdown("---")
            read_filter_lang = st.selectbox(
                "Filter reading history by language",
                ["all"] + sorted({r.get("language_code", "und") for r in recent_reads}),
                format_func=lambda c: "All Languages" if c == "all" else LANGUAGE_LABELS.get(c, c.upper()),
            )
            shown_reads = [
                r for r in recent_reads if read_filter_lang == "all" or r.get("language_code") == read_filter_lang
            ]
            for r in shown_reads:
                st.markdown(_render_book_card_html(r, show_match=False), unsafe_allow_html=True)
                ec1, ec2, ec3, ec4 = st.columns([1.4, 2.3, 1.0, 1.0])
                current_rating = float(r["user_rating"]) if r.get("user_rating") is not None else 4.0
                with ec1:
                    new_r = st.slider("Rating", 1.0, 5.0, current_rating, 0.5, key=f"edit_r_{r['book_id']}")
                with ec2:
                    new_note = st.text_input("Notes", value=str(r.get("notes") or ""), key=f"edit_n_{r['book_id']}", placeholder="Your thoughts...")
                with ec3:
                    st.write("")
                    if st.button("Update", key=f"upd_r_{r['book_id']}", use_container_width=True):
                        db.update_recent_read(r["book_id"], user_id=user_id, user_rating=new_r, notes=new_note)
                        st.toast("Updated rating & notes!", icon="💾")
                        st.rerun()
                with ec4:
                    st.write("")
                    if st.button("Remove", key=f"del_r_{r['book_id']}", use_container_width=True):
                        db.remove_recent_read(r["book_id"], user_id=user_id)
                        st.toast(f"Removed “{r['title']}”", icon="🗑️")
                        st.rerun()
                st.caption(f"Logged on: {str(r.get('read_at') or '')[:10]}")
        else:
            st.info("Your Recent Reads list is empty. Add any Hindi, English, or global book above to unlock hyper-personalized recommendations!")

    # ==========================================================
    # TAB 4: Real-Time Catalog Insights & Sync
    # ==========================================================
    with tab_catalog:
        st.markdown("#### 📊 Live Database Overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Published Books", f"{stats['total_books']:,}")
        m2.metric("Unique Authors", f"{stats['total_authors']:,}")
        m3.metric("Languages Covered", len(stats["languages"]))
        m4.metric("Avg Published Rating", f"{stats['avg_rating']:.2f}★" if stats["avg_rating"] else "—")

        if stats["last_sync"]:
            st.caption(f"Last live sync with Open Library: `{stats['last_sync']}` (UTC)")

        chart_c1, chart_c2 = st.columns(2)
        with chart_c1:
            st.markdown("**Languages in Database**")
            if stats["languages"]:
                lang_df = pd.DataFrame(stats["languages"]).head(12)
                st.bar_chart(lang_df.set_index("language_name")["count"])
        with chart_c2:
            st.markdown("**Genres in Database**")
            if stats["genres"]:
                genre_df = pd.DataFrame(stats["genres"]).head(12)
                st.bar_chart(genre_df.set_index("genre")["count"])

        if stats["decades"]:
            st.markdown("**Published Books by Decade**")
            dec_df = pd.DataFrame(stats["decades"])
            dec_df["decade"] = dec_df["decade"].astype(str) + "s"
            st.line_chart(dec_df.set_index("decade")["count"])

        st.markdown("---")
        st.markdown("#### 🔄 Sync More Published Books Live from Open Library")
        sy1, sy2, sy3, sy4 = st.columns([3, 1.5, 1, 1.2])
        with sy1:
            sync_topic = st.text_input("Topic, author, or subject", value="Hindi classic novels", key="sync_topic")
        with sy2:
            sync_lang = st.selectbox(
                "Language",
                options=["all"] + [c for c, _ in MAJOR_LANGUAGES],
                index=1,
                format_func=lambda c: "All Languages" if c == "all" else dict(MAJOR_LANGUAGES).get(c, c),
                key="sync_lang",
            )
        with sy3:
            sync_limit = st.number_input("Count", min_value=5, max_value=50, value=20, step=5)
        with sy4:
            st.write("")
            st.write("")
            sync_btn = st.button("Sync Now", type="primary", use_container_width=True)

        if sync_btn and sync_topic.strip():
            with st.spinner("Fetching real published books from Open Library..."):
                fetched, added = api.search_and_store(
                    db=db,
                    query=sync_topic.strip(),
                    language_code=None if sync_lang == "all" else sync_lang,
                    limit=int(sync_limit),
                )
            st.success(f"Synced **{len(fetched)}** books (**+{added}** new unique books added to SQLite DB)!")
            st.rerun()

        if st.button("🌱 Run Full Multilingual Refresh Seed (Hindi, English & Global)"):
            with st.status("Refreshing multilingual book catalog...", expanded=True) as status:
                prog = st.progress(0.0)
                lbl = st.empty()

                def cb(idx: int, total: int, q: str, lg: str, add: int) -> None:
                    prog.progress(idx / total)
                    lbl.write(f"`{lg}` • {q} (+{add} new)")

                summary = seed_real_books(db, api=api, progress_callback=cb)
                status.update(
                    label=f"Added {summary['total_added']} new books! Total catalog: {summary['catalog_size']:,}",
                    state="complete",
                    expanded=False,
                )
            st.rerun()

        syncs = db.get_recent_syncs(limit=12)
        if syncs:
            st.markdown("**Recent Real-Time Sync Activity**")
            st.dataframe(
                pd.DataFrame(syncs)[["synced_at", "language_code", "query", "books_added", "source"]],
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
