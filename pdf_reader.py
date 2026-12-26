"""Printed-book PDF library & reader engine powered by PyMuPDF (supports English, Hindi & scanned PDFs)."""

from __future__ import annotations

import base64
import hashlib
import html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from book_database import BookDatabase

PDF_STORAGE_DIR = Path(__file__).resolve().parent / "personal_pdfs"

PAPER_STYLES: Dict[str, Dict[str, str]] = {
    "fable_pearl": {
        "label": "Fable Pearl Paper",
        "desk_bg": "#ECE6DC",
        "paper_bg": "#FCFAF6",
        "paper_border": "#DDD5C9",
        "text_color": "#292229",
        "muted_color": "#746E72",
        "accent": "#4D0C98",
        "img_filter": "sepia(0.05) contrast(0.99) brightness(0.99)",
        "gutter": "linear-gradient(90deg, rgba(41,34,41,0.0) 0%, rgba(41,34,41,0.06) 44%, rgba(41,34,41,0.19) 50%, rgba(41,34,41,0.06) 56%, rgba(41,34,41,0.0) 100%)",
    },
    "ink_sage": {
        "label": "Ink & Sage Paper",
        "desk_bg": "#E6E9E0",
        "paper_bg": "#FBFBF7",
        "paper_border": "#CDD4C7",
        "text_color": "#1F2421",
        "muted_color": "#5B655E",
        "accent": "#2F5D50",
        "img_filter": "sepia(0.06) contrast(0.98) brightness(0.99)",
        "gutter": "linear-gradient(90deg, rgba(31,36,33,0.0) 0%, rgba(31,36,33,0.06) 44%, rgba(31,36,33,0.18) 50%, rgba(31,36,33,0.06) 56%, rgba(31,36,33,0.0) 100%)",
    },
    "warm_cream": {
        "label": "Warm Bookshop Cream",
        "desk_bg": "#E8E1D3",
        "paper_bg": "#FCF7EC",
        "paper_border": "#DDD2BC",
        "text_color": "#2A231C",
        "muted_color": "#6B5E4F",
        "accent": "#7C2D12",
        "img_filter": "sepia(0.14) contrast(0.97) brightness(0.98)",
        "gutter": "linear-gradient(90deg, rgba(42,35,28,0.0) 0%, rgba(42,35,28,0.06) 44%, rgba(42,35,28,0.20) 50%, rgba(42,35,28,0.06) 56%, rgba(42,35,28,0.0) 100%)",
    },
    "sepia": {
        "label": "Aged Sepia Folio",
        "desk_bg": "#DCD0B8",
        "paper_bg": "#F2E6CD",
        "paper_border": "#CBB996",
        "text_color": "#33261A",
        "muted_color": "#6E5A44",
        "accent": "#6B4423",
        "img_filter": "sepia(0.28) contrast(0.96) brightness(0.95)",
        "gutter": "linear-gradient(90deg, rgba(51,38,26,0.0) 0%, rgba(51,38,26,0.08) 44%, rgba(51,38,26,0.24) 50%, rgba(51,38,26,0.08) 56%, rgba(51,38,26,0.0) 100%)",
    },
    "night": {
        "label": "Night Lamp (Graphite)",
        "desk_bg": "#151116",
        "paper_bg": "#211B24",
        "paper_border": "#3A303E",
        "text_color": "#F3EEF5",
        "muted_color": "#B3A7B8",
        "accent": "#CCA7F7",
        "img_filter": "invert(0.90) hue-rotate(180deg) brightness(0.94) contrast(0.95)",
        "gutter": "linear-gradient(90deg, rgba(0,0,0,0.0) 0%, rgba(0,0,0,0.25) 44%, rgba(0,0,0,0.62) 50%, rgba(0,0,0,0.25) 56%, rgba(0,0,0,0.0) 100%)",
    },
}


def ensure_pdf_dir() -> Path:
    PDF_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return PDF_STORAGE_DIR


def format_file_size(num_bytes: int) -> str:
    n = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def _detect_doc_language(sample_text: str) -> str:
    if re.search(r"[\u0900-\u097F]", sample_text):
        return "hin"
    if re.search(r"[\u0980-\u09FF]", sample_text):
        return "ben"
    if re.search(r"[\u0B80-\u0BFF]", sample_text):
        return "tam"
    if re.search(r"[\u0600-\u06FF]", sample_text):
        return "urd"
    return "eng"


def import_pdf_bytes(
    db: BookDatabase,
    file_bytes: bytes,
    original_filename: str,
    user_id: str = "default",
    custom_title: str = "",
    custom_author: str = "",
    custom_language: str = "",
) -> Dict[str, Any]:
    """Validate, persist, inspect, and register an uploaded PDF book in SQLite."""
    if not file_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    pdf_id = f"pdf:{user_id}:{digest}"
    target_dir = ensure_pdf_dir()
    safe_name = f"{digest}.pdf"
    file_path = target_dir / safe_name

    # Open first to validate PDF & inspect metadata before saving permanently
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    try:
        total_pages = max(1, len(doc))
        meta = doc.metadata or {}
        raw_title = str(meta.get("title") or "").strip()
        raw_author = str(meta.get("author") or "").strip()
        sample_text = ""
        for pno in range(min(3, total_pages)):
            sample_text += doc[pno].get_text("text")[:800]
    finally:
        doc.close()

    file_path.write_bytes(file_bytes)

    fallback_title = Path(original_filename).stem.replace("_", " ").replace("-", " ").strip()
    title = custom_title.strip() or (raw_title if len(raw_title) >= 2 else fallback_title) or "Untitled Book"
    author = custom_author.strip() or raw_author or "Personal Library"
    lang_code = custom_language.strip() or _detect_doc_language(sample_text)

    db.add_pdf_book(
        pdf_id=pdf_id,
        title=title,
        author=author,
        language_code=lang_code,
        file_path=str(file_path),
        file_size=len(file_bytes),
        total_pages=total_pages,
        user_id=user_id,
    )
    record = db.get_pdf_book(pdf_id)
    assert record is not None
    return record


def get_pdf_toc(file_path: str | Path) -> List[Tuple[int, str, int]]:
    """Return embedded Table of Contents entries as (level, title, 1-indexed page)."""
    path = Path(file_path)
    if not path.exists():
        return []
    try:
        doc = pymupdf.open(str(path))
        try:
            toc = doc.get_toc() or []
            return [(int(lvl), str(t).strip(), max(1, int(pg))) for lvl, t, pg in toc if str(t).strip()]
        finally:
            doc.close()
    except Exception:
        return []


def render_page_image_b64(file_path: str | Path, page_num: int, dpi: int = 140) -> str:
    """Render a 1-indexed PDF page to a crisp JPEG base64 data URI."""
    path = Path(file_path)
    if not path.exists():
        return ""
    clamped_dpi = max(72, min(220, int(dpi)))
    doc = pymupdf.open(str(path))
    try:
        idx = max(0, min(len(doc) - 1, int(page_num) - 1))
        page = doc[idx]
        zoom = clamped_dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        img_bytes = pix.tobytes("jpeg", jpg_quality=86)
        encoded = base64.b64encode(img_bytes).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    finally:
        doc.close()


def extract_page_text(file_path: str | Path, page_num: int) -> str:
    """Extract clean readable text from a 1-indexed PDF page."""
    path = Path(file_path)
    if not path.exists():
        return ""
    doc = pymupdf.open(str(path))
    try:
        idx = max(0, min(len(doc) - 1, int(page_num) - 1))
        return doc[idx].get_text("text").strip()
    finally:
        doc.close()


def search_pdf_text(file_path: str | Path, query: str, max_hits: int = 25) -> List[Dict[str, Any]]:
    """Search across all pages of a PDF and return page numbers + context snippets."""
    q = (query or "").strip()
    path = Path(file_path)
    if not q or not path.exists():
        return []
    hits: List[Dict[str, Any]] = []
    q_low = q.lower()
    doc = pymupdf.open(str(path))
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pos = text.lower().find(q_low)
            if pos != -1:
                start = max(0, pos - 65)
                end = min(len(text), pos + len(q) + 95)
                snippet = " ".join(text[start:end].split())
                if start > 0:
                    snippet = "…" + snippet
                if end < len(text):
                    snippet = snippet + "…"
                hits.append({"page": i, "snippet": snippet})
                if len(hits) >= max_hits:
                    break
    finally:
        doc.close()
    return hits


def extract_page_blocks(file_path: str | Path, page_num: int) -> List[str]:
    """Extract layout-aware text blocks (preserving headings vs paragraphs) from a 1-indexed PDF page."""
    path = Path(file_path)
    if not path.exists():
        return []
    doc = pymupdf.open(str(path))
    try:
        idx = max(0, min(len(doc) - 1, int(page_num) - 1))
        page = doc[idx]
        blocks = page.get_text("blocks") or []
        blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
        cleaned: List[str] = []
        for b in blocks:
            if len(b) < 5 or (len(b) >= 7 and b[6] != 0):
                continue
            txt = str(b[4] or "").strip()
            if not txt:
                continue
            # Skip standalone page numbers at footer
            if re.fullmatch(r"[\-\u2013\u2014\s]*\d+[\-\u2013\u2014\s]*", txt):
                continue
            flat = " ".join(ln.strip() for ln in txt.splitlines() if ln.strip())
            starts_lower = bool(flat) and flat[0].islower()
            is_heading_like = (
                not starts_lower
                and len(flat) <= 55
                and not flat.endswith((".", "!", "?", "।", "”", '"', ",", ";", ":"))
                and len(cleaned) < 2
            )
            prev_is_heading = (
                len(cleaned) <= 2
                and bool(cleaned)
                and len(cleaned[-1]) <= 55
                and not cleaned[-1].endswith((".", "!", "?", "।", "”", '"'))
            )
            # Merge continuation prose blocks emitted per-line by PyMuPDF into real paragraphs
            if cleaned and not is_heading_like and not prev_is_heading and (starts_lower or not cleaned[-1].endswith((".", "!", "?", "।", "”", '"'))):
                cleaned[-1] = cleaned[-1] + " " + flat
            else:
                cleaned.append(flat)
        return cleaned
    finally:
        doc.close()


def _format_literary_paragraphs(blocks_or_text: List[str] | str) -> str:
    """Convert extracted PDF text blocks into nicely typeset HTML paragraphs with drop cap."""
    if isinstance(blocks_or_text, str):
        raw_blocks = re.split(r"\n\s*\n+", blocks_or_text.strip()) if blocks_or_text.strip() else []
    else:
        raw_blocks = list(blocks_or_text)

    if not raw_blocks:
        return (
            '<p style="font-style:italic;opacity:0.75;text-align:center;margin-top:4rem;">'
            "No selectable text on this page (it may be an illustration or scanned image). "
            "Switch to <strong>Single Page</strong> or <strong>Scroll Book</strong> mode to read it directly."
            "</p>"
        )

    html_parts: List[str] = []
    drop_cap_used = False

    for block in raw_blocks:
        lines = [ln.strip() for ln in str(block).splitlines() if ln.strip()]
        if not lines:
            continue
        para = " ".join(lines)
        para = re.sub(r"(\w)-\s+(\w)", r"\1\2", para)
        if re.fullmatch(r"[\-\u2013\u2014\s]*\d+[\-\u2013\u2014\s]*", para):
            continue
        escaped = html.escape(para)

        # Eyebrow chapter label (e.g. "CHAPTER I", "AFTERWORD")
        if len(para) <= 28 and (para.isupper() or re.match(r"^(chapter|part|prologue|epilogue|afterword)\b", para, re.I)):
            html_parts.append(f'<div class="lit-eyebrow">{escaped}</div>')
            continue

        # Short title-like line rendered as centered serif heading
        if len(para) <= 60 and not para.endswith((".", "!", "?", "।", "”", '"')) and len(html_parts) < 4:
            html_parts.append(f'<h2 class="lit-heading">{escaped}</h2>')
            continue

        if not drop_cap_used and len(para) >= 40 and para[0].isalpha() and ord(para[0]) < 128:
            first_ch = html.escape(para[0])
            rest = html.escape(para[1:])
            html_parts.append(f'<p class="lit-p"><span class="drop-cap">{first_ch}</span>{rest}</p>')
            drop_cap_used = True
        else:
            html_parts.append(f'<p class="lit-p">{escaped}</p>')

    return "\n".join(html_parts)


def build_printed_scroll_html(
    book: Dict[str, Any],
    start_page: int,
    end_page: int,
    paper_style_key: str = "fable_pearl",
    zoom_pct: int = 100,
    dpi: int = 140,
    height_px: int = 760,
) -> str:
    """Build a smooth, tactile scrollable stack of printed book pages with pan/zoom."""
    style = PAPER_STYLES.get(paper_style_key, PAPER_STYLES["fable_pearl"])
    title = html.escape(str(book.get("title") or "Untitled Book"))
    author = html.escape(str(book.get("author") or ""))
    total = int(book.get("total_pages") or 1)
    file_path = book["file_path"]
    width_px = int(round(680 * (max(65, min(175, zoom_pct)) / 100.0)))

    pages_html: List[str] = []
    for pno in range(start_page, end_page + 1):
        img_src = render_page_image_b64(file_path, pno, dpi=dpi)
        if not img_src:
            continue
        is_even = pno % 2 == 0
        running = author if is_even and author else title
        pages_html.append(
            f"""
            <article class="sheet" id="page-{pno}" style="width:{width_px}px;">
              <div class="sheet-header">
                <span class="running-text">{running}</span>
                <span class="page-pill">Page {pno}</span>
              </div>
              <div class="sheet-frame">
                <img src="{img_src}" alt="Page {pno}" loading="lazy" />
              </div>
              <div class="sheet-footer">— {pno} of {total} —</div>
            </article>
            """
        )

    body_content = "\n".join(pages_html) or '<div class="empty">Unable to render pages.</div>'
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Playfair+Display:ital,wght@0,500;0,600;1,400&display=swap');
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: {style['desk_bg']};
    font-family: 'Inter', sans-serif;
    color: {style['text_color']};
    height: 100%;
  }}
  .toolbar-mini {{
    position: sticky; top: 0; z-index: 20;
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 16px;
    background: {style['paper_bg']};
    border-bottom: 1px solid {style['paper_border']};
    font-size: 12px; color: {style['muted_color']};
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
  }}
  .jump-btns {{ display: flex; gap: 6px; align-items: center; }}
  .jump-btn {{
    background: transparent; border: 1px solid {style['paper_border']};
    color: {style['text_color']}; border-radius: 6px;
    padding: 3px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .jump-btn:hover {{ border-color: {style['accent']}; color: {style['accent']}; }}
  .desk {{
    height: {height_px - 42}px;
    overflow: auto;
    padding: 26px 18px 48px 18px;
    scroll-behavior: smooth;
    cursor: grab;
  }}
  .desk.grabbing {{ cursor: grabbing; user-select: none; }}
  .stack {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 28px;
    min-width: max-content;
    margin: 0 auto;
  }}
  .sheet {{
    background: {style['paper_bg']};
    border: 1px solid {style['paper_border']};
    border-radius: 4px 10px 10px 4px;
    padding: 16px 20px 14px 24px;
    position: relative;
    box-shadow:
      -6px 0 0 rgba(77, 12, 152, 0.08) inset,
      0 14px 28px -14px rgba(20, 24, 21, 0.28),
      0 3px 8px rgba(20, 24, 21, 0.10);
  }}
  .sheet::before {{
    content: "";
    position: absolute; left: 0; top: 0; bottom: 0; width: 10px;
    background: linear-gradient(90deg, rgba(0,0,0,0.08), rgba(0,0,0,0));
    border-radius: 4px 0 0 4px;
    pointer-events: none;
  }}
  .sheet-header {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 10px; padding-bottom: 6px;
    border-bottom: 1px solid {style['paper_border']};
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 12px; font-style: italic;
    color: {style['muted_color']};
  }}
  .page-pill {{
    font-family: 'Inter', sans-serif; font-style: normal; font-weight: 600;
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    border: 1px solid {style['paper_border']};
  }}
  .sheet-frame img {{
    width: 100%; height: auto; display: block;
    border-radius: 2px;
    filter: {style['img_filter']};
    pointer-events: none;
  }}
  .sheet-footer {{
    margin-top: 10px; text-align: center;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 12px; color: {style['muted_color']};
    letter-spacing: 0.06em;
  }}
</style>
</head>
<body>
  <div class="toolbar-mini">
    <span><strong>{title}</strong> &nbsp;•&nbsp; Printed pages {start_page}–{end_page} of {total} &nbsp;•&nbsp; Scroll or drag to move</span>
    <div class="jump-btns">
      <button class="jump-btn" onclick="jumpTop()">↑ Top</button>
      <button class="jump-btn" onclick="jumpBottom()">↓ End</button>
    </div>
  </div>
  <div class="desk" id="desk">
    <div class="stack">
      {body_content}
    </div>
  </div>
  <script>
    const desk = document.getElementById('desk');
    let isDown = false, startX = 0, startY = 0, sl = 0, st = 0;
    desk.addEventListener('mousedown', (e) => {{
      isDown = true; desk.classList.add('grabbing');
      startX = e.pageX - desk.offsetLeft; startY = e.pageY - desk.offsetTop;
      sl = desk.scrollLeft; st = desk.scrollTop;
    }});
    window.addEventListener('mouseup', () => {{ isDown = false; desk.classList.remove('grabbing'); }});
    desk.addEventListener('mousemove', (e) => {{
      if (!isDown) return;
      e.preventDefault();
      desk.scrollLeft = sl - ((e.pageX - desk.offsetLeft) - startX);
      desk.scrollTop = st - ((e.pageY - desk.offsetTop) - startY);
    }});
    function jumpTop() {{ desk.scrollTo({{ top: 0, behavior: 'smooth' }}); }}
    function jumpBottom() {{ desk.scrollTo({{ top: desk.scrollHeight, behavior: 'smooth' }}); }}
  </script>
</body>
</html>"""


def build_open_spread_html(
    book: Dict[str, Any],
    left_page: int,
    paper_style_key: str = "fable_pearl",
    dpi: int = 145,
    height_px: int = 690,
) -> str:
    """Build a realistic two-page open hardcover book spread with center spine shadow."""
    style = PAPER_STYLES.get(paper_style_key, PAPER_STYLES["fable_pearl"])
    title = html.escape(str(book.get("title") or "Untitled Book"))
    author = html.escape(str(book.get("author") or ""))
    total = int(book.get("total_pages") or 1)
    right_page = left_page + 1 if left_page + 1 <= total else None

    left_img = render_page_image_b64(book["file_path"], left_page, dpi=dpi)
    right_img = render_page_image_b64(book["file_path"], right_page, dpi=dpi) if right_page else ""

    right_html = (
        f'<div class="folio-head"><span>{title}</span><span>p. {right_page}</span></div>'
        f'<div class="img-wrap"><img src="{right_img}" alt="Page {right_page}" /></div>'
        f'<div class="folio-foot">— {right_page} —</div>'
        if right_page
        else '<div class="end-page">✦<br/><span>End of Book</span></div>'
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Playfair+Display:ital,wght@0,500;1,400&display=swap');
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: {style['desk_bg']}; height: 100%; overflow: auto; }}
  .desk {{
    min-height: {height_px - 8}px;
    display: flex; align-items: center; justify-content: center;
    padding: 20px 18px;
  }}
  .hardcover {{
    background: #292229;
    padding: 8px 10px 12px 10px;
    border-radius: 8px;
    box-shadow: 0 22px 42px -14px rgba(15, 20, 17, 0.45), 0 4px 12px rgba(0,0,0,0.22);
    max-width: 1080px; width: 100%;
  }}
  .spread {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    position: relative;
    background: {style['paper_bg']};
    border-radius: 3px;
    overflow: hidden;
  }}
  .spread::after {{
    content: "";
    position: absolute; top: 0; bottom: 0; left: 50%; transform: translateX(-50%);
    width: 48px;
    background: {style['gutter']};
    pointer-events: none;
  }}
  .page {{
    padding: 14px 20px 12px 20px;
    display: flex; flex-direction: column; justify-content: space-between;
    min-height: {height_px - 68}px;
    border-right: 1px solid rgba(0,0,0,0.06);
  }}
  .page-left {{ padding-right: 26px; }}
  .page-right {{ padding-left: 26px; border-right: none; }}
  .folio-head {{
    display: flex; justify-content: space-between;
    font-family: 'Playfair Display', Georgia, serif;
    font-style: italic; font-size: 11px; color: {style['muted_color']};
    padding-bottom: 6px; margin-bottom: 8px;
    border-bottom: 1px solid {style['paper_border']};
  }}
  .img-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; }}
  .img-wrap img {{
    max-width: 100%; max-height: {height_px - 140}px;
    object-fit: contain; display: block;
    filter: {style['img_filter']};
  }}
  .folio-foot {{
    text-align: center; margin-top: 8px;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 12px; color: {style['muted_color']};
  }}
  .end-page {{
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 20px; color: {style['muted_color']}; font-style: italic; gap: 8px;
  }}
  @media (max-width: 720px) {{
    .spread {{ grid-template-columns: 1fr; }}
    .spread::after {{ display: none; }}
    .page-left, .page-right {{ padding: 14px; border-bottom: 1px solid {style['paper_border']}; }}
  }}
</style>
</head>
<body>
  <div class="desk">
    <div class="hardcover">
      <div class="spread">
        <div class="page page-left">
          <div class="folio-head"><span>{author or title}</span><span>p. {left_page}</span></div>
          <div class="img-wrap"><img src="{left_img}" alt="Page {left_page}" /></div>
          <div class="folio-foot">— {left_page} —</div>
        </div>
        <div class="page page-right">
          {right_html}
        </div>
      </div>
    </div>
  </div>
</body>
</html>"""


def build_literary_text_html(
    book: Dict[str, Any],
    page_num: int,
    paper_style_key: str = "fable_pearl",
    font_size_px: int = 18,
    line_height: float = 1.8,
    height_px: int = 680,
) -> str:
    """Typeset extracted PDF text onto a calm, serif printed-book page with drop cap."""
    style = PAPER_STYLES.get(paper_style_key, PAPER_STYLES["fable_pearl"])
    title = html.escape(str(book.get("title") or "Untitled Book"))
    author = html.escape(str(book.get("author") or ""))
    total = int(book.get("total_pages") or 1)
    blocks = extract_page_blocks(book["file_path"], page_num)
    body_html = _format_literary_paragraphs(blocks)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Noto+Serif+Devanagari:wght@400;600&family=Playfair+Display:ital,wght@0,500;0,700;1,400&family=Source+Serif+4:ital,wght@0,400;0,600;1,400&display=swap');
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: {style['desk_bg']}; height: 100%; }}
  .desk {{
    height: {height_px - 6}px; overflow-y: auto;
    padding: 26px 18px 40px 18px;
    display: flex; justify-content: center; align-items: flex-start;
  }}
  .book-page {{
    background: {style['paper_bg']};
    border: 1px solid {style['paper_border']};
    border-radius: 6px;
    max-width: 720px; width: 100%;
    min-height: {height_px - 64}px;
    padding: 36px 52px 32px 52px;
    box-shadow: 0 18px 34px -18px rgba(20, 24, 21, 0.30), 0 3px 10px rgba(0,0,0,0.06);
    color: {style['text_color']};
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .running-head {{
    display: flex; justify-content: space-between;
    font-family: 'Playfair Display', Georgia, serif;
    font-style: italic; font-size: 12px; color: {style['muted_color']};
    border-bottom: 1px solid {style['paper_border']};
    padding-bottom: 8px; margin-bottom: 24px;
  }}
  .lit-content {{
    flex: 1;
    font-family: 'Source Serif 4', 'Noto Serif Devanagari', Georgia, serif;
    font-size: {font_size_px}px;
    line-height: {line_height};
    text-align: justify;
    hyphens: auto;
  }}
  .lit-eyebrow {{
    text-align: center;
    font-family: 'Inter', sans-serif;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: {style['accent']};
    margin: 0.25rem 0 0.35rem 0;
  }}
  .lit-heading {{
    font-family: 'Playfair Display', 'Noto Serif Devanagari', Georgia, serif;
    font-size: {font_size_px + 8}px;
    font-weight: 700;
    color: {style['text_color']};
    text-align: center;
    margin: 0 0 1.45rem 0;
    letter-spacing: -0.01em;
  }}
  .lit-p {{
    margin: 0 0 1.05em 0;
    text-indent: 1.4em;
  }}
  .lit-p:first-of-type {{ text-indent: 0; }}
  .drop-cap {{
    float: left;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 3.35em;
    line-height: 0.82;
    padding-right: 0.14em;
    padding-top: 0.06em;
    font-weight: 700;
    color: {style['accent']};
  }}
  .folio-foot {{
    text-align: center; margin-top: 28px;
    padding-top: 10px;
    border-top: 1px solid {style['paper_border']};
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 12px; color: {style['muted_color']};
  }}
  @media (max-width: 640px) {{
    .book-page {{ padding: 24px 22px; }}
  }}
</style>
</head>
<body>
  <div class="desk">
    <article class="book-page">
      <div>
        <div class="running-head">
          <span>{title}</span>
          <span>{author}</span>
        </div>
        <div class="lit-content">
          {body_html}
        </div>
      </div>
      <div class="folio-foot">— {page_num} of {total} —</div>
    </article>
  </div>
</body>
</html>"""


def ensure_sample_book_pdf(db: BookDatabase, user_id: str = "default") -> Optional[Dict[str, Any]]:
    """Create a tasteful 4-page printed sample book if the user's PDF library is empty."""
    existing = db.get_pdf_books(user_id=user_id)
    if existing:
        return existing[0]

    doc = pymupdf.open()
    chapters = [
        (
            "Chapter I",
            "The Quiet Room",
            (
                "Every personal library begins with a single book that stayed open on a desk longer than expected. "
                "Unlike noisy feeds or endless bestseller charts, a quiet shelf belongs solely to the reader who curated it. "
                "It remembers the rainy afternoon when a sentence stopped you mid-breath, and the late evening when a chapter "
                "felt softer than rain against the windowpane.\n\n"
                "To read slowly is to reclaim attention. When a book is laid out with generous margins, warm paper tones, "
                "and unhurried typography, the mind relaxes into the rhythm of the author's voice. Every page becomes a place "
                "you can step inside, pause, leave a margin note, and return to tomorrow evening."
            ),
        ),
        (
            "Chapter II",
            "Reading by Emotion",
            (
                "Most book apps ask for genres. Readers rarely feel in genres. Some nights ask for a story that breaks your "
                "heart gently so the world feels larger afterward. Other nights ask for the hush of a thriller that sends a chill "
                "down the spine, or the calm warmth of a small-town tale with a cup of tea nearby.\n\n"
                "Your personal reader brings together the books you already own and the emotions they carry. Track your exact "
                "page progress, bookmark turning points, and keep your favorite lines close beside the pages where you found them."
            ),
        ),
        (
            "Chapter III",
            "Between Languages",
            (
                "A shelf is richer when languages sit side by side. A Hindi classic like Premchand's Godan speaks naturally next "
                "to modern essays on habit building, Japanese cozy fiction, or timeless philosophy. Whether you import a Hindi novel, "
                "an English textbook, or a scanned family manuscript, every page here renders onto warm, restful book paper.\n\n"
                "Use the controls above this book to switch between Continuous Scroll, Open Two-Page Spread, Single Printed Page, "
                "and Reflowed Literary Text. Adjust your paper tone from Ink & Sage cream to Aged Sepia or Night Lamp mode."
            ),
        ),
        (
            "Afterword",
            "Your Own Library Starts Here",
            (
                "Upload any PDF using the Import panel above to place it permanently onto your private bookshelf. "
                "Your current page, bookmarks, reading notes, and full-text searches are saved locally in SQLite so you can "
                "always pick up exactly where you left off.\n\n"
                "Happy reading — may every page feel unhurried."
            ),
        ),
    ]

    for label, heading, body in chapters:
        page = doc.new_page(width=460, height=660)
        # Warm book page fill inside sample PDF
        page.draw_rect(page.rect, color=None, fill=(0.985, 0.985, 0.968))
        # Subtle editorial frame rule
        page.draw_line((54, 72), (406, 72), color=(0.18, 0.36, 0.31), width=0.8)
        page.draw_line((54, 598), (406, 598), color=(0.76, 0.79, 0.73), width=0.6)
        page.insert_text((54, 62), label.upper(), fontsize=9, fontname="helv", color=(0.18, 0.36, 0.31))
        page.insert_text((54, 118), heading, fontsize=22, fontname="tiro", color=(0.12, 0.14, 0.13))
        rect = pymupdf.Rect(54, 150, 406, 575)
        page.insert_textbox(rect, body, fontsize=12.5, fontname="tiro", color=(0.16, 0.18, 0.17), lineheight=1.65)
        page.insert_text((222, 620), f"{len(doc)}", fontsize=10, fontname="tiro", color=(0.40, 0.44, 0.40))

    pdf_bytes = doc.tobytes()
    doc.close()

    return import_pdf_bytes(
        db=db,
        file_bytes=pdf_bytes,
        original_filename="The_Quiet_Art_of_Reading.pdf",
        user_id=user_id,
        custom_title="The Quiet Art of Reading (Sample)",
        custom_author="BookWise Ink & Sage Edition",
        custom_language="eng",
    )
