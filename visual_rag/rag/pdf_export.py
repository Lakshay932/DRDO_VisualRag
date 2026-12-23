"""Export a set of search results as two separate PDFs: a candidate paper (questions
only) and an answer key (correct letters only). Rendering approach (Pillow, page-as-
image, system Arial) matches the sibling Geometry pipeline project's build_pdf.py.
"""
import io
import os

from PIL import Image, ImageDraw, ImageFont

PAGE_W, PAGE_H = 1000, 1300
MARGIN = 60
OPTION_CELL = 200
OPTION_GAP = 50
ANSWER_KEY_COLUMNS = 5
ANSWER_KEY_ROWS_PER_COLUMN = 40

_FONT_DIR = "/System/Library/Fonts/Supplemental"

FAMILY_PROMPT = {
    "fold_punch": "The sheet is folded along the dotted lines as shown and punched. How does it look when unfolded?",
    "mirror_water": "Which option shows the correct reflection?",
    "rotation_series": "Which option correctly continues the rotation sequence?",
}


def _load_font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = os.path.join(_FONT_DIR, name)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _wrap_text(draw, text, font, max_width):
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_question_page(index, total, result, images_root):
    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)
    title_font = _load_font(28, bold=True)
    body_font = _load_font(18)
    label_font = _load_font(20, bold=True)

    y = MARGIN
    draw.text((MARGIN, y), f"Question {index} of {total}", font=title_font, fill="black")
    y += 42

    prompt = FAMILY_PROMPT.get(result["family"], "Which option is correct?")
    for line in _wrap_text(draw, prompt, body_font, PAGE_W - 2 * MARGIN):
        draw.text((MARGIN, y), line, font=body_font, fill="black")
        y += 24
    y += 16

    q_img = Image.open(os.path.join(images_root, result["image_dir"], "question.png")).convert("RGB")
    max_w = PAGE_W - 2 * MARGIN
    scale = min(max_w / q_img.width, 1.0)
    if scale < 1.0:
        q_img = q_img.resize((int(q_img.width * scale), int(q_img.height * scale)))
    page.paste(q_img, (MARGIN, y))
    y += q_img.height + 34

    positions = [("A", 0, 0), ("B", 1, 0), ("C", 0, 1), ("D", 1, 1)]
    for letter, col, row in positions:
        opt_img = Image.open(os.path.join(images_root, result["image_dir"], f"{letter}.png")).convert("RGB")
        x = MARGIN + col * (OPTION_CELL + OPTION_GAP)
        cell_y = y + row * (OPTION_CELL + OPTION_GAP)
        draw.text((x, cell_y), f"{letter}.", font=label_font, fill="black")
        page.paste(opt_img.resize((OPTION_CELL, OPTION_CELL)), (x, cell_y + 28))

    draw.text((PAGE_W - MARGIN - 40, PAGE_H - 40), f"#{index}", font=body_font, fill="gray")
    return page


def render_answer_key_pages(results):
    entries = [(i + 1, r["family"], r["sub_type"], r["correct_option"]) for i, r in enumerate(results)]
    cols, rows_per_col = ANSWER_KEY_COLUMNS, ANSWER_KEY_ROWS_PER_COLUMN
    per_page = cols * rows_per_col

    title_font = _load_font(26, bold=True)
    body_font = _load_font(14)
    col_width = (PAGE_W - 2 * MARGIN) // cols

    pages = []
    for start in range(0, len(entries), per_page):
        chunk = entries[start:start + per_page]
        page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        draw = ImageDraw.Draw(page)
        draw.text((MARGIN, MARGIN), "Answer Key", font=title_font, fill="black")
        for idx, (qnum, family, sub_type, letter) in enumerate(chunk):
            col = idx // rows_per_col
            row = idx % rows_per_col
            x = MARGIN + col * col_width
            yy = MARGIN + 60 + row * 26
            draw.text((x, yy), f"{qnum}: {letter}  ({family}/{sub_type})", font=body_font, fill="black")
        pages.append(page)
    return pages


def _pages_to_pdf_bytes(pages):
    buf = io.BytesIO()
    first, rest = pages[0], pages[1:]
    first.save(buf, format="PDF", save_all=True, append_images=rest)
    return buf.getvalue()


def build_candidate_paper(results, images_root):
    """results: list of search()-shaped dicts, in display order. Returns PDF bytes."""
    total = len(results)
    pages = [render_question_page(i + 1, total, r, images_root) for i, r in enumerate(results)]
    return _pages_to_pdf_bytes(pages)


def build_answer_key(results):
    pages = render_answer_key_pages(results)
    return _pages_to_pdf_bytes(pages)
