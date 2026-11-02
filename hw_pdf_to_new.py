"""
Handwritten PDF -> clean text (.txt, Notepad-ready)   [Excel pipeline still available]

DEFAULT (what you want right now):
    PDF page -> image -> VLM transcription -> cleanup -> neat .txt per PDF

    python hw_pdf_to_new.py scans --out-dir out_fixed --debug dbg_fixed

Optional Excel pipeline (old behaviour), pick any non-text mode:
    python hw_pdf_to_new.py scans --mode cells --columns "Field,Value"

Requirements:
    pip install pymupdf opencv-python numpy pillow openpyxl
    (TrOCR engine only: pip install transformers torch)

Ollama must be running and the model(s) pulled, e.g.:
    ollama pull qwen2.5vl:7b        (vision model, used for the .txt output)
    ollama pull qwen2.5:7b          (only needed for the Excel extraction modes)
"""

import time
import argparse
import base64
import io
import json
import re
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import openpyxl
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from PIL import Image

try:
    import pymupdf  # new name
except ImportError:  # old PyMuPDF
    import fitz as pymupdf


# ============================================================
# PDF -> images
# ============================================================

def pdf_pages(path, dpi=220):
    doc = pymupdf.open(str(path))
    scale = dpi / 72.0
    mat = pymupdf.Matrix(scale, scale)

    pages = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8)

        if pix.n == 1:
            img = img.reshape(pix.height, pix.width)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif pix.n == 3:
            img = img.reshape(pix.height, pix.width, 3)
        elif pix.n == 4:
            img = img.reshape(pix.height, pix.width, 4)
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        else:
            raise ValueError(f"Unsupported pixmap channel count: {pix.n}")

        pages.append(np.ascontiguousarray(img))

    doc.close()
    return pages


# ============================================================
# TrOCR (optional engine)
# ============================================================

class TrOCR:
    def __init__(self, model_name="microsoft/trocr-base-handwritten"):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def read(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        pixel_values = self.processor(
            images=image, return_tensors="pt"
        ).pixel_values.to(self.device)

        with self.torch.no_grad():
            ids = self.model.generate(pixel_values, max_new_tokens=128)

        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
        return text.strip(), 1.0


_TROCR_CACHE = {}


def get_trocr(model_name):
    """Load TrOCR once per run instead of once per PDF."""
    if model_name not in _TROCR_CACHE:
        _TROCR_CACHE[model_name] = TrOCR(model_name)
    return _TROCR_CACHE[model_name]


# ============================================================
# Image utils
# ============================================================

def is_blank(img, threshold=245):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(np.mean(gray > threshold)) > 0.995


def pad_white(img, pad=10):
    return cv2.copyMakeBorder(
        img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def clean_page(page):
    """
    Preserve the original handwriting.
    Avoid Gaussian blur because it can remove thin pen strokes
    and small details from handwritten characters.
    """
    return np.ascontiguousarray(page.copy())


def encode_png(image, max_side=2800):
    """
    Encode the page as lossless PNG.
    Resize only when the image exceeds max_side.
    """
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))

    if scale < 1.0:
        image = cv2.resize(
            image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    buf = io.BytesIO()
    Image.fromarray(image).save(
        buf,
        format="PNG",
        optimize=True
    )

    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ============================================================
# Table cell detection (TrOCR cells mode)
# ============================================================

def detect_cells(page):
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]

    horizontal = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, page.shape[1] // 20), 1)),
    )
    vertical = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, page.shape[0] // 20))),
    )

    lines = cv2.bitwise_or(horizontal, vertical)
    contours, _ = cv2.findContours(lines, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 30 or h < 20 or w * h < 1500:
            continue
        boxes.append((x, y, w, h))
    return boxes


def boxes_to_grid(boxes):
    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    rows = []

    for box in boxes:
        _, y, _, h = box
        for row in rows:
            ry = np.mean([b[1] for b in row])
            if abs(y - ry) < max(20, h * 0.5):
                row.append(box)
                break
        else:
            rows.append([box])

    return [sorted(row, key=lambda b: b[0]) for row in rows]


def run_cells(page, trocr, debug_dir=None):
    rows = boxes_to_grid(detect_cells(page))
    output = []
    crops_dbg = []

    for row in rows:
        row_values = []
        for x, y, w, h in row:
            crop = page[max(0, y):min(page.shape[0], y + h),
                        max(0, x):min(page.shape[1], x + w)]
            crop = pad_white(crop)
            crops_dbg.append(crop)

            if is_blank(crop):
                row_values.append(("", 0.0))
                continue

            row_values.append(trocr.read(crop))
        output.append(row_values)

    if debug_dir:
        dump_crops(crops_dbg, debug_dir)

    return output


def dump_crops(crops, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, crop in enumerate(crops):
        cv2.imwrite(str(out_dir / f"crop_{i:04d}.png"),
                    cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))


# ============================================================
# Line splitting (TrOCR lines mode)
# ============================================================

def split_lines(page):
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    ink = 255 - gray
    projection = np.sum(ink > 40, axis=1)
    active = projection > max(3, int(page.shape[1] * 0.005))

    spans = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= 8:
                spans.append((start, i))
            start = None
    if start is not None and len(active) - start >= 8:
        spans.append((start, len(active)))

    crops = []
    for y1, y2 in spans:
        crop = page[max(0, y1 - 5):min(page.shape[0], y2 + 5), :]
        if not is_blank(crop):
            crops.append(crop)
    return crops


def run_lines(page, trocr):
    lines = []
    for crop in split_lines(page):
        text, conf = trocr.read(crop)
        if text.strip():
            lines.append({"text": text.strip(), "confidence": conf})
    return lines


# ============================================================
# Ollama HTTP
# ============================================================

NUM_CTX = 8192  # Ollama default (2-4k) silently truncates long transcripts


def ollama_chat(messages, model, url, temperature=0, fmt="json",
                timeout=900, think=False, extra_options=None):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,  # ignored by non-thinking models / older servers
        "options": {"temperature": temperature, "num_ctx": NUM_CTX},
    }
    if extra_options:
        payload["options"].update(extra_options)
    if fmt:
        payload["format"] = fmt

    req = urllib.request.Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        hint = ""
        if e.code == 404:
            hint = (f"\n  -> Model '{model}' is probably not pulled. "
                    f"Run:  ollama pull {model}")
        raise RuntimeError(f"Ollama HTTP {e.code} for model '{model}': {body}{hint}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {url} ({e.reason}). Is `ollama serve` running?"
        ) from None
    except TimeoutError:
        raise RuntimeError(f"Ollama timed out after {timeout}s for model '{model}'.") from None

    return result.get("message", {}).get("content", "")


def list_ollama_models(url):
    req = urllib.request.Request(url.rstrip("/") + "/api/tags")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m.get("name", "") for m in data.get("models", [])]


def model_available(wanted, installed):
    if wanted in installed:
        return True
    if ":" not in wanted:
        return f"{wanted}:latest" in installed
    return False


def preflight(args):
    """Fail early with a clear message instead of a bare 404 per PDF."""
    needed = []
    if args.engine == "vlm":
        needed.append(args.vlm_model)
        if args.mode != "text":
            needed.append(args.ollama_model)
    elif args.mode != "text" and not args.no_llm:
        needed.append(args.ollama_model)

    if not needed:
        return

    try:
        installed = list_ollama_models(args.ollama_url)
    except Exception as e:
        raise SystemExit(
            f"Can't talk to Ollama at {args.ollama_url}: {e}\n"
            f"Start it with `ollama serve` (or launch the Ollama app)."
        )

    missing = [m for m in needed if not model_available(m, installed)]
    if missing:
        cmds = "\n".join(f"    ollama pull {m}" for m in missing)
        raise SystemExit(
            "Missing Ollama model(s): " + ", ".join(missing) + "\n"
            "Pull them first:\n" + cmds + "\n\n"
            "Installed: " + (", ".join(installed) or "(none)")
        )


# ============================================================
# Transcript cleanup  (this is what makes the .txt neat)
# ============================================================

_PREAMBLE_RE = re.compile(
    r"^(here\s+is|here's|here\s+are|sure|certainly|okay|ok)\b.*"
    r"(transcri|text|image|page)\b.*$",
    re.I,
)


def clean_transcript(text):
    """
    Turn raw VLM output into tidy plain text:
      - drop <think> blocks, code fences, 'Here is the transcription:' chatter
      - strip markdown (#, **bold**, bullets-as-asterisks) the model sneaks in
      - normalise unicode, odd spaces, tabs, trailing whitespace
      - collapse runs of blank lines to ONE blank line
      - kill repetition loops (same line 3+ times in a row)
    """
    if not text:
        return ""

    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    text = unicodedata.normalize("NFC", text)
    for bad in ("\u00a0", "\u2009", "\u202f", "\u200b", "\ufeff"):
        text = text.replace(bad, " " if bad in ("\u00a0", "\u2009", "\u202f") else "")
    text = ILLEGAL_CHARACTERS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    out = []
    prev, run = None, 0
    seen_content = False

    for raw in text.split("\n"):
        line = raw.strip()

        if line.startswith("```"):          # code fence marker
            continue
        if not seen_content and line and _PREAMBLE_RE.match(line):
            continue                        # model chatter before the real text

        line = re.sub(r"^#{1,6}\s+", "", line)           # markdown headers
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)      # **bold**
        line = re.sub(r"^\*\s+", "- ", line)              # '* item' -> '- item'
        line = re.sub(r"[ \t]+", " ", line)               # tabs / double spaces

        if not line:
            if out and out[-1] != "":
                out.append("")
            prev, run = None, 0
            continue

        if line == prev:
            run += 1
            if run >= 2:                    # third identical line in a row -> drop
                continue
        else:
            prev, run = line, 0

        seen_content = True
        out.append(line)

    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def looks_degenerate(text):
    """True if the model fell into a repetition loop (mostly duplicate lines)."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 8:
        return False
    return len(set(lines)) / len(lines) < 0.3


# ============================================================
# Evidence validation
# ============================================================

def normalize_match(text):
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).casefold()).strip()


def strip_line_prefix(text):
    """Remove the '12: ' numbering we add to OCR lines, if the model copied it."""
    return re.sub(r"^\s*\d+\s*:\s*", "", str(text or ""))


def evidence_supported(value, evidence, transcript):
    value_n = normalize_match(value)
    evidence_n = normalize_match(strip_line_prefix(evidence))
    transcript_n = normalize_match(transcript)

    if not value_n or not evidence_n:
        return False
    if evidence_n not in transcript_n:
        return False
    return value_n in evidence_n


# ============================================================
# Text-only extraction (Excel pipeline)
# ============================================================

EXTRACT_SYSTEM = """
You are a strict OCR data extraction system.
Your ONLY source of truth is the OCR text provided by the user.

ABSOLUTE RULES:
1. NEVER guess, infer, or use outside knowledge.
2. NEVER complete missing information or derive one field from another.
3. NEVER assume a location, country, state, city, ZIP code, date, name, etc.
4. If a value is not explicitly in the OCR text, or is ambiguous/illegible, return "".
5. Evidence MUST be copied exactly from a single OCR line and MUST contain the value.
6. Do not invent evidence.
7. Preserve the value as written in the OCR.
8. Do not turn contextual info into a field value.

Example:
OCR: "Essex"            -> Country = ""   (USA was never written)
OCR: "State: Essex"     -> State = "Essex", Evidence = "State: Essex"

Return JSON only.
"""


def number_lines(transcript):
    out = []
    n = 1
    for line in transcript.split("\n"):
        line = line.strip()
        if not line:
            continue
        out.append(f"{n}: {line}")
        n += 1
    return "\n".join(out)


def ollama_extract_from_text(transcript, columns, model, url):
    if not transcript.strip():
        return [], "EMPTY OCR TRANSCRIPT"

    numbered_text = number_lines(transcript)
    cols = [c.strip() for c in (columns or []) if c.strip()]
    field_value_mode = (not cols) or cols == ["Field", "Value"]

    if field_value_mode:
        instruction = """
Identify each label/value pair that is explicitly written in the OCR text.
Return one row per pair.

Example OCR:
Name: John
City: Riga

Example output:
{"rows": [
  {"Field": "Name", "Value": "John", "Evidence": "Name: John"},
  {"Field": "City", "Value": "Riga", "Evidence": "City: Riga"}
]}

Do NOT add fields that are not written.
"""
    else:
        example = {c: "..." for c in cols}
        for c in cols:
            example[f"{c}__evidence"] = "exact OCR line"
        instruction = f"""
Extract ONLY these columns: {cols}

Return ONE row. For each column give the value ("" if not explicitly present)
and, under "<column>__evidence", the exact OCR line containing that value
("" if the value is "").

Format:
{json.dumps({"rows": [example]}, ensure_ascii=False, indent=2)}
"""

    user = f"{instruction}\n\nOCR TEXT:\n\n{numbered_text}\n"

    msgs = [{"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": user}]
    attempts = [
        dict(temperature=0, extra_options=None),
        dict(temperature=0.2, extra_options={"repeat_penalty": 1.15, "num_predict": 2048}),
        dict(temperature=0.4, extra_options={"repeat_penalty": 1.3, "num_predict": 1024}),
    ]
    raw, last_err = None, None
    for att in attempts:
        try:
            raw = ollama_chat(msgs, model=model, url=url, fmt="json", **att)
            break
        except RuntimeError as e:
            last_err = e
            print(f"    extraction retry ({str(e)[:80]}...)")
    if raw is None:
        return [], f"EXTRACTION FAILED: {last_err}"

    try:
        data = json.loads(raw)
    except Exception:
        return [], raw

    rows = data.get("rows", []) if isinstance(data, dict) else []
    if not isinstance(rows, list):
        return [], raw

    validated = []
    for row in rows:
        if not isinstance(row, dict):
            continue

        if field_value_mode:
            field = str(row.get("Field", "")).strip()
            value = str(row.get("Value", "")).strip()
            evidence = str(row.get("Evidence", "")).strip()

            if value and not evidence_supported(value, evidence, transcript):
                value, evidence = "", ""

            if not field and not value:
                continue

            validated.append({"Field": field, "Value": value, "_evidence": evidence})
        else:
            out = {}
            ev = {}
            for c in cols:
                value = str(row.get(c, "") or "").strip()
                evidence = str(row.get(f"{c}__evidence", "") or "").strip()
                if value and not evidence_supported(value, evidence, transcript):
                    value, evidence = "", ""
                out[c] = value
                ev[c] = evidence
            out["_evidence"] = json.dumps(ev, ensure_ascii=False)
            validated.append(out)

    return validated, raw


# Legacy path for TrOCR lines mode
def ollama_rows(lines, columns, model, url):
    cols = [c.strip() for c in columns if c.strip()]
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))

    system = """
You convert OCR text into structured data.
Use ONLY information explicitly present in the OCR. Never guess, infer or use
outside knowledge. Missing/uncertain fields must be "". Preserve OCR values.
Return JSON only.
"""
    example = {c: "value" for c in cols} if cols else {"Field": "name", "Value": "value"}
    user = f"""Columns: {cols}

OCR:
{numbered}

Return: {json.dumps({"rows": [example]}, ensure_ascii=False)}
"""
    raw = ollama_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model, url=url, temperature=0, fmt="json",
    )

    try:
        data = json.loads(raw)
    except Exception:
        return [], raw

    rows = data.get("rows", []) if isinstance(data, dict) else []
    if not isinstance(rows, list):
        return [], raw
    return [r for r in rows if isinstance(r, dict)], raw


# ============================================================
# VLM: image -> text ONLY
# ============================================================

TRANSCRIBE_SYSTEM = """
You are a strict OCR transcription system.
Your ONLY task is to transcribe text that is actually visible in the image.

Do NOT extract fields, interpret, summarize, classify, infer, or guess.
Transcribe line by line in natural reading order (top to bottom, left to right),
preserving spelling, numbers, dates, punctuation, names, addresses, labels,
handwritten and printed text.
Use one newline between lines of text, and one blank line between clearly
separate sections or paragraphs.
For checkboxes write [x] if it is ticked/crossed/signed and [ ] if it is empty,
placed right before its label.
If a character or word is genuinely unreadable, use [?].
Never invent missing text. Never repeat a line that is not repeated on the page.

Output ONLY the plain transcribed text. No JSON, no markdown, no headings you
made up, no commentary, no code fences.
"""

# 1st try is deterministic; 2nd try is used only if the 1st came back empty,
# looped, or errored. repeat_penalty + num_predict break repetition loops.
TRANSCRIBE_ATTEMPTS = [
    dict(temperature=0, extra_options=None),
    dict(temperature=0.3, extra_options={"repeat_penalty": 1.15, "num_predict": 3000}),
]


def _unwrap_json(transcript):
    """If the model wrapped its answer in JSON anyway, pull the text out."""
    t = transcript.strip()
    if t.startswith("{"):
        try:
            obj = json.loads(t)
            inner = obj.get("transcript") or obj.get("text") or t
            return "\n".join(map(str, inner)) if isinstance(inner, list) else str(inner)
        except Exception:
            pass
    return transcript

# ============================================================
# PHASE 2: Layout-aware label/value pairing
# ============================================================

def extract_page_pairs(image_b64, args):
    """
    Identify labels and their corresponding handwritten values
    directly from the page image.

    Handles:
    - Labels above values
    - Labels beside values
    - Horizontal tables with headers above values
    - Multiple table rows

    Never invent missing or unreadable values.
    """

    system = """
You are a careful document layout and handwriting extraction system.

Your task is to identify labels and pair them with their corresponding
values using ONLY the visible page image.

IMPORTANT RULES:

1. Read the actual spatial layout of the page.
2. Preserve the exact spelling, capitalization, numbers and wording.
3. Never guess missing or unreadable text.
4. Never invent a label or value.
5. If a label is above a value, associate them only when their
   spatial relationship is clear.
6. If a table has headers in one row and values underneath,
   pair each value with the header in the same column.
7. For multiple table rows, repeat the appropriate header
   for each corresponding value.
8. For labels beside values, pair them when their alignment
   clearly indicates a relationship.
9. Do not pair unrelated text simply because it is nearby.
10. If the relationship is uncertain, leave it out.

Return JSON only, using this structure:

{
  "pairs": [
    {
      "label": "Age",
      "value": "20"
    },
    {
      "label": "Weight",
      "value": "170"
    }
  ]
}

If no reliable pairs exist, return:

{
  "pairs": []
}
"""

    messages = [
        {
            "role": "system",
            "content": system
        },
        {
            "role": "user",
            "content": (
                "Identify all clearly associated labels and values "
                "on this page. Pay special attention to table "
                "headers and the values directly underneath them."
            ),
            "images": [image_b64]
        }
    ]

    try:
        raw = ollama_chat(
            messages,
            model=args.vlm_model,
            url=args.ollama_url,
            temperature=0,
            fmt="json",
            timeout=900
        )

        data = json.loads(raw)

    except Exception as e:
        print(f"    Phase 2 warning: {str(e)[:120]}")
        return []

    pairs = data.get("pairs", [])

    if not isinstance(pairs, list):
        return []

    results = []

    for item in pairs:
        if not isinstance(item, dict):
            continue

        label = str(item.get("label", "")).strip()
        value = str(item.get("value", "")).strip()

        if not label or not value:
            continue

        results.append({
            "label": label,
            "value": value
        })

    return results


def vlm_transcribe_pages(pages, args, debug_dir=None, stem="doc"):
    transcripts = []

    for page_number, page in enumerate(pages, start=1):
        label = f"page {page_number}/{len(pages)}"

        if is_blank(page):
            print(f"    {label}: blank, skipped")
            transcripts.append("")
            continue

        t0 = time.perf_counter()
        cleaned = clean_page(page)

        # Encode the page image first
        b64 = encode_png(cleaned, max_side=args.vlm_max_side)

        # PHASE 1: Transcribe the page
        print(f"    {label}: transcribing...")

        messages = [
            {"role": "system", "content": TRANSCRIBE_SYSTEM},
            {
                "role": "user",
                "content": "Transcribe this page exactly. Do not extract or infer fields.",
                "images": [b64],
            },
        ]

        transcript, last_err = "", None

        for att in TRANSCRIBE_ATTEMPTS:
            try:
                raw = ollama_chat(
                    messages,
                    model=args.vlm_model,
                    url=args.ollama_url,
                    fmt=None,
                    timeout=900,
                    **att,
                )
            except RuntimeError as e:
                last_err = e
                print(f"    {label}: retrying ({str(e)[:90]})")
                continue

            candidate = clean_transcript(_unwrap_json(raw))

            if candidate and not looks_degenerate(candidate):
                transcript = candidate
                break

            if candidate:
                transcript = candidate

            print(f"    {label}: empty/looping output, retrying with repeat penalty")

        if not transcript:
            if last_err:
                transcript = f"[transcription failed: {str(last_err)[:150]}]"

            print(
                f"    WARNING: no text for {label} "
                f"(model={args.vlm_model}). "
                "Try --vlm-model qwen2.5vl:7b"
            )
        else:
            print(f"    {label}: transcription completed")

        # PHASE 2: Identify label/value relationships
        print(f"    {label}: running Phase 2 layout analysis...")

        try:
            pairs = extract_page_pairs(b64, args)

            if pairs:
                structured_text = "\n".join(
                    f"{item['label']}: {item['value']}"
                    for item in pairs
                )

                transcript = (
                    transcript.rstrip()
                    + "\n\n"
                    + "STRUCTURED FIELD PAIRS\n"
                    + structured_text
                )

                print(f"    {label}: found {len(pairs)} field pair(s)")
            else:
                print(f"    {label}: no reliable field pairs found")

        except Exception as e:
            print(f"    {label}: Phase 2 failed ({str(e)[:120]})")

        # Save final output once, after both phases
        if debug_dir:
            (Path(debug_dir) / f"{stem}_p{page_number}.txt").write_text(
                transcript, encoding="utf-8"
            )

        transcripts.append(transcript)

        print(f"    {label}: completed ({time.perf_counter() - t0:.1f}s)")

    return transcripts



def trocr_transcribe_pages(pages, args):
    trocr = get_trocr(args.trocr_model)
    transcripts = []
    for page_number, page in enumerate(pages, start=1):
        if is_blank(page):
            transcripts.append("")
            continue
        lines = [item["text"] for item in run_lines(page, trocr)]
        transcripts.append(clean_transcript("\n".join(lines)))
        print(f"    page {page_number}/{len(pages)}: ok")
    return transcripts


def transcribe_pages(pages, args, stem="doc"):
    if args.engine == "vlm":
        return vlm_transcribe_pages(pages, args, args.debug or None, stem)
    return trocr_transcribe_pages(pages, args)


# ============================================================
# Neat .txt output
# ============================================================

WIDTH = 64
EMPTY_PAGE_NOTE = "[no text found on this page]"


def format_txt(pdf_name, page_texts, args, plain=False):
    """Build the final Notepad-ready text."""
    total = len(page_texts)

    if plain:
        blocks = [t.strip() or EMPTY_PAGE_NOTE for t in page_texts]
        return "\n\n".join(blocks).strip() + "\n"

    engine = (f"vlm ({args.vlm_model})" if args.engine == "vlm"
              else f"trocr ({args.trocr_model})")
    unreadable = sum(t.count("[?]") for t in page_texts)

    parts = [
        "HANDWRITING TRANSCRIPT",
        f"Source    : {pdf_name}",
        f"Pages     : {total}",
        f"Engine    : {engine}",
        f"Unreadable: {unreadable} marker(s) [?]",
        f"Created   : {datetime.now():%Y-%m-%d %H:%M}",
        "=" * WIDTH,
        "",
    ]

    for i, text in enumerate(page_texts, start=1):
        parts.append(f"--- Page {i} of {total} ".ljust(WIDTH, "-"))
        parts.append("")
        parts.append(text.strip() or EMPTY_PAGE_NOTE)
        parts.append("")

    return "\n".join(parts).rstrip() + "\n"


def write_txt(path, text):
    """UTF-8 with BOM + Windows line endings so Notepad shows Ž/ā/ğ/ş/ı/Kurdish chars right."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write(text)


# ============================================================
# Excel pipeline (optional, only for --mode cells/lines/extract)
# ============================================================

def run_vlm(pages, args, columns, stem="doc"):
    page_transcripts = vlm_transcribe_pages(pages, args, args.debug or None, stem)

    full_transcript = "\n\n".join(
        f"PAGE {i}\n{text}" for i, text in enumerate(page_transcripts, start=1)
    )

    rows, extraction_raw = ollama_extract_from_text(
        full_transcript, columns, args.ollama_model, args.ollama_url
    )

    # Fallback: free-form pages with no label/value pairs -> one transcript line per row
    fv_mode = (not columns) or [c.strip() for c in columns] == ["Field", "Value"]
    has_values = any(str(r.get("Value", "")).strip() for r in rows)
    if fv_mode and not has_values:
        fallback = []
        for page_i, text in enumerate(page_transcripts, start=1):
            for line in text.split("\n"):
                line = line.strip()
                if line:
                    fallback.append({"Field": f"Page {page_i}", "Value": line,
                                     "_evidence": line})
        if fallback:
            print("    note: no Field/Value pairs found, wrote transcript lines instead")
            rows = fallback

    raw = (
        "===== VLM TRANSCRIPTION =====\n\n" + full_transcript
        + "\n\n===== EXTRACTION RAW RESPONSE =====\n\n" + extraction_raw
        + "\n\n===== VALIDATED ROWS =====\n\n"
        + json.dumps(rows, ensure_ascii=False, indent=2)
    )
    return rows, raw


def clean_cell(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return ILLEGAL_CHARACTERS_RE.sub("", value)[:32000]


def set_text(ws, row, col, value):
    """Write value as a plain string. Never let Excel treat it as a formula."""
    cell = ws.cell(row=row, column=col)
    cell.value = clean_cell(value)
    cell.data_type = "s"
    return cell


def write_xlsx(path, rows, columns=None, raw_ocr=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"

    if columns:
        headers = list(columns)
    elif rows:
        headers = [k for k in rows[0].keys() if not k.startswith("_")]
    else:
        headers = ["Field", "Value"]

    for ci, h in enumerate(headers, start=1):
        set_text(ws, 1, ci, h)

    for ri, row in enumerate(rows, start=2):
        for ci, h in enumerate(headers, start=1):
            set_text(ws, ri, ci, row.get(h, ""))

    # Evidence sheet (only if any row carries evidence)
    if any(r.get("_evidence") for r in rows):
        ev = wb.create_sheet("Evidence")
        ev.cell(row=1, column=1, value="Row")
        ev.cell(row=1, column=2, value="Evidence")
        for i, r in enumerate(rows, start=1):
            ev.cell(row=i + 1, column=1, value=i)
            set_text(ev, i + 1, 2, r.get("_evidence", ""))

    raw_ws = wb.create_sheet("Raw OCR")
    for ri, line in enumerate(str(raw_ocr).split("\n"), start=1):
        set_text(raw_ws, ri, 1, line)
    raw_ws.column_dimensions["A"].width = 120

    for sheet in wb.worksheets:
        sheet.freeze_panes = "A2"
        if sheet.title == "Raw OCR":
            continue
        for col_cells in sheet.columns:
            longest = max((len(str(c.value)) for c in col_cells if c.value is not None),
                          default=0)
            sheet.column_dimensions[col_cells[0].column_letter].width = max(
                12, min(longest, 50) + 2
            )

    wb.save(path)


def process_pdf_excel(pdf_path, args):
    """Old Excel pipeline: returns (rows, raw_text, columns)."""
    pages = pdf_pages(pdf_path, dpi=args.dpi)
    stem = Path(pdf_path).stem

    columns = [x.strip() for x in args.columns.split(",") if x.strip()] \
        if args.columns else []

    if args.engine == "vlm":
        rows, raw = run_vlm(pages, args, columns, stem)
        return rows, raw, (columns or ["Field", "Value"])

    trocr = get_trocr(args.trocr_model)

    if args.mode == "lines":
        all_lines = []
        for page in pages:
            all_lines.extend(item["text"] for item in run_lines(page, trocr))

        if args.no_llm:
            rows = [{"Field": "Text", "Value": line} for line in all_lines]
            return rows, "\n".join(all_lines), ["Field", "Value"]

        rows, raw = ollama_rows(all_lines, columns, args.ollama_model, args.ollama_url)
        return rows, raw, (columns or None)

    # cells mode
    all_rows = []
    for page in pages:
        all_rows.extend(run_cells(page, trocr, args.debug or None))

    if not columns:
        max_cols = max((len(r) for r in all_rows), default=0)
        columns = [f"Column{i + 1}" for i in range(max_cols)]

    rows = []
    for row in all_rows:
        out = {}
        for i, value in enumerate(row):
            if i >= len(columns):
                break
            text = value[0] if isinstance(value, tuple) else str(value)
            out[columns[i]] = text
        rows.append(out)

    return rows, "", columns


# ============================================================
# Files / CLI
# ============================================================

def find_pdfs(input_path):
    path = Path(input_path)
    if path.is_file():
        return [path] if path.suffix.lower() == ".pdf" else []
    if path.is_dir():
        return sorted(p for p in path.iterdir()
                      if p.is_file() and p.suffix.lower() == ".pdf")
    return []


def main():
    p = argparse.ArgumentParser(
        description="Handwritten PDF OCR -> clean .txt (default) or Excel")
    p.add_argument("input", help="PDF file or directory containing PDFs")
    p.add_argument("--engine", choices=["trocr", "vlm"], default="vlm")
    p.add_argument("--mode", choices=["text", "cells", "lines"], default="text",
                   help="text = clean .txt output (default); "
                        "cells/lines = Excel pipeline")
    p.add_argument("--columns", default="", help='Excel modes only, e.g. "Field,Value"')
    p.add_argument("--out-dir", default="out")
    p.add_argument("--debug", default="", help="Dir for page images / transcripts / crops")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--trocr-model", default="microsoft/trocr-base-handwritten")
    p.add_argument("--vlm-model", default="qwen2.5vl:7b")
    p.add_argument("--vlm-max-side", type=int, default=2800)
    p.add_argument("--ollama-model", default="qwen2.5:7b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--num-ctx", type=int, default=8192,
                   help="Ollama context window; raise for long multi-page scans")
    p.add_argument("--plain", action="store_true",
                   help="txt: no header/page banners, just the text")
    p.add_argument("--combine", action="store_true",
                   help="txt: also write ALL_TRANSCRIPTS.txt with every PDF in one file")
    args = p.parse_args()
    global NUM_CTX
    NUM_CTX = args.num_ctx

    pdfs = find_pdfs(args.input)
    if not pdfs:
        print(f"No PDF files found: {args.input}")
        return

    preflight(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.debug:
        Path(args.debug).mkdir(parents=True, exist_ok=True)

    ok = failed = 0
    combined = []

    for i, pdf in enumerate(pdfs, start=1):
        print(f"[{i}/{len(pdfs)}] Processing {pdf.name}...")
        start_time = time.perf_counter()

        try:
            # ---------------- TEXT MODE (default) ----------------
            if args.mode == "text":
                pages = pdf_pages(pdf, dpi=args.dpi)
                page_texts = transcribe_pages(pages, args, pdf.stem)
                final = format_txt(pdf.name, page_texts, args, plain=args.plain)

                out = out_dir / f"{pdf.stem}.txt"
                write_txt(out, final)
                combined.append((pdf.name, final))

                elapsed = time.perf_counter() - start_time
                chars = sum(len(t) for t in page_texts)
                empty = sum(1 for t in page_texts if not t.strip())
                print(f"    -> {out}")
                print(f"    time: {elapsed:.2f} seconds | pages: {len(pages)} "
                      f"| chars: {chars} | empty pages: {empty}")
                if chars == 0:
                    print("    WARNING: nothing was transcribed -> check --debug page images")

            # ---------------- EXCEL MODES ----------------
            else:
                rows, raw, columns = process_pdf_excel(pdf, args)
                elapsed = time.perf_counter() - start_time

                out = out_dir / f"{pdf.stem}.xlsx"
                write_xlsx(out, rows, columns=columns, raw_ocr=raw)
                print(f"    -> {out}")
                print(f"    time: {elapsed:.2f} seconds")
                filled = sum(1 for r in rows
                             if any(str(v).strip() for k, v in r.items()
                                    if not k.startswith("_") and k != "Field"))
                print(f"    rows: {len(rows)} ({filled} with values)")
                if args.engine == "vlm":
                    m = re.search(r"===== VLM TRANSCRIPTION =====\n\n(.*?)\n\n===== EXTRACTION",
                                  raw, re.S)
                    body = re.sub(r"PAGE \d+", "", m.group(1)).strip() if m else ""
                    if not body:
                        print("    WARNING: VLM transcript is EMPTY -> check dbg page image/txt")
                    elif not filled:
                        print("    WARNING: transcript has text but 0 values survived "
                              "extraction/validation -> see 'Raw OCR' sheet")
            ok += 1

        except Exception as e:
            failed += 1
            print(f"    FAILED: {e}")

    if args.mode == "text" and args.combine and combined:
        sep = "\n\n" + "#" * WIDTH + "\n\n"
        write_txt(out_dir / "ALL_TRANSCRIPTS.txt", sep.join(t.rstrip() for _, t in combined) + "\n")
        print(f"\ncombined -> {out_dir / 'ALL_TRANSCRIPTS.txt'}")

    print(f"\n[done] {ok} ok, {failed} failed")


if __name__ == "__main__":
    main()