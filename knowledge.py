"""
knowledge.py: a small RAG (retrieval-augmented generation) layer for Stock Pilot.

    Documents -> split into short passages -> BM25 keyword search -> top passages
    -> given to Gemini as a tool result -> Gemini answers from them, naming the source.

Two kinds of documents:
    * the built-in guide (docs/stock_pilot_guide.md): how the models, data and app work
    * documents the user uploads in Settings (.txt, .md or .pdf), e.g. supplier
      terms or store policies

The search is plain Python (BM25), so it needs no extra service or API key,
works in offline mode, and gives the same result every time (testable).
"""

from __future__ import annotations

import io
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

GUIDE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "stock_pilot_guide.md")
GUIDE_NAME = "Stock Pilot guide"
ALLOWED_TYPES = ("txt", "md", "pdf")
MAX_DOCUMENTS = 5
MAX_BYTES = 2_000_000          # 2 MB per file
MAX_PASSAGE_CHARS = 700
SAMPLE_ONLY_PREFIX = "H&M sample data"   # guide sections that only apply to the H&M sample


class DocumentError(ValueError):
    """A document could not be used (wrong type, empty, too large, ...)."""


@dataclass
class Passage:
    source: str
    section: str
    text: str
    tokens: list = field(default_factory=list, repr=False)


# ----------------------------------------------------------------------
# Reading and splitting documents
# ----------------------------------------------------------------------

def read_document(name: str, data: bytes) -> str:
    """Return the plain text of an uploaded .txt, .md or .pdf file."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED_TYPES:
        raise DocumentError(f"{name}: only .txt, .md and .pdf files can be used.")
    if len(data) > MAX_BYTES:
        raise DocumentError(f"{name}: the file is larger than 2 MB.")
    if ext == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as err:   # damaged or encrypted PDF
            raise DocumentError(f"{name}: could not read the PDF ({type(err).__name__}).") from err
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    text = text.replace("\r\n", "\n").strip()
    if len(re.findall(r"[A-Za-z]{2,}", text)) < 5:
        raise DocumentError(f"{name}: no readable text was found "
                            "(a scanned PDF has pictures of text, not text).")
    return text


def split_passages(text: str, source: str) -> list[Passage]:
    """Split a document into short passages, one section (heading) at a time.
    Long sections are split by paragraph, up to about 700 characters each."""
    passages: list[Passage] = []
    section = source
    buffer: list[str] = []

    def flush():
        if buffer:
            passages.append(Passage(source, section, " ".join(buffer).strip()))
            buffer.clear()

    for block in re.split(r"\n\s*\n", text):
        block = " ".join(line.strip() for line in block.strip().splitlines() if line.strip())
        if not block:
            continue
        heading = re.match(r"^#{1,6}\s+(.*)$", block)
        if heading:
            flush()
            section = heading.group(1).strip()
            continue
        if buffer and len(" ".join(buffer)) + len(block) > MAX_PASSAGE_CHARS:
            flush()
        buffer.append(block)
    flush()
    # A paragraph that is still very long is cut at sentence ends.
    out: list[Passage] = []
    for p in passages:
        if len(p.text) <= MAX_PASSAGE_CHARS * 1.5:
            out.append(p)
            continue
        part = ""
        for sentence in re.split(r"(?<=[.!?])\s+", p.text):
            if part and len(part) + len(sentence) > MAX_PASSAGE_CHARS:
                out.append(Passage(p.source, p.section, part.strip()))
                part = ""
            part += sentence + " "
        if part.strip():
            out.append(Passage(p.source, p.section, part.strip()))
    return out


# ----------------------------------------------------------------------
# Search (BM25)
# ----------------------------------------------------------------------

_STOP = set("""a an and are as at be by can do does for from has have how i if in is it its
me my of on or our should so than that the their them then there these this to us was we
what when where which who why will with you your about into not no""".split())


def _stem(word: str) -> str:
    """Very small stemmer so 'orders', 'ordered' and 'ordering' match 'order'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix) and not word.endswith("ss"):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


class KnowledgeBase:
    """Passages from the guide and the user's documents, searchable with BM25."""

    k1, b = 1.5, 0.75

    def __init__(self, passages: list[Passage]):
        self.passages = passages
        for p in passages:
            # The section title counts too, so "lead time" finds the "Lead time" section.
            p.tokens = tokenize(p.section + " " + p.text)
        self.avg_len = (sum(len(p.tokens) for p in passages) / len(passages)) if passages else 0
        self.doc_freq = Counter(t for p in passages for t in set(p.tokens))

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(p.source for p in self.passages))

    def search(self, query: str, limit: int = 3) -> list[tuple[Passage, float]]:
        terms = tokenize(query)
        n = len(self.passages)
        scored = []
        for p in self.passages:
            tf = Counter(p.tokens)
            score = 0.0
            for t in set(terms):
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.doc_freq[t] + 0.5) / (self.doc_freq[t] + 0.5))
                f = tf[t]
                score += idf * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * len(p.tokens) / (self.avg_len or 1)))
            if score > 0:
                scored.append((p, score))
        scored.sort(key=lambda x: -x[1])
        if not scored:
            return []
        # Keep only passages that are reasonably close to the best match.
        best = scored[0][1]
        return [(p, s) for p, s in scored[:limit] if s >= 0.35 * best]


def guide_passages(include_sample_sections: bool = True) -> list[Passage]:
    with open(GUIDE_PATH, encoding="utf-8") as f:
        passages = split_passages(f.read(), GUIDE_NAME)
    if not include_sample_sections:
        passages = [p for p in passages if not p.section.startswith(SAMPLE_ONLY_PREFIX)]
    return passages


def build_knowledge_base(user_documents: dict[str, str] | None = None,
                         include_sample_sections: bool = True) -> KnowledgeBase:
    """The guide plus the user's documents ({file name: text})."""
    passages = guide_passages(include_sample_sections)
    for name, text in (user_documents or {}).items():
        passages.extend(split_passages(text, name))
    return KnowledgeBase(passages)


# ----------------------------------------------------------------------
# One upload for everything: sales, stock and documents (or one .zip)
# ----------------------------------------------------------------------

MAX_ZIP_BYTES = 50_000_000
_SALES_DATE_COLUMNS = {"date", "day"}
_STOCK_COLUMNS = {"current_stock", "stock", "on_hand", "inventory"}


def _unzip(name: str, data: bytes) -> list[tuple[str, bytes]]:
    import zipfile
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as err:
        raise DocumentError(f"{name}: the .zip file could not be opened.") from err
    if sum(i.file_size for i in archive.infolist()) > MAX_ZIP_BYTES:
        raise DocumentError(f"{name}: the files inside the .zip are larger than 50 MB.")
    files = []
    for info in archive.infolist():
        base = os.path.basename(info.filename)
        if info.is_dir() or not base or base.startswith(".") or "__MACOSX" in info.filename:
            continue
        files.append((base, archive.read(info)))
    return files


def sort_store_files(files: list[tuple[str, bytes]]) -> dict:
    """Sort uploaded files by what is inside them, so a manager can upload
    everything at once (or one .zip):
        * a CSV with a date column           -> sales
        * a CSV with a stock column          -> current stock
        * .txt / .md / .pdf                  -> documents for Stock Pilot to search
    Returns {"sales": (name, DataFrame) | None, "stock": (name, DataFrame) | None,
             "documents": {name: text}, "problems": [plain-English messages]}.
    """
    import pandas as pd

    out = {"sales": None, "stock": None, "documents": {}, "problems": []}
    queue = list(files)
    while queue:
        name, data = queue.pop(0)
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        try:
            if ext == "zip":
                queue.extend(_unzip(name, data))
            elif ext == "csv":
                try:
                    frame = pd.read_csv(io.BytesIO(data))
                except Exception as err:
                    raise DocumentError(f"{name}: the CSV could not be read ({type(err).__name__}).") from err
                cols = {str(c).strip().lower() for c in frame.columns}
                kind = ("sales" if cols & _SALES_DATE_COLUMNS
                        else "stock" if cols & _STOCK_COLUMNS else None)
                if kind is None:
                    raise DocumentError(
                        f"{name}: not recognised. A sales file needs a 'date' column; a stock "
                        f"file needs a 'current_stock' column. Columns found: {', '.join(map(str, frame.columns))}.")
                if out[kind] is not None:
                    raise DocumentError(f"{name}: more than one {kind} file was uploaded "
                                        f"(also {out[kind][0]}). Please upload one.")
                out[kind] = (name, frame)
            elif ext in ALLOWED_TYPES:
                if len(out["documents"]) >= MAX_DOCUMENTS:
                    raise DocumentError(f"{name}: you can add up to {MAX_DOCUMENTS} documents.")
                out["documents"][name] = read_document(name, data)
            else:
                raise DocumentError(f"{name}: use .csv for sales and stock, .txt, .md or .pdf "
                                    "for documents, or one .zip with all of them.")
        except DocumentError as err:
            out["problems"].append(str(err))
    return out


def example_store_pack(folder: str) -> bytes:
    """A .zip with the example sales, stock and supplier terms files."""
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for sub, name, arcname in [("example_upload", "example_sales.csv", "sales.csv"),
                                   ("example_upload", "example_stock.csv", "stock.csv"),
                                   ("example_docs", "example_supplier_terms.md", "example_supplier_terms.md")]:
            path = os.path.join(folder, sub, name)
            if os.path.exists(path):
                archive.write(path, arcname)
    return buf.getvalue()
