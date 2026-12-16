"""
AI_Chatbot.py - Retrieval pipeline for the capstone financial documents.

Pipeline:
    1. Chunking : read every PDF, split it into meaningful chunks
                  (narrative, table, earnings-call Q&A) and save them to chunks.jsonl
    2. Indexing : embed every chunk with OpenAI and store the vectors in FAISS
    3. Search   : embed a question and return the most similar chunks

Usage (run from the repository root):
    python Source_Code/rag/AI_Chatbot.py                          # chunk + index + test query
    python Source_Code/rag/AI_Chatbot.py "What was FY2024 revenue?"
    python Source_Code/rag/AI_Chatbot.py --search-only "question" # reuse the saved index
"""

import os
import re
import sys
import json
from pathlib import Path
from collections import Counter
from datetime import datetime

import fitz
import faiss
import numpy as np
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# Configuration
# ============================================================

# Chunking
# Paths are relative to the repository root
FOLDERS = [
    "Dataset/Synthetic_Documents/annual_reports",
    "Dataset/Synthetic_Documents/balance_sheets",
    "Dataset/Synthetic_Documents/quarterly_results",
    "Dataset/Synthetic_Documents/earnings_calls"
]

CHUNKS_FILE = "chunks.jsonl"

MAX_TOKENS = 400
MIN_TOKENS = 60

# Vector store
INDEX_DIR = "faiss_index"
INDEX_FILE = os.path.join(INDEX_DIR, "chunks.faiss")
METADATA_FILE = os.path.join(INDEX_DIR, "chunks_metadata.json")

EMBEDDING_MODEL = "text-embedding-3-small"

# Field of each chunk record that gets embedded.
# "text"    = context prefix (company - label - section) + chunk content
# "content" = chunk content only
EMBED_FIELD = "text"

BATCH_SIZE = 100

encoding = tiktoken.get_encoding("cl100k_base")

load_dotenv()

client = OpenAI()


# ============================================================
# Part 1 - Chunking helpers
# ============================================================

def count_tokens(text):
    """Return the number of tokens in text (cl100k_base tokenizer).
    Used to keep chunks between MIN_TOKENS and MAX_TOKENS."""

    return len(encoding.encode(text))


def get_metadata(file_path):
    """Build document metadata from the file name.

    Detects company, document type (annual report, balance sheet,
    earnings call, quarterly results), fiscal year, quarter and period
    end date, and creates a readable label such as
    'Q4 FY2023 Earnings Call'. This metadata is attached to every chunk."""

    filename = Path(file_path).stem
    name = filename.lower()

    metadata = {
        "company": filename.split("_")[0],
        "doc_type": "",
        "fiscal_year": None,
        "quarter": None,
        "period_end": None,
        "audited": False,
        "source_file": str(file_path)
    }

    if "annual_report" in name or "annual report" in name:
        metadata["doc_type"] = "annual_report"

    elif "balance_sheet" in name or "balance sheet" in name:
        metadata["doc_type"] = "balance_sheet"

    elif "earnings_call" in name or "earnings call" in name:
        metadata["doc_type"] = "earnings_call"

    elif "results" in name:
        metadata["doc_type"] = "quarterly_results"

    # Fiscal year
    year = re.search(r"FY(\d{4})", filename, re.I)

    if year:
        metadata["fiscal_year"] = int(year.group(1))

    # Quarter
    quarter = re.search(r"Q([1-4])", filename, re.I)

    if quarter:
        metadata["quarter"] = "Q" + quarter.group(1)

    # Balance sheet date
    date_match = re.search(
        r"(\d{1,2})(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(\d{4})",
        filename,
        re.I
    )

    if date_match:
        date = datetime.strptime(
            "".join(date_match.groups()),
            "%d%b%Y"
        )

        metadata["period_end"] = date.strftime("%Y-%m-%d")
        metadata["fiscal_year"] = date.year

    # Annual report
    if metadata["doc_type"] == "annual_report":

        year = metadata["fiscal_year"]

        if year:
            metadata["period_end"] = f"{year}-12-31"

        metadata["audited"] = True

    # Quarterly period end
    quarter_dates = {
        "Q1": "03-31",
        "Q2": "06-30",
        "Q3": "09-30",
        "Q4": "12-31"
    }

    if metadata["quarter"] and metadata["fiscal_year"]:

        metadata["period_end"] = (
            str(metadata["fiscal_year"])
            + "-"
            + quarter_dates[metadata["quarter"]]
        )

    # Document label
    if metadata["doc_type"] == "annual_report":

        metadata["label"] = (
            f"Annual Report FY{metadata['fiscal_year']}"
        )

    elif metadata["doc_type"] == "balance_sheet":

        metadata["label"] = (
            f"Balance Sheet as at {metadata['period_end']}"
        )

    elif metadata["doc_type"] == "earnings_call":

        metadata["label"] = (
            f"{metadata['quarter']} FY{metadata['fiscal_year']} Earnings Call"
        )

    else:

        metadata["label"] = (
            f"{metadata['quarter']} FY{metadata['fiscal_year']} Results"
        )

    return metadata


def collect_files():
    """Return the paths of all PDF files inside the FOLDERS list.
    Missing folders are skipped."""

    files = []

    for folder in FOLDERS:

        if not os.path.exists(folder):
            continue

        for file in Path(folder).glob("*.pdf"):
            files.append(str(file))

    return files


def find_body_font_size(doc):
    """Find the most common font size in the PDF (weighted by number of
    characters). That size is treated as normal body text; larger text is
    a heading and smaller text is a note."""

    font_counter = Counter()

    for page in doc:

        data = page.get_text("dict")

        for block in data["blocks"]:

            if "lines" not in block:
                continue

            for line in block["lines"]:

                for span in line["spans"]:

                    size = round(span["size"], 1)

                    characters = len(span["text"])

                    font_counter[size] += characters

    if not font_counter:
        return 10

    return font_counter.most_common(1)[0][0]


def extract_tables(page, page_number):
    """Detect tables on one page with PyMuPDF's find_tables().
    Keeps tables with at least 2 rows and 2 columns and returns their rows,
    bounding box and page number."""

    tables = []

    finder = page.find_tables()

    for table in finder.tables:

        rows = table.extract()

        if not rows or len(rows) < 2:
            continue

        if len(rows[0]) < 2:
            continue

        tables.append({
            "type": "table",
            "rows": rows,
            "bbox": table.bbox,
            "page": page_number,
            "pages": [page_number]
        })

    return tables


def extract_text_blocks(
    page,
    page_number,
    body_size,
    table_blocks,
    is_transcript=False
):
    """Extract text blocks from one page.

    - skips headers/footers (top and bottom 60 points)
    - skips text that lies inside a detected table (avoids duplicates)
    - skips boilerplate ('FICTITIOUS DOCUMENT', 'Page N')
    - classifies each block as heading / paragraph / note by font size
    - records bold text at the start (used for speaker names and
      for deciding whether to merge paragraphs across pages)"""

    blocks = []

    data = page.get_text("dict")

    page_height = page.rect.height

    for block in data["blocks"]:

        if "lines" not in block:
            continue

        x0, y0, x1, y1 = block["bbox"]

        # Skip header and footer
        if y0 < 60 or y1 > page_height - 60:
            continue

        # Check whether text is inside a table
        center_x = (x0 + x1) / 2
        center_y = (y0 + y1) / 2

        inside_table = False

        for table in table_blocks:

            tx0, ty0, tx1, ty1 = table["bbox"]

            if (
                tx0 <= center_x <= tx1
                and ty0 <= center_y <= ty1
            ):

                inside_table = True
                break

        if inside_table:
            continue

        text_parts = []
        font_sizes = []
        bold_parts = []

        for line in block["lines"]:

            for span in line["spans"]:

                text = span["text"].strip()

                if not text:
                    continue

                text_parts.append(text)

                font_sizes.append(span["size"])

                if "bold" in span["font"].lower():
                    bold_parts.append(text)

        text = " ".join(text_parts)

        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            continue

        # Skip boilerplate
        if text.startswith("FICTITIOUS DOCUMENT"):
            continue

        if re.search(r"Page\s+\d+$", text, re.I):
            continue

        largest_font = max(font_sizes, default=body_size)

        # Classify text
        if largest_font >= body_size + 1.5:
            block_type = "heading"

        elif largest_font < body_size - 0.5:
            block_type = "note"

        else:
            block_type = "paragraph"

        blocks.append({
            "type": block_type,
            "text": text,
            "font_size": largest_font,
            "bold_start": " ".join(bold_parts),
            "page": page_number,
            "pages": [page_number],
            "y": y0
        })

    return blocks


def extract_document_blocks(doc, is_transcript=False):
    """Run table and text extraction on every page and return all blocks
    in reading order (sorted top to bottom within each page).
    Earnings-call transcripts skip table detection."""

    body_size = find_body_font_size(doc)

    all_blocks = []

    for page_number, page in enumerate(doc, start=1):

        # Extract tables first
        if is_transcript:
            table_blocks = []
        else:
            table_blocks = extract_tables(
                page,
                page_number
            )

        # Extract text
        text_blocks = extract_text_blocks(
            page,
            page_number,
            body_size,
            table_blocks,
            is_transcript
        )

        page_blocks = table_blocks + text_blocks

        # Sort by vertical position
        page_blocks.sort(
            key=lambda b: (
                b["bbox"][1]
                if b["type"] == "table"
                else b["y"]
            )
        )

        all_blocks.extend(page_blocks)

    return all_blocks


def merge_page_breaks(blocks):
    """Join content that was split by a page break.

    - a table continuing on the next page with the same number of columns
      is merged (its repeated header row is dropped)
    - a paragraph that does not end a sentence is joined with the first
      paragraph of the next page (unless that one starts with bold text)"""

    merged = []

    for block in blocks:

        if not merged:
            merged.append(block)
            continue

        previous = merged[-1]

        consecutive_pages = (
            block["page"] == previous["page"] + 1
        )

        # Merge tables
        if (
            previous["type"] == "table"
            and block["type"] == "table"
            and consecutive_pages
        ):

            if (
                len(previous["rows"][0])
                == len(block["rows"][0])
            ):

                previous["rows"].extend(
                    block["rows"][1:]
                )

                previous["pages"].extend(
                    block["pages"]
                )

                continue

        # Merge paragraphs
        if (
            previous["type"] == "paragraph"
            and block["type"] == "paragraph"
            and consecutive_pages
        ):

            ends_sentence = bool(
                re.search(
                    r"[.?!:]$",
                    previous["text"].rstrip()
                )
            )

            starts_with_bold = bool(
                block.get("bold_start")
            )

            if not ends_sentence and not starts_with_bold:

                previous["text"] += " " + block["text"]

                previous["pages"].extend(
                    block["pages"]
                )

                continue

        merged.append(block)

    return merged


def assign_heading_levels(blocks):
    """Give each heading a level based on font size:
    largest font = level 1, next = level 2, and so on."""

    sizes = sorted(
        {
            b["font_size"]
            for b in blocks
            if b["type"] == "heading"
        },
        reverse=True
    )

    levels = {
        size: index + 1
        for index, size in enumerate(sizes)
    }

    for block in blocks:

        if block["type"] == "heading":

            block["level"] = levels[block["font_size"]]

    return blocks


def build_sections(blocks):
    """Group blocks under their headings.
    Each section gets a breadcrumb path such as
    'Annual Report 2023 > Consolidated Income Statement'."""

    sections = []

    heading_path = []

    current_blocks = []

    for block in blocks:

        if block["type"] == "heading":

            if current_blocks:

                sections.append({
                    "section": " > ".join(heading_path),
                    "blocks": current_blocks.copy()
                })

                current_blocks = []

            level = block["level"]

            heading_path = heading_path[:level - 1]

            heading_path.append(block["text"])

        else:

            current_blocks.append(block)

    if current_blocks:

        sections.append({
            "section": " > ".join(heading_path),
            "blocks": current_blocks
        })

    return sections


def table_to_markdown(rows):
    """Convert table rows into a Markdown table, keeping the layout
    readable for the LLM."""

    if not rows:
        return ""

    header = [
        str(cell or "").strip()
        for cell in rows[0]
    ]

    output = []

    output.append(
        "| " + " | ".join(header) + " |"
    )

    output.append(
        "| " + " | ".join(["---"] * len(header)) + " |"
    )

    for row in rows[1:]:

        values = [
            str(cell or "").strip()
            for cell in row
        ]

        values += [""] * (len(header) - len(values))

        output.append(
            "| " + " | ".join(values[:len(header)]) + " |"
        )

    return "\n".join(output)


def table_row_sentences(rows):
    """Turn every table row into a plain sentence, e.g.
    'Revenue: FY2024: 3,396.8; FY2023: 3,250.5 (USD millions).'
    Rows with a label but no values are used as group names.
    Sentences embed much better than raw table cells."""

    if not rows:
        return ""

    headers = [
        str(cell or "").strip()
        for cell in rows[0]
    ]

    unit = headers[0]

    sentences = []

    group_name = ""

    for row in rows[1:]:

        values = [
            str(cell or "").strip()
            for cell in row
        ]

        values += [""] * (len(headers) - len(values))

        label = values[0]

        other_values = values[1:]

        if label and not any(other_values):

            group_name = label
            continue

        if not label:
            continue

        if group_name:
            label = group_name + " - " + label

        parts = []

        for column, value in zip(
            headers[1:],
            other_values
        ):

            if value:

                parts.append(
                    f"{column}: {value}"
                )

        if parts:

            sentence = (
                label + ": " + "; ".join(parts)
            )

            if unit:
                sentence += f" ({unit})"

            sentences.append(sentence + ".")

    return "\n".join(sentences)


def create_document_chunks(sections):
    """Create chunks for reports (non-transcripts).

    - every table becomes its own chunk (Markdown + row sentences),
      with a note directly below it attached
    - paragraphs of a section are packed together up to MAX_TOKENS,
      each chunk starting with its section heading"""

    chunks = []

    for section in sections:

        blocks = section["blocks"]

        narrative_blocks = []

        i = 0

        while i < len(blocks):

            block = blocks[i]

            # Table chunk
            if block["type"] == "table":

                markdown = table_to_markdown(
                    block["rows"]
                )

                sentences = table_row_sentences(
                    block["rows"]
                )

                content = markdown + "\n\n" + sentences

                pages = list(block["pages"])

                # Attach following note
                if (
                    i + 1 < len(blocks)
                    and blocks[i + 1]["type"] == "note"
                ):

                    note = blocks[i + 1]

                    content += "\n\nNote: " + note["text"]

                    pages.extend(note["pages"])

                    i += 1

                chunks.append({
                    "content": content,
                    "section": section["section"],
                    "content_type": "table",
                    "pages": sorted(set(pages))
                })

            else:

                narrative_blocks.append(block)

            i += 1

        # Group paragraphs into narrative chunks
        current_text = []

        current_pages = []

        for block in narrative_blocks:

            text = block["text"]

            combined = "\n\n".join(
                current_text + [text]
            )

            if (
                current_text
                and count_tokens(combined) > MAX_TOKENS
            ):

                chunks.append({
                    "content": (
                        "### " + section["section"]
                        + "\n\n"
                        + "\n\n".join(current_text)
                    ),
                    "section": section["section"],
                    "content_type": "narrative",
                    "pages": sorted(set(current_pages))
                })

                current_text = []
                current_pages = []

            current_text.append(text)

            current_pages.extend(block["pages"])

        if current_text:

            chunks.append({
                "content": (
                    "### " + section["section"]
                    + "\n\n"
                    + "\n\n".join(current_text)
                ),
                "section": section["section"],
                "content_type": "narrative",
                "pages": sorted(set(current_pages))
            })

    return chunks


def merge_small_chunks(chunks):
    """Merge narrative chunks shorter than MIN_TOKENS into the previous
    narrative chunk, if both share the same top-level section and the
    result stays within MAX_TOKENS. Avoids tiny chunks with little meaning."""

    result = []

    for chunk in chunks:

        tokens = count_tokens(chunk["content"])

        if (
            chunk["content_type"] == "narrative"
            and tokens < MIN_TOKENS
        ):

            previous_index = None

            for i in range(len(result) - 1, -1, -1):

                if result[i]["content_type"] == "narrative":

                    previous_index = i
                    break

            if previous_index is not None:

                previous = result[previous_index]

                combined = (
                    previous["content"]
                    + "\n\n"
                    + chunk["content"]
                )

                same_parent = (
                    previous["section"].split(" > ")[0]
                    == chunk["section"].split(" > ")[0]
                )

                if (
                    same_parent
                    and count_tokens(combined) <= MAX_TOKENS
                ):

                    previous["content"] = combined

                    previous["section"] += (
                        " > "
                        + chunk["section"].split(" > ")[-1]
                    )

                    previous["pages"] = sorted(
                        set(
                            previous["pages"]
                            + chunk["pages"]
                        )
                    )

                    continue

        result.append(chunk)

    return result


def extract_speaker_turns(blocks):
    """Split an earnings-call transcript into speaker turns.
    A turn starts with a bold 'Name (Role): text' line; following
    paragraphs without a speaker are added to the current turn."""

    turns = []

    pattern = re.compile(
        r"^(.+?)\s*\((.*?)\)\s*:\s*(.*)$"
    )

    for block in blocks:

        if block["type"] != "paragraph":
            continue

        text = block["text"]

        match = pattern.match(text)

        if block.get("bold_start") and match:

            speaker = match.group(1).strip()

            role = match.group(2).strip()

            spoken_text = match.group(3).strip()

            turns.append({
                "speaker": speaker,
                "role": role,
                "text": spoken_text,
                "pages": list(block["pages"])
            })

        elif turns:

            turns[-1]["text"] += " " + text

            turns[-1]["pages"].extend(
                block["pages"]
            )

    return turns


def create_transcript_chunks(turns):
    """Create chunks for an earnings call.

    - Prepared remarks: one chunk per speaker, split at MAX_TOKENS
    - Q&A (starts when the operator mentions 'question'): each analyst
      question is grouped with the management answers that follow it
    Operator lines are dropped."""

    chunks = []

    current_turns = []

    segment = "prepared"

    def save_chunk():

        if not current_turns:
            return

        content = "\n".join(
            f"{t['speaker']} ({t['role']}): {t['text']}"
            for t in current_turns
        )

        speakers = list(dict.fromkeys(
            t["speaker"] for t in current_turns
        ))

        pages = sorted(set(
            page
            for t in current_turns
            for page in t["pages"]
        ))

        chunks.append({
            "content": content,
            "section": (
                "Prepared remarks"
                if segment == "prepared"
                else "Q&A"
            ),
            "content_type": (
                "narrative"
                if segment == "prepared"
                else "qa"
            ),
            "pages": pages,
            "speakers": speakers,
            "segment": segment
        })

    for turn in turns:

        speaker = turn["speaker"]

        role = turn["role"]

        if speaker.lower() == "operator":

            if "question" in turn["text"].lower():

                save_chunk()

                current_turns = []

                segment = "qa"

            continue

        if segment == "prepared":

            if current_turns:

                last_speaker = current_turns[-1]["speaker"]

                combined = " ".join(
                    t["text"] for t in current_turns
                ) + " " + turn["text"]

                if (
                    speaker != last_speaker
                    or count_tokens(combined) > MAX_TOKENS
                ):

                    save_chunk()

                    current_turns = []

            current_turns.append(turn)

        else:

            is_analyst = (
                role.lower() != "investor relations"
            )

            if is_analyst:

                save_chunk()

                current_turns = [turn]

            else:

                current_turns.append(turn)

    save_chunk()

    return chunks


def save_chunks(chunks, metadata, filename):
    """Append the chunks of one document to chunks.jsonl.

    Each record has:
      id       - '<file name>_<n>'
      text     - context prefix + content (this is what gets embedded)
      content  - the chunk itself
      metadata - document metadata + section, type, pages, tokens
                 (and speakers/segment for transcripts)"""

    with open(
        CHUNKS_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        for index, chunk in enumerate(chunks, start=1):

            chunk_text = chunk["content"]

            context = (
                f"{metadata['company']} - "
                f"{metadata['label']} - "
                f"{chunk['section']}"
            )

            record = {
                "id": f"{filename}_{index}",

                "text": context + ": " + chunk_text,

                "content": chunk_text,

                "metadata": {
                    **metadata,
                    "section": chunk["section"],
                    "content_type": chunk["content_type"],
                    "pages": chunk["pages"],
                    "tokens": count_tokens(chunk_text)
                }
            }

            if "speakers" in chunk:

                record["metadata"]["speakers"] = (
                    chunk["speakers"]
                )

                record["metadata"]["segment"] = (
                    chunk["segment"]
                )

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def process_document(file_path):
    """Full chunking pipeline for one PDF:
    metadata -> blocks -> merge page breaks -> chunks -> save.
    Transcripts are chunked by speaker turns, other documents by sections."""

    print("\nProcessing:", file_path)

    metadata = get_metadata(file_path)

    doc = fitz.open(file_path)

    is_transcript = (
        metadata["doc_type"] == "earnings_call"
    )

    blocks = extract_document_blocks(
        doc,
        is_transcript
    )

    blocks = merge_page_breaks(blocks)

    if is_transcript:

        turns = extract_speaker_turns(blocks)

        chunks = create_transcript_chunks(turns)

    else:

        blocks = assign_heading_levels(blocks)

        sections = build_sections(blocks)

        chunks = create_document_chunks(sections)

        chunks = merge_small_chunks(chunks)

    save_chunks(
        chunks,
        metadata,
        Path(file_path).stem
    )

    # Print chunk details
    for index, chunk in enumerate(chunks, start=1):

        print(
            f"Chunk {index} | "
            f"Type: {chunk['content_type']} | "
            f"Section: {chunk['section']} | "
            f"Pages: {chunk['pages']} | "
            f"Tokens: {count_tokens(chunk['content'])}"
        )

    doc.close()

    print("Completed:", file_path)


def run_chunking():
    """Step 1: clear chunks.jsonl, then chunk every PDF in FOLDERS.
    An error in one file is printed and the rest continue."""

    # Clear previous output
    open(
        CHUNKS_FILE,
        "w",
        encoding="utf-8"
    ).close()

    files = collect_files()

    print("Total PDF files:", len(files))

    for file_path in files:

        try:

            process_document(file_path)

        except Exception as error:

            print("Error:", file_path, error)

    print("\nChunking completed!")

    print("Output:", CHUNKS_FILE)


# ============================================================
# Part 2 - FAISS vector store
# ============================================================

def load_chunks(path=CHUNKS_FILE):
    """Read chunks.jsonl and return the list of chunk records."""

    chunks = []

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if line:
                chunks.append(json.loads(line))

    return chunks


def embed_texts(texts):
    """Convert texts into vectors with the OpenAI embedding model.
    Sends BATCH_SIZE texts per request and L2-normalizes the vectors
    so that FAISS inner product equals cosine similarity."""

    vectors = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        vectors.extend(item.embedding for item in response.data)

        print(f"Embedded {min(start + BATCH_SIZE, len(texts))}/{len(texts)}")

    vectors = np.array(vectors, dtype="float32")

    # Normalize so inner product = cosine similarity
    faiss.normalize_L2(vectors)

    return vectors


def build_index():
    """Step 2: embed every chunk and store the vectors in a FAISS
    IndexFlatIP (exact search). Saves the index and the chunk records;
    row i of the index corresponds to chunk i of the metadata file."""

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    texts = [chunk[EMBED_FIELD] for chunk in chunks]

    vectors = embed_texts(texts)

    index = faiss.IndexFlatIP(vectors.shape[1])

    index.add(vectors)

    os.makedirs(INDEX_DIR, exist_ok=True)

    faiss.write_index(index, INDEX_FILE)

    # Row i in the index corresponds to chunks[i]
    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print("Vectors stored:", index.ntotal)
    print("Dimension:", index.d)
    print("Index:", INDEX_FILE)
    print("Metadata:", METADATA_FILE)


def load_index():
    """Load the saved FAISS index and its chunk records from disk."""

    index = faiss.read_index(INDEX_FILE)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return index, chunks


def search(query, top_k=5, index=None, chunks=None):
    """Step 3: embed the query and return the top_k most similar chunks
    with their cosine score, id, content and metadata.
    Pass index/chunks to avoid reloading them on every call."""

    if index is None or chunks is None:
        index, chunks = load_index()

    query_vector = embed_texts([query])

    scores, ids = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], ids[0]):

        if idx == -1:
            continue

        chunk = chunks[idx]

        results.append({
            "score": float(score),
            "id": chunk["id"],
            "content": chunk["content"],
            "metadata": chunk["metadata"]
        })

    return results


def print_results(results):
    """Print search results: score, chunk id, document label, pages
    and the first 300 characters of the chunk."""

    for result in results:

        meta = result["metadata"]

        print(
            f"\nScore: {result['score']:.4f} | "
            f"{result['id']} | "
            f"{meta['label']} | "
            f"Pages: {meta['pages']}"
        )

        print(result["content"][:300])


# ============================================================
# Main
# ============================================================

def main():
    """Run the pipeline. With --search-only, skip chunking and indexing
    and query the saved index. Any other arguments form the test query."""

    args = sys.argv[1:]

    search_only = "--search-only" in args

    args = [a for a in args if a != "--search-only"]

    query = (
        " ".join(args)
        if args
        else "What was the total revenue?"
    )

    if not search_only:

        run_chunking()

        print()

        build_index()

    print("\nQuery:", query)

    print_results(search(query, top_k=3))


if __name__ == "__main__":
    main()
