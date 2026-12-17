"""Build and query a persistent Chroma vector store for the PDF chunks.

Run from any working directory with:
    python Source_Code/rag/build_vector_store.py
"""

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import AI_Chatbot as chunker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTOR_STORE_DIR = Path(__file__).resolve().parent / "vector_store"
DEFAULT_COLLECTION = "financial_documents"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Read and validate the chunker JSONL output."""
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunk file does not exist: {chunks_path}")

    with chunks_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {chunks_path} at line {line_number}: {error}"
                ) from error

            chunk_id = record.get("id")
            text = record.get("text")
            metadata = record.get("metadata")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError(f"Missing chunk id at line {line_number}")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk id {chunk_id!r}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing chunk text at line {line_number}")
            if not isinstance(metadata, dict) or not metadata.get("source_file"):
                raise ValueError(f"Missing source_file metadata at line {line_number}")

            seen_ids.add(chunk_id)
            records.append(record)

    if not records:
        raise ValueError(f"No usable chunks found in {chunks_path}")

    expected_sources = {
        path.resolve().relative_to(PROJECT_ROOT).as_posix()
        for path in chunker.collect_files()
    }
    indexed_sources = {
        record["metadata"]["source_file"] for record in records
    }
    missing_sources = sorted(expected_sources - indexed_sources)
    if missing_sources:
        missing = ", ".join(missing_sources)
        raise ValueError(
            "Some PDFs did not produce chunks; refusing to build a partial index: "
            f"{missing}"
        )

    return records


def chroma_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata to Chroma's supported scalar metadata values."""
    result: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        else:
            result[key] = json.dumps(value, ensure_ascii=False)
    return result


def make_embedding_function(model_name: str, device: str):
    """Create the explicit, normalized Sentence Transformers embedding model."""
    return SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device=device,
        normalize_embeddings=True,
    )


def build_index(
    records: list[dict[str, Any]],
    collection_name: str,
    model_name: str,
    device: str,
    batch_size: int,
) -> None:
    """Rebuild the persistent collection from the validated chunk records."""
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))

    existing_collections = {
        getattr(collection, "name", collection)
        for collection in client.list_collections()
    }
    if collection_name in existing_collections:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=make_embedding_function(model_name, device),
        metadata={"hnsw:space": "cosine", "embedding_model": model_name},
    )

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        collection.upsert(
            ids=[record["id"] for record in batch],
            documents=[record["text"] for record in batch],
            metadatas=[chroma_metadata(record["metadata"]) for record in batch],
        )
        print(f"Embedded and stored {min(start + len(batch), len(records))}/{len(records)} chunks")

    print(f"Vector store: {VECTOR_STORE_DIR}")
    print(f"Collection: {collection_name}")
    print(f"Chunks indexed: {collection.count()}")
    print(f"Embedding model: {model_name}")


def search_index(
    query: str,
    collection_name: str,
    model_name: str,
    device: str,
    top_k: int,
) -> None:
    """Run a nearest-neighbor retrieval smoke test against the saved index."""
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    collection = client.get_collection(
        name=collection_name,
        embedding_function=make_embedding_function(model_name, device),
    )
    result_count = collection.count()
    if result_count == 0:
        raise ValueError(f"Collection {collection_name!r} contains no chunks")
    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, result_count),
        include=["documents", "metadatas", "distances"],
    )

    for rank, (text, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        pages = metadata.get("pages", "[]")
        print(
            f"\n{rank}. distance={distance:.4f} | "
            f"{metadata.get('source_file')} | pages={pages} | "
            f"{metadata.get('section')}"
        )
        print(text[:900])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk project PDFs, embed them, and store them in Chroma."
    )
    parser.add_argument(
        "--collection", default=DEFAULT_COLLECTION,
        help=f"Chroma collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
        help=f"Sentence Transformers model (default: {DEFAULT_EMBEDDING_MODEL})",
    )
    parser.add_argument(
        "--device", default="cpu",
        help="Embedding device, such as cpu or cuda (default: cpu)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Number of chunks to embed per batch (default: 64)",
    )
    parser.add_argument(
        "--query", help="Search an existing index instead of rebuilding it",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of search results (default: 5)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.top_k < 1:
        raise SystemExit("--batch-size and --top-k must be positive integers")

    if args.query:
        search_index(
            args.query,
            args.collection,
            args.embedding_model,
            args.device,
            args.top_k,
        )
        return

    chunker.run_chunking()
    records = load_chunks(chunker.CHUNKS_FILE)
    build_index(
        records,
        args.collection,
        args.embedding_model,
        args.device,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
