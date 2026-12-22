
import argparse
import hashlib
from pathlib import Path

from src.ingestion.document_loader import load_document
from src.ingestion.text_chunker import chunk_text
from src.retrieval.chroma_store import ChromaStore


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def create_chunk_id(
    source_path: str,
    page: int | None,
    chunk_index: int,
    content: str,
) -> str:
    identity = (
        f"{source_path}|{page}|{chunk_index}|{content}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def ingest_file(
    file_path: Path,
    store: ChromaStore,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> int:
    source_path = str(file_path.resolve())
    records = load_document(file_path)

    chunks_to_store = []

    for record in records:
        content_chunks = chunk_text(
            record["content"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_index, content in enumerate(content_chunks):
            chunk_id = create_chunk_id(
                source_path,
                record["page"],
                chunk_index,
                content,
            )

            chunks_to_store.append({
                "id": chunk_id,
                "content": content,
                "metadata": {
                    "source_name": file_path.name,
                    "source_path": source_path,
                    "file_type": file_path.suffix.lower(),
                    "page": record["page"],
                    "chunk_index": chunk_index,
                },
            })

    return store.add_chunks(chunks_to_store)


def ingest_directory(
    directory: str = "documents",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> dict:
    input_directory = Path(directory)

    if not input_directory.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_directory}"
        )

    store = ChromaStore()

    files = sorted(
        path
        for path in input_directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    summary = {
        "files_found": len(files),
        "files_processed": 0,
        "failed_files": 0,
        "chunks_added": 0,
        "errors": [],
    }

    for file_path in files:
        try:
            count = ingest_file(
                file_path,
                store,
                chunk_size,
                chunk_overlap,
            )

            summary["files_processed"] += 1
            summary["chunks_added"] += count

            print(f"[SUCCESS] {file_path.name}: {count} chunks")

        except Exception as error:
            summary["failed_files"] += 1
            summary["errors"].append({
                "file": str(file_path),
                "error": str(error),
            })

            print(f"[ERROR] {file_path.name}: {error}")

    summary["indexed_documents"] = store.collection.count()

    print("\n========== INGESTION SUMMARY ==========")
    for key, value in summary.items():
        if key != "errors":
            print(f"{key}: {value}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest PDF, TXT and DOCX files into ResearchIQ."
    )
    parser.add_argument(
        "--directory",
        default="documents",
        help="Directory containing documents.",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)

    args = parser.parse_args()

    ingest_directory(
        directory=args.directory,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
