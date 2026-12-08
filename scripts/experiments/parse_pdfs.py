"""Parse the downloaded ViDoRe-v3 PDF collections.

Edit the configuration variables below, then run from the repository root:

    python scripts/experiments/parse_pdfs.py

Each dataset is initialized as an independent RAGit collection at
``data/vidore-v3/<dataset>/pdfs``. Parsed pages are persisted beneath that
collection's ``pdfs/.ragit/parsing/`` directory.
"""

from __future__ import annotations

from pathlib import Path

from ragit.data import initialize_collection
from ragit.parsing import ParsingConfig, parse_document


DATASETS_ROOT = Path("data/vidore-v3")

# Set to an empty tuple to parse every dataset containing a pdfs/ directory.
DATASET_NAMES = (
    "computer_science",
    "industrial",
    "finance_fr",
)
PARSER_NAME = "marker"
OUTPUT_FORMAT = "markdown"
# This forces full-page OCR in every currently supported adapter.
USE_OCR = True
OVERWRITE = True
# Parse this many pages per dataset while testing. Set to None for every page.
LIMIT = None


def dataset_directories() -> list[Path]:
    """Resolve configured datasets, or discover all downloaded datasets."""
    if DATASET_NAMES:
        directories = [DATASETS_ROOT / name for name in DATASET_NAMES]
    elif DATASETS_ROOT.exists():
        directories = sorted(
            path for path in DATASETS_ROOT.iterdir()
            if path.is_dir() and (path / "pdfs").is_dir()
        )
    else:
        directories = []

    missing = [path for path in directories if not (path / "pdfs").is_dir()]
    if missing:
        missing_names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Dataset PDF directory not found: {missing_names}")

    if not directories:
        raise FileNotFoundError(
            f"No datasets with a pdfs/ directory found under {DATASETS_ROOT}."
        )

    return directories


def main() -> None:
    """Initialize and parse each requested ViDoRe-v3 PDF collection."""
    if PARSER_NAME == "marker" and OUTPUT_FORMAT != "markdown":
        raise ValueError("The marker parser supports only markdown output.")

    config = ParsingConfig(
        parser_name=PARSER_NAME,
        output_format=OUTPUT_FORMAT,
        options={"use_ocr": True} if USE_OCR else {},
    )

    dataset_paths = dataset_directories()
    summaries = []
    for dataset_index, dataset_path in enumerate(dataset_paths, start=1):
        pdfs_path = dataset_path / "pdfs"
        collection = initialize_collection(pdfs_path)
        total_pages = len(collection.pages)
        selected_pages = min(LIMIT, total_pages) if LIMIT is not None else total_pages
        print(
            f"[{dataset_index}/{len(dataset_paths)}] Parsing "
            f"{dataset_path.name} ({selected_pages}/{total_pages} pages)..."
        )

        selected_source_pages = collection.pages[:LIMIT]
        if LIMIT is None:
            selected_source_pages = collection.pages

        parsed_pages = []
        completed_pages = 0

        page_ids_by_document = {}
        for page in selected_source_pages:
            page_ids_by_document.setdefault(page.doc_id, set()).add(
                page.page_id
            )

        for document_id, page_ids in page_ids_by_document.items():
            result = parse_document(
                collection=collection,
                doc_id=document_id,
                config=config,
                overwrite=OVERWRITE,
                page_ids=page_ids,
            )
            parsed_pages.extend(result.pages)
            completed_pages += len(page_ids)
            print(
                f"    {dataset_path.name}: "
                f"{completed_pages}/{selected_pages} pages"
            )

        successful = sum(page.status.value == "success" for page in parsed_pages)
        empty = sum(page.status.value == "empty" for page in parsed_pages)
        failed = sum(page.status.value == "failed" for page in parsed_pages)
        document_durations = {
            page.doc_id: page.metadata["parser_duration_seconds"]
            for page in parsed_pages
            if "parser_duration_seconds" in page.metadata
        }
        parser_duration = sum(document_durations.values())
        throughput = (
            len(parsed_pages) / parser_duration
            if parser_duration > 0
            else 0.0
        )
        average_page_duration = (
            parser_duration / len(parsed_pages)
            if parsed_pages
            else 0.0
        )
        summaries.append(
            (
                dataset_path.name,
                len(parsed_pages),
                total_pages,
                successful,
                empty,
                failed,
                parser_duration,
                throughput,
                average_page_duration,
            )
        )

    print(
        f"Parser: {PARSER_NAME} | format: {OUTPUT_FORMAT} | "
        f"OCR: {'on' if USE_OCR else 'off'}"
    )
    print(
        f"{'Dataset':<20} {'Pages':>10} {'Success':>8} {'Empty':>6} "
        f"{'Failed':>7} {'Time':>8} {'Pages/s':>8} {'Avg s/page':>10}"
    )
    for (
        dataset_name,
        parsed_pages,
        total_pages,
        successful,
        empty,
        failed,
        parser_duration,
        throughput,
        average_page_duration,
    ) in summaries:
        print(
            f"{dataset_name:<20} {parsed_pages:>4}/{total_pages:<5} "
            f"{successful:>8} {empty:>6} {failed:>7} "
            f"{parser_duration:>7.2f}s {throughput:>8.2f} "
            f"{average_page_duration:>9.2f}s"
        )


if __name__ == "__main__":
    main()
