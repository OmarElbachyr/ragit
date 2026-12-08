from pathlib import Path

from ragit.benchmark import run_benchmark
from ragit.chunking import ChunkingConfig
from ragit.data import initialize_collection
from ragit.evaluation import EvaluationConfig
from ragit.experiment import ExperimentConfig
from ragit.indexing import IndexingConfig
from ragit.parsing import ParsingConfig
from ragit.retrieval import RetrievalConfig


# ============================================================
# Configuration
# ============================================================

DATASET_ROOT = Path("data/vidore-v3/computer_science")

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"

CHUNK_SIZE = 512


# ============================================================
# Collection
# ============================================================

collection = initialize_collection(
    pdfs_path=DATASET_ROOT / "pdfs",
    corpus_path=DATASET_ROOT / "corpus.jsonl",
    documents_metadata_path=DATASET_ROOT / "documents_metadata.jsonl",
    queries_path=DATASET_ROOT / "queries.jsonl",
    qrels_path=DATASET_ROOT / "qrels.tsv",
)


# ============================================================
# Shared configuration
# ============================================================

parsing = ParsingConfig(
    parser_name="pymupdf4llm",
    output_format="markdown",
    options={"use_ocr": True},
)

indexing = IndexingConfig(
    index_type="dense",
    model_name=MODEL_NAME,
    options={"batch_size": 4, "show_progress_bar": True}
)

retrieval = RetrievalConfig(
    top_k=100,
    aggregation="max",
)

evaluation = EvaluationConfig(
    metrics=["nDCG", "Recall"],
    k=[10],
)


# ============================================================
# Chunking configurations
# ============================================================

# page_chunking = ChunkingConfig(
#     chunker_name="page",
# )

# token_chunking = ChunkingConfig(
#     chunker_name="token",
#     options={
#         "tokenizer": "character",
#         "chunk_size": CHUNK_SIZE,
#         "chunk_overlap": 0,
#     },
# )

recursive_chunking_256 = ChunkingConfig(
    chunker_name="recursive",
    options={
        "tokenizer": "character",
        "chunk_size": 256,
    },
)
recursive_chunking_1024 = ChunkingConfig(
    chunker_name="recursive",
    options={
        "tokenizer": "character",
        "chunk_size": 1024,
    },
)


# ============================================================
# Experiments
# ============================================================

experiments = {
    # "page": ExperimentConfig(
    #     parsing=parsing,
    #     chunking=page_chunking,
    #     indexing=indexing,
    #     retrieval=retrieval,
    #     evaluation=evaluation,
    # ),
    # "token-512": ExperimentConfig(
    #     parsing=parsing,
    #     chunking=token_chunking,
    #     indexing=indexing,
    #     retrieval=retrieval,
    #     evaluation=evaluation,
    # ),
    "recursive-256": ExperimentConfig(
        parsing=parsing,
        chunking=recursive_chunking_256,
        indexing=indexing,
        retrieval=retrieval,
        evaluation=evaluation,
    ),
    "recursive-1024": ExperimentConfig(
        parsing=parsing,
        chunking=recursive_chunking_1024,
        indexing=indexing,
        retrieval=retrieval,
        evaluation=evaluation,
    ),
}


# ============================================================
# Run benchmark
# ============================================================

result = run_benchmark(
    collection=collection,
    experiments=experiments,
    overwrite_parsing=False,
)

print(result.results_table)
