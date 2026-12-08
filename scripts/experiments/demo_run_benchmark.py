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
# Collection
# ============================================================
DATASET_ROOT = Path("data/experiments_bench")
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
    model_name="Qwen/Qwen3-Embedding-0.6B",
    options={
        "device": "cuda:1",
        "batch_size": 4,
        "show_progress_bar": True,
    },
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

chunking_512 = ChunkingConfig(
    chunker_name="token",
    options={
        "tokenizer": "character",
        "chunk_size": 512,
        "chunk_overlap": 0,
    },
)

chunking_1024 = ChunkingConfig(
    chunker_name="token",
    options={
        "tokenizer": "character",
        "chunk_size": 1024,
        "chunk_overlap": 0,
    },
)


# ============================================================
# Experiments
# ============================================================

experiments = {
    "token-512": ExperimentConfig(
        parsing=parsing,
        chunking=chunking_512,
        indexing=indexing,
        retrieval=retrieval,
        evaluation=evaluation,
    ),
    "token-1024": ExperimentConfig(
        parsing=parsing,
        chunking=chunking_1024,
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
