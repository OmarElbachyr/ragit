#!/usr/bin/env python3
"""Print a compact report from one persisted RAGit benchmark.

Pass a benchmark artifact directory (or its results.json). When omitted, the
newest completed benchmark under the paper dataset is selected.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAGIT_ROOT = (
    PROJECT_ROOT / "data" / "vidore-v3" / "computer_science" / "pdfs" / ".ragit"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize a saved RAGit benchmark and its referenced artifacts."
    )
    parser.add_argument(
        "benchmark",
        nargs="?",
        help=(
            "Benchmark directory, benchmark results.json, or benchmark hash. "
            "Defaults to the newest completed paper benchmark."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read JSON artifact {path}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise TypeError("record is not a JSON object")
                records.append(value)
    except (OSError, json.JSONDecodeError, TypeError) as error:
        raise RuntimeError(
            f"Could not read JSONL artifact {path} at line "
            f"{locals().get('line_number', '?')}: {error}"
        ) from error
    return records


def select_benchmark(value: str | None) -> tuple[Path, bool]:
    benchmarks_root = DEFAULT_RAGIT_ROOT / "benchmarks"
    if value:
        supplied = Path(value).expanduser()
        candidates = [supplied]
        if not supplied.is_absolute():
            candidates.extend([PROJECT_ROOT / supplied, benchmarks_root / supplied])
        for candidate in candidates:
            if candidate.is_file() and candidate.name == "results.json":
                return candidate.resolve().parent, False
            if candidate.is_dir() and (candidate / "results.json").is_file():
                return candidate.resolve(), False
        raise RuntimeError(
            f"Benchmark {value!r} is not a directory containing results.json, "
            "a results.json file, or a known benchmark hash."
        )

    completed = list(benchmarks_root.glob("*/results.json"))
    if not completed:
        raise RuntimeError(f"No completed benchmarks found under {benchmarks_root}.")
    newest = max(completed, key=lambda path: path.stat().st_mtime)
    return newest.resolve().parent, True


def resolve_artifact(
    reference: dict[str, Any], *, ragit_root: Path, stage: str
) -> Path:
    raw_path = reference.get("output_path")
    config_hash = reference.get("config_hash")
    if not isinstance(raw_path, str) or not isinstance(config_hash, str):
        raise TypeError(f"Invalid {stage} artifact reference: {reference!r}")

    stored = Path(raw_path).expanduser()
    candidates = [stored] if stored.is_absolute() else [PROJECT_ROOT / stored, stored]
    for candidate in candidates:
        if candidate.is_dir() and candidate.name == config_hash:
            return candidate.resolve()

    matches = [path for path in (ragit_root / stage).glob(f"**/{config_hash}") if path.is_dir()]
    if len(matches) == 1:
        return matches[0].resolve()
    raise RuntimeError(
        f"Could not resolve {stage} artifact {config_hash} from stored path {raw_path!r}."
    )


def percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def count_nonempty_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def human_size(byte_count: int) -> str:
    value = float(byte_count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    raise AssertionError("unreachable")


def format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def print_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> None:
    materialized = [[format_value(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in materialized:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in materialized:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def faiss_shape(index_path: Path) -> tuple[int | None, int | None]:
    if not index_path.is_file():
        return None, None
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError:
        return None, None
    index = faiss.read_index(str(index_path))
    return int(index.ntotal), int(index.d)


def short_options(options: dict[str, Any]) -> str:
    if not options:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in sorted(options.items()))


def main() -> int:
    args = parse_args()
    benchmark_dir, auto_selected = select_benchmark(args.benchmark)
    ragit_root = benchmark_dir.parent.parent
    benchmark_results = load_json(benchmark_dir / "results.json")
    benchmark_config = load_json(benchmark_dir / "config.json")

    result_entries = benchmark_results.get("experiments", [])
    if not isinstance(result_entries, list) or not result_entries:
        raise RuntimeError("Benchmark results contain no experiments.")

    experiments: list[dict[str, Any]] = []
    for entry in result_entries:
        label = entry.get("label")
        experiment_hash = entry.get("experiment_hash")
        if not isinstance(label, str) or not isinstance(experiment_hash, str):
            raise TypeError(f"Invalid benchmark experiment entry: {entry!r}")
        experiment_dir = ragit_root / "experiments" / experiment_hash
        manifest = load_json(experiment_dir / "result.json")
        config = load_json(experiment_dir / "config.json")
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            raise TypeError(f"Experiment {label!r} has no artifact references.")
        resolved = {
            stage: resolve_artifact(artifacts[stage], ragit_root=ragit_root, stage=stage)
            for stage in ("parsing", "chunking", "indexing", "retrieval", "evaluation")
        }
        experiments.append(
            {
                "label": label,
                "hash": experiment_hash,
                "dir": experiment_dir,
                "manifest": manifest,
                "config": config,
                "artifacts": resolved,
            }
        )

    selection = " (newest completed; auto-selected)" if auto_selected else ""
    print(f"Benchmark: {benchmark_dir}{selection}")
    print(f"Benchmark hash: {benchmark_dir.name}")

    print("\nDataset")
    parsing_records = load_jsonl(experiments[0]["artifacts"]["parsing"] / "pages.jsonl")
    statuses = Counter(str(record.get("status", "unknown")) for record in parsing_records)
    documents_path = ragit_root / "documents_metadata.jsonl"
    queries_path = ragit_root / "queries.jsonl"
    qrels_path = ragit_root / "qrels.tsv"
    dataset_rows = [
        ("Documents", count_nonempty_lines(documents_path)),
        ("Parsed pages", len(parsing_records)),
        ("Successful / empty / failed pages", f"{statuses['success']} / {statuses['empty']} / {statuses['failed']}"),
        ("Queries", count_nonempty_lines(queries_path)),
        ("Qrels rows", max(0, count_nonempty_lines(qrels_path) - 1)),
    ]
    print_table(["Item", "Value"], dataset_rows)

    print("\nConfiguration")
    config_rows = []
    for experiment in experiments:
        config = experiment["config"]
        chunking = config["chunking"]
        indexing = config["indexing"]
        retrieval = config["retrieval"]
        config_rows.append(
            (
                experiment["label"],
                chunking["chunker_name"],
                short_options(chunking.get("options", {})),
                indexing["model_name"],
                indexing.get("options", {}).get("batch_size", 32),
                retrieval["top_k"],
                retrieval["aggregation"],
            )
        )
    print_table(
        ["Experiment", "Chunker", "Chunk options", "Model", "Batch", "Top-k", "Aggregation"],
        config_rows,
    )

    print("\nArtifact statistics")
    artifact_rows = []
    for experiment in experiments:
        artifacts = experiment["artifacts"]
        chunks = load_jsonl(artifacts["chunking"] / "chunks.jsonl")
        lengths = [len(str(chunk.get("content", ""))) for chunk in chunks]
        page_ids = {
            page_id
            for chunk in chunks
            for page_id in chunk.get("page_ids", [])
        }
        page_associations = sum(len(chunk.get("page_ids", [])) for chunk in chunks)

        index_file = artifacts["indexing"] / "index.faiss"
        vector_count, dimension = faiss_shape(index_file)
        if vector_count is None:
            vector_count = count_nonempty_lines(artifacts["indexing"] / "chunks.jsonl")

        retrieval = load_json(artifacts["retrieval"] / "results.json")
        query_results = retrieval.get("queries", [])
        pages = [page for query in query_results for page in query.get("pages", [])]
        pages_per_query = len(pages) / len(query_results) if query_results else 0.0
        contributors_per_page = (
            sum(len(page.get("chunks", [])) for page in pages) / len(pages)
            if pages
            else 0.0
        )
        artifact_rows.append(
            (
                experiment["label"],
                len(chunks),
                min(lengths, default=0),
                statistics.fmean(lengths) if lengths else 0.0,
                statistics.median(lengths) if lengths else 0.0,
                percentile(lengths, 0.95),
                max(lengths, default=0),
                page_associations / len(page_ids) if page_ids else 0.0,
                vector_count,
                dimension,
                human_size(index_file.stat().st_size) if index_file.is_file() else "n/a",
                pages_per_query,
                contributors_per_page,
            )
        )
    print_table(
        [
            "Experiment", "Chunks", "Min", "Mean chars", "Median", "P95", "Max",
            "Chunks/page", "Vectors", "Dim", "Index", "Pages/query", "Chunks/result",
        ],
        artifact_rows,
    )

    evaluation_by_label: dict[str, dict[str, Any]] = {}
    for experiment in experiments:
        evaluation_by_label[experiment["label"]] = load_json(
            experiment["artifacts"]["evaluation"] / "results.json"
        )

    baseline_label = experiments[0]["label"]
    baseline = evaluation_by_label[baseline_label]
    baseline_per_query = {
        int(record["query_id"]): record["metrics"]
        for record in baseline.get("per_query", [])
    }
    metric_names = [
        f"{metric}@{cutoff}"
        for metric in benchmark_config.get("evaluation", {}).get("metrics", [])
        for cutoff in benchmark_config.get("evaluation", {}).get("k", [])
    ]
    if not metric_names:
        metric_names = list(baseline.get("aggregate", {}))

    print(f"\nQuality (baseline: {baseline_label})")
    quality_rows = []
    changes: list[tuple[str, str, int, float, int, float]] = []
    for experiment in experiments:
        label = experiment["label"]
        evaluation = evaluation_by_label[label]
        current_per_query = {
            int(record["query_id"]): record["metrics"]
            for record in evaluation.get("per_query", [])
        }
        for metric in metric_names:
            aggregate = float(evaluation["aggregate"][metric])
            baseline_aggregate = float(baseline["aggregate"][metric])
            delta = aggregate - baseline_aggregate
            delta_percent = (100.0 * delta / baseline_aggregate) if baseline_aggregate else None
            values = [float(metrics[metric]) for metrics in current_per_query.values()]
            differences = {
                query_id: float(metrics[metric]) - float(baseline_per_query[query_id][metric])
                for query_id, metrics in current_per_query.items()
                if query_id in baseline_per_query
            }
            tolerance = 1e-12
            wins = sum(value > tolerance for value in differences.values())
            losses = sum(value < -tolerance for value in differences.values())
            ties = len(differences) - wins - losses
            quality_rows.append(
                (
                    label,
                    metric,
                    aggregate,
                    delta,
                    f"{delta_percent:+.2f}%" if delta_percent is not None else "n/a",
                    statistics.median(values) if values else 0.0,
                    statistics.pstdev(values) if len(values) > 1 else 0.0,
                    sum(abs(value) <= tolerance for value in values),
                    f"{wins}/{ties}/{losses}",
                )
            )
            if label != baseline_label and differences:
                best_id = max(differences, key=differences.get)
                worst_id = min(differences, key=differences.get)
                changes.append(
                    (label, metric, best_id, differences[best_id], worst_id, differences[worst_id])
                )
    print_table(
        ["Experiment", "Metric", "Aggregate", "Delta", "Delta %", "Median", "Std dev", "Zeros", "W/T/L"],
        quality_rows,
    )

    if changes:
        print("\nLargest per-query changes versus baseline")
        print_table(
            ["Experiment", "Metric", "Best query", "Best delta", "Worst query", "Worst delta"],
            changes,
        )

    print("\nArtifact provenance")
    for experiment in experiments:
        print(f"{experiment['label']} ({experiment['hash']}):")
        for stage, path in experiment["artifacts"].items():
            print(f"  {stage}: {path}")


    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
