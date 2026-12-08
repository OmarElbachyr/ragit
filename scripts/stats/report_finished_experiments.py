#!/usr/bin/env python3
"""Report completed experiments without requiring a completed benchmark.

An experiment is considered complete when its experiment directory contains
both ``config.json`` and ``result.json`` and the result contains aggregate
metrics. Incomplete stage artifacts are deliberately ignored.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAGIT_ROOT = (
    PROJECT_ROOT / "data" / "vidore-v3" / "computer_science" / "pdfs" / ".ragit"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Print aggregate metrics for completed experiment manifests, "
            "including experiments from benchmarks that did not finish."
        )
    )
    parser.add_argument(
        "--ragit-root",
        type=Path,
        default=DEFAULT_RAGIT_ROOT,
        help=f"Path to a .ragit directory (default: {DEFAULT_RAGIT_ROOT})",
    )
    parser.add_argument(
        "--model",
        help="Only show experiments whose indexing model exactly matches this value.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value


def experiment_label(config: dict[str, Any]) -> str:
    chunking = config.get("chunking", {})
    name = str(chunking.get("chunker_name", "unknown"))
    options = chunking.get("options", {})
    if isinstance(options, dict) and options.get("chunk_size") is not None:
        return f"{name}-{options['chunk_size']}"
    return name


def comparison_key(config: dict[str, Any]) -> str:
    """Identify equivalent experiments while ignoring runtime-only options."""
    normalized = copy.deepcopy(config)
    indexing = normalized.get("indexing", {})
    options = indexing.get("options", {}) if isinstance(indexing, dict) else {}
    if isinstance(options, dict):
        options.pop("batch_size", None)
        options.pop("show_progress_bar", None)
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True)


def completed_experiments(
    ragit_root: Path, *, model: str | None = None
) -> list[dict[str, Any]]:
    experiments_root = ragit_root / "experiments"
    if not experiments_root.is_dir():
        raise RuntimeError(f"Experiments directory does not exist: {experiments_root}")

    completed: list[dict[str, Any]] = []
    for result_path in sorted(experiments_root.glob("*/result.json")):
        experiment_dir = result_path.parent
        config_path = experiment_dir / "config.json"
        if not config_path.is_file():
            print(
                f"warning: ignoring {experiment_dir.name}: missing config.json",
                file=sys.stderr,
            )
            continue

        try:
            result = load_json(result_path)
            config = load_json(config_path)
        except (OSError, json.JSONDecodeError, TypeError) as error:
            print(
                f"warning: ignoring {experiment_dir.name}: {error}",
                file=sys.stderr,
            )
            continue

        metrics = result.get("metrics")
        experiment_hash = result.get("experiment_hash")
        indexing = config.get("indexing")
        if (
            experiment_hash != experiment_dir.name
            or not isinstance(metrics, dict)
            or not metrics
            or not isinstance(indexing, dict)
            or not isinstance(indexing.get("model_name"), str)
        ):
            print(
                f"warning: ignoring {experiment_dir.name}: invalid completion manifest",
                file=sys.stderr,
            )
            continue

        model_name = indexing["model_name"]
        if model is not None and model_name != model:
            continue

        options = indexing.get("options", {})
        batch_size = options.get("batch_size", 32) if isinstance(options, dict) else 32
        completed.append(
            {
                "label": experiment_label(config),
                "model": model_name,
                "batch_size": batch_size,
                "metrics": metrics,
                "hash": experiment_hash,
                "comparison_key": comparison_key(config),
                "modified_at": result_path.stat().st_mtime_ns,
            }
        )

    largest_batches: dict[str, dict[str, Any]] = {}
    for experiment in completed:
        key = experiment["comparison_key"]
        current = largest_batches.get(key)
        candidate_rank = (
            experiment["batch_size"],
            experiment["modified_at"],
            experiment["hash"],
        )
        if current is None or candidate_rank > (
            current["batch_size"],
            current["modified_at"],
            current["hash"],
        ):
            largest_batches[key] = experiment

    return sorted(
        largest_batches.values(),
        key=lambda item: (item["model"], item["label"], item["hash"]),
    )


def format_value(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def print_table(headers: list[str], rows: list[list[Any]]) -> None:
    formatted = [[format_value(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in formatted:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    print(
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    )
    print("  ".join("-" * width for width in widths))
    for row in formatted:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def main() -> int:
    args = parse_args()
    try:
        experiments = completed_experiments(
            args.ragit_root.expanduser().resolve(), model=args.model
        )
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not experiments:
        qualifier = f" for model {args.model!r}" if args.model else ""
        print(f"No completed experiments found{qualifier}.", file=sys.stderr)
        return 1

    metric_names = sorted(
        {metric for experiment in experiments for metric in experiment["metrics"]}
    )
    headers = ["Experiment", "Model", "Batch", *metric_names, "Hash"]
    rows = [
        [
            experiment["label"],
            experiment["model"],
            experiment["batch_size"],
            *(experiment["metrics"].get(metric, "-") for metric in metric_names),
            experiment["hash"][:12],
        ]
        for experiment in experiments
    ]

    print(f"Completed experiments: {len(experiments)}")
    print_table(headers, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
