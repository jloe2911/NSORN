"""Recover historical projection+TransE target support and coverage tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from corrected_rgcn.experiment import DATASETS, conditions


TASK_SUFFIXES = {
    "subsumption": "subsumption",
    "membership": "membership",
    "link_prediction": "link_prediction",
}


def read_edges(path: Path) -> list[tuple[str, str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [tuple(row) for row in csv.reader(handle, delimiter="\t") if len(row) == 3]


def read_column(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row[0] for row in csv.reader(handle, delimiter="\t") if row}


def recover(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        base = root / "models" / "owl2vec" / dataset
        for condition in conditions(dataset):
            train = read_edges(base / f"{condition}_train.edgelist")
            validation = []
            for suffix in TASK_SUFFIXES.values():
                validation.extend(read_edges(base / f"{condition}_val_{suffix}.edgelist"))
            clean_edges = train + validation
            clean_nodes = {x for h, _, t in clean_edges for x in (h, t)}
            clean_relations = {r for _, r, _ in clean_edges}
            classes = read_column(base / f"{condition}_classes.tsv")
            individuals = read_column(base / f"{condition}_individuals.tsv")
            for task, suffix in TASK_SUFFIXES.items():
                targets = read_edges(base / f"{condition}_test_{suffix}.edgelist")
                supported = [
                    edge for edge in targets
                    if edge[0] in clean_nodes and edge[2] in clean_nodes and edge[1] in clean_relations
                ]
                unsupported_entity = sum(
                    edge[0] not in clean_nodes or edge[2] not in clean_nodes for edge in targets
                )
                unsupported_relation = sum(edge[1] not in clean_relations for edge in targets)
                candidate_count = len(classes) if task in {"subsumption", "membership"} else len(individuals)
                rows.append({
                    "dataset": dataset,
                    "condition": condition,
                    "task": task,
                    "historical_target_count": len(targets),
                    "clean_vocab_supported_count": len(supported),
                    "excluded_count": len(targets) - len(supported),
                    "coverage": len(supported) / len(targets) if targets else None,
                    "targets_with_unseen_entity": unsupported_entity,
                    "targets_with_unseen_relation": unsupported_relation,
                    "historical_candidate_count": candidate_count,
                    "evidence": "retained OWL2VecStar projected edge lists and signature TSV files",
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="corrected_outputs/comparator_coverage")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = recover(root)
    with (output / "coverage.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "coverage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
