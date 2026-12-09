"""Read-only audit and aggregation for the fixed-checkpoint R-GCN campaign.

This script never trains or evaluates a model.  It verifies persisted evidence,
recomputes metrics from rank CSVs, compares against the retained historical
text summaries, and writes review artifacts to a separate analysis directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import rdflib
from rdflib.compare import to_canonical_graph


DATASETS = ("family", "OWL2DL-1", "pizza_100", "pizza_250")
SEEDS = tuple(range(42, 47))
LEVELS = ("0.25", "0.5", "0.75", "1")
NOISE_TYPES = ("gnn", "random", "logical")
TASKS = ("membership", "subsumption", "link_prediction")
METRICS = ("mrr", "hits_at_1", "hits_at_5", "hits_at_10")
COMMIT = "349fd5708bea0886ba5e37f68ece943dca232030"


def conditions(dataset: str) -> list[str]:
    return [dataset] + [f"{dataset}_{kind}_{level}" for level in LEVELS for kind in NOISE_TYPES]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def term_key(term: rdflib.term.Node) -> str:
    if isinstance(term, rdflib.BNode):
        return f"_:canonical:{term}"
    if isinstance(term, rdflib.Literal):
        return term.n3()
    return str(term)


def load_triples(path: Path) -> list[tuple[str, str, str]]:
    graph = rdflib.Graph()
    graph.parse(path.as_uri())
    graph = to_canonical_graph(graph)
    return sorted((term_key(s), term_key(p), term_key(o)) for s, p, o in graph)


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def parse_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def parse_historical(path: Path) -> dict[str, list[float]]:
    task_map = {"Membership": "membership", "Subsumption": "subsumption", "Link Prediction": "link_prediction"}
    result: dict[str, list[float]] = {}
    current = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.rstrip(":") in task_map:
            current = task_map[line.rstrip(":")]
        elif line.startswith("Mean:") and current:
            result[current] = [float(part.strip()) for part in line[5:].split("&")]
            current = None
    return result


def split_condition(dataset: str, condition: str) -> tuple[str, float]:
    if condition == dataset:
        return "clean", 0.0
    suffix = condition[len(dataset) + 1 :]
    kind, level = suffix.rsplit("_", 1)
    return kind, float(level)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_campaign(root: Path, campaign: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    errors: list[str] = []
    checks: list[str] = []
    summary_rows: list[dict[str, object]] = []
    manifests = sorted(campaign.glob("*/seed_*/model/manifest.json"))
    summaries = sorted(campaign.glob("*/seed_*/evaluation/*_summary.json"))
    ranks = sorted(campaign.glob("*/seed_*/evaluation/*_ranks.csv"))
    checkpoints = sorted(campaign.glob("*/seed_*/model/best.pt"))
    mappings = sorted(campaign.glob("*/seed_*/model/mapping.json"))
    expected_pairs = {(d, s) for d in DATASETS for s in SEEDS}
    actual_pairs = {(p.parents[2].name, int(p.parents[1].name.split("_")[1])) for p in manifests}
    if actual_pairs != expected_pairs:
        errors.append(f"model pair mismatch: missing={sorted(expected_pairs-actual_pairs)}, extra={sorted(actual_pairs-expected_pairs)}")
    expected_evals = {(d, s, c) for d in DATASETS for s in SEEDS for c in conditions(d)}
    actual_evals = set()
    if not (len(manifests) == len(checkpoints) == len(mappings) == 20):
        errors.append(f"model artifact counts differ: manifests={len(manifests)} checkpoints={len(checkpoints)} mappings={len(mappings)}")
    if not (len(summaries) == len(ranks) == 260):
        errors.append(f"evaluation artifact counts differ: summaries={len(summaries)} ranks={len(ranks)}")

    # Parse each dataset once and independently reconstruct the dataset-wide mapping.
    reconstructed: dict[str, dict[str, object]] = {}
    for dataset in DATASETS:
        paths = {"train": root / "datasets" / f"{dataset}_train.owl", "validation": root / "datasets" / f"{dataset}_val.owl"}
        paths.update({f"test:{c}": root / "datasets" / f"{c}_test.owl" for c in conditions(dataset)})
        triples = {name: load_triples(path) for name, path in paths.items()}
        clean_nodes = sorted({x for t in triples["train"] + triples["validation"] for x in (t[0], t[2])})
        clean_rels = sorted({t[1] for t in triples["train"] + triples["validation"]})
        all_tests = [t for c in conditions(dataset) for t in triples[f"test:{c}"]]
        nodes = clean_nodes + sorted({x for t in all_tests for x in (t[0], t[2])} - set(clean_nodes))
        rels = clean_rels + sorted({t[1] for t in all_tests} - set(clean_rels))
        payload = {"nodes": nodes, "relations": rels, "clean_node_count": len(clean_nodes), "clean_relation_count": len(clean_rels)}
        node_ids = {v: i for i, v in enumerate(nodes)}
        rel_ids = {v: i for i, v in enumerate(rels)}
        def encoded(values: list[tuple[str, str, str]]) -> dict[str, object]:
            pairs = [[node_ids[s], node_ids[o]] for s, _, o in values]
            # tensorize() persists edge_index.tolist(), i.e. PyG's 2 x N layout.
            edges = [list(column) for column in zip(*pairs)] if pairs else [[], []]
            return {"edges": edges, "types": [rel_ids[p] for _, p, _ in values]}
        reconstructed[dataset] = {
            "paths": paths, "triples": triples, "nodes": nodes, "rels": rels,
            "mapping_hash": stable_hash(payload), "train_hash": stable_hash(encoded(triples["train"])),
            "validation_hash": stable_hash(encoded(triples["validation"])),
            "clean_node_count": len(clean_nodes), "clean_relation_count": len(clean_rels),
        }

    checkpoint_by_pair: dict[tuple[str, int], str] = {}
    mapping_by_pair: dict[tuple[str, int], str] = {}
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset = manifest["config"]["dataset"]
        seed = int(manifest["config"]["seed"])
        pair = (dataset, seed)
        model_dir = manifest_path.parent
        checkpoint_hash = sha256_file(model_dir / "best.pt")
        mapping_payload = json.loads((model_dir / "mapping.json").read_text(encoding="utf-8"))
        rec = reconstructed[dataset]
        checkpoint_by_pair[pair] = checkpoint_hash
        mapping_by_pair[pair] = mapping_payload["mapping_hash"]
        if manifest["environment"].get("git_commit") != COMMIT:
            errors.append(f"{dataset}/{seed}: experimental commit mismatch")
        if manifest["environment"].get("cuda_device") != "NVIDIA A40":
            errors.append(f"{dataset}/{seed}: CUDA device mismatch")
        if checkpoint_hash != manifest["checkpoint_sha256"]:
            errors.append(f"{dataset}/{seed}: checkpoint SHA-256 mismatch")
        if mapping_payload["mapping_hash"] != manifest["mapping_hash"] or manifest["mapping_hash"] != rec["mapping_hash"]:
            errors.append(f"{dataset}/{seed}: mapping hash mismatch")
        if mapping_payload["clean_node_count"] != rec["clean_node_count"] or mapping_payload["clean_relation_count"] != rec["clean_relation_count"]:
            errors.append(f"{dataset}/{seed}: clean vocabulary boundary mismatch")
        persisted_nodes = [k for k, _ in sorted(mapping_payload["node_to_id"].items(), key=lambda item: item[1])]
        persisted_rels = [k for k, _ in sorted(mapping_payload["relation_to_id"].items(), key=lambda item: item[1])]
        if persisted_nodes != rec["nodes"] or persisted_rels != rec["rels"]:
            errors.append(f"{dataset}/{seed}: persisted vocabulary ordering mismatch")
        if manifest["training_input_hash"] != rec["train_hash"] or manifest["validation_input_hash"] != rec["validation_hash"]:
            errors.append(f"{dataset}/{seed}: train/validation encoded input hash mismatch")
        for label, path in rec["paths"].items():
            if manifest["input_sha256"].get(label) != sha256_file(path):
                errors.append(f"{dataset}/{seed}: source input hash mismatch for {label}")
        trajectory = manifest["trajectory"]
        if stable_hash(trajectory) != manifest["trajectory_hash"]:
            errors.append(f"{dataset}/{seed}: trajectory hash mismatch")
        validation_rows = [r for r in trajectory if "validation_loss" in r]
        selected = min(validation_rows, key=lambda r: r["validation_loss"])
        if selected["epoch"] != manifest["selected_epoch"] or not math.isclose(selected["validation_loss"], manifest["selected_validation_loss"], abs_tol=1e-12):
            errors.append(f"{dataset}/{seed}: selected checkpoint is not minimum validation loss")
        if selected.get("parameter_hash") != manifest["selected_parameter_hash"]:
            errors.append(f"{dataset}/{seed}: selected parameter hash mismatch")
        if manifest["condition_label"] != "model":
            errors.append(f"{dataset}/{seed}: unexpected model condition label")

    for summary_path in summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        dataset, condition = summary["dataset"], summary["condition"]
        seed = int(summary_path.parents[1].name.split("_")[1])
        actual_evals.add((dataset, seed, condition))
        if summary["checkpoint_sha256"] != checkpoint_by_pair[(dataset, seed)]:
            errors.append(f"{dataset}/{seed}/{condition}: evaluation checkpoint differs from selected checkpoint")
        if summary["mapping_hash"] != mapping_by_pair[(dataset, seed)]:
            errors.append(f"{dataset}/{seed}/{condition}: evaluation mapping differs from selected mapping")
        test_path = reconstructed[dataset]["paths"][f"test:{condition}"]
        if summary["test_input_sha256"] != sha256_file(test_path):
            errors.append(f"{dataset}/{seed}/{condition}: test input SHA-256 mismatch")
        rank_path = summary_path.with_name(summary_path.name.replace("_summary.json", "_ranks.csv"))
        with rank_path.open(encoding="utf-8", newline="") as handle:
            rank_rows = list(csv.DictReader(handle))
        for task in TASKS:
            task_rows = [r for r in rank_rows if r["task"] == task]
            supported = [r for r in task_rows if parse_bool(r["clean_vocab_supported"])]
            expected = summary["tasks"][task]
            for population, rows_for_population in (("all_transductive", task_rows), ("clean_vocab_supported", supported)):
                ranks_for_population = [int(r["rank_one_based_pessimistic"]) for r in rows_for_population]
                count = len(ranks_for_population)
                recomputed = {
                    "count": count,
                    "mrr": mean([1 / r for r in ranks_for_population]) if count else None,
                    "hits_at_1": mean([r <= 1 for r in ranks_for_population]) if count else None,
                    "hits_at_5": mean([r <= 5 for r in ranks_for_population]) if count else None,
                    "hits_at_10": mean([r <= 10 for r in ranks_for_population]) if count else None,
                }
                for metric, value in recomputed.items():
                    saved = expected[f"{population}_{metric}"]
                    if value is None and saved is None:
                        continue
                    if metric == "count":
                        equal = value == saved
                    else:
                        equal = math.isclose(float(value), float(saved), rel_tol=0, abs_tol=1e-12)
                    if not equal:
                        errors.append(f"{dataset}/{seed}/{condition}/{task}/{population}: {metric} mismatch")
                if population == "all_transductive":
                    summary_rows.append({
                        "dataset": dataset, "condition": condition, "seed": seed, "task": task,
                        "count": count, "mrr": recomputed["mrr"], "hits_at_1": recomputed["hits_at_1"],
                        "hits_at_5": recomputed["hits_at_5"], "hits_at_10": recomputed["hits_at_10"],
                    })
    if actual_evals != expected_evals:
        errors.append(f"evaluation set mismatch: missing={len(expected_evals-actual_evals)}, extra={len(actual_evals-expected_evals)}")
    aggregate = json.loads((campaign / "campaign_aggregate.json").read_text(encoding="utf-8"))
    if not aggregate.get("complete") or aggregate.get("expected_models") != 20 or aggregate.get("expected_evaluations") != 260 or aggregate.get("completed_evaluations") != 260:
        errors.append("campaign aggregate completion fields are inconsistent")
    checks.extend([
        "20 unique dataset-seed manifests/checkpoints/mappings",
        "260 unique dataset-seed-condition summaries/rank files",
        "source OWL SHA-256 values match every manifest and summary",
        "dataset-wide mappings and clean-vocabulary boundaries independently reconstructed",
        "train and validation encoded-input hashes independently reconstructed",
        "trajectory hashes and minimum-validation-loss checkpoint selection verified",
        "all 260 summaries recomputed from per-query one-based pessimistic ranks",
        "one checkpoint and mapping reused across all 13 conditions for each dataset-seed pair",
    ])
    report = {
        "status": "PASS" if not errors else "FAIL", "experimental_commit": COMMIT,
        "manifests": len(manifests), "checkpoints": len(checkpoints), "mappings": len(mappings),
        "evaluation_summaries": len(summaries), "rank_files": len(ranks),
        "verified_checks": checks, "errors": errors,
    }
    return report, summary_rows


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["condition"]), str(row["task"]))].append(row)
    result = []
    for (dataset, condition, task), group in sorted(grouped.items()):
        noise_type, noise_level = split_condition(dataset, condition)
        out: dict[str, object] = {"dataset": dataset, "condition": condition, "noise_type": noise_type, "noise_level": noise_level, "task": task, "seeds": len(group), "count_per_seed": group[0]["count"]}
        for metric in METRICS:
            values = [float(r[metric]) for r in group]
            out[f"{metric}_mean"] = mean(values)
            out[f"{metric}_sd"] = sample_sd(values)
            out[f"{metric}_min"] = min(values)
            out[f"{metric}_max"] = max(values)
        result.append(out)
    return result


def compare_historical(root: Path, aggregate: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for row in aggregate:
        historical = parse_historical(root / "models" / "results" / "rgcn_reasoner" / f"{row['condition']}.txt")[str(row["task"])]
        out = {k: row[k] for k in ("dataset", "condition", "noise_type", "noise_level", "task")}
        for metric, old in zip(METRICS, historical):
            new = float(row[f"{metric}_mean"])
            out[f"historical_{metric}_rounded"] = old
            out[f"corrected_{metric}_mean"] = new
            out[f"delta_{metric}"] = new - old
        result.append(out)
    return result


def noise_sensitivity(aggregate: list[dict[str, object]]) -> list[dict[str, object]]:
    keyed = {(str(r["dataset"]), str(r["condition"]), str(r["task"])): r for r in aggregate}
    result = []
    for dataset in DATASETS:
        for task in TASKS:
            clean = float(keyed[(dataset, dataset, task)]["mrr_mean"])
            for kind in NOISE_TYPES:
                values = [float(keyed[(dataset, f"{dataset}_{kind}_{level}", task)]["mrr_mean"]) for level in LEVELS]
                result.append({
                    "dataset": dataset, "task": task, "noise_type": kind, "clean_mrr": clean,
                    "mrr_at_100_percent": values[-1], "absolute_change_at_100_percent": values[-1] - clean,
                    "relative_change_at_100_percent": ((values[-1] - clean) / clean) if clean else None,
                    "mean_noisy_mrr": mean(values), "mean_absolute_change_over_levels": mean(values) - clean,
                })
    return result


def historical_sensitivity(root: Path) -> dict[tuple[str, str, str], float]:
    out = {}
    for dataset in DATASETS:
        clean = parse_historical(root / "models" / "results" / "rgcn_reasoner" / f"{dataset}.txt")
        for task in TASKS:
            for kind in NOISE_TYPES:
                end = parse_historical(root / "models" / "results" / "rgcn_reasoner" / f"{dataset}_{kind}_1.txt")[task][0]
                out[(dataset, task, kind)] = end - clean[task][0]
    return out


def make_figures(root: Path, aggregate: list[dict[str, object]], output: Path) -> list[str]:
    figure_dir = output / "chapter3_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    keyed = {(str(r["dataset"]), str(r["condition"]), str(r["task"])): r for r in aggregate}
    created = []
    labels = {"membership": "Membership", "subsumption": "Subsumption", "link_prediction": "Object property assertion"}
    colors = {"membership": "#1b9e77", "subsumption": "#7570b3", "link_prediction": "#d95f02"}
    for dataset in DATASETS:
        for kind in NOISE_TYPES:
            fig, ax = plt.subplots(figsize=(7.2, 4.8))
            xs = [0, .25, .5, .75, 1]
            for task in TASKS:
                condition_names = [dataset] + [f"{dataset}_{kind}_{level}" for level in LEVELS]
                ys = [float(keyed[(dataset, c, task)]["mrr_mean"]) for c in condition_names]
                sds = [float(keyed[(dataset, c, task)]["mrr_sd"]) for c in condition_names]
                ax.errorbar(xs, ys, yerr=sds, marker="o", capsize=3, label=labels[task], color=colors[task])
            ax.set(xlabel="Noise level", ylabel="MRR", ylim=(0, 1.02), title=f"Corrected fixed-checkpoint R-GCN: {dataset} — {kind}")
            ax.set_xticks(xs, ["0%", "25%", "50%", "75%", "100%"])
            ax.set_title(f"Corrected fixed-checkpoint R-GCN: {dataset} - {kind}")
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
            fig.tight_layout()
            path = figure_dir / f"{dataset}_{kind}_corrected_rgcn_mrr.png"
            fig.savefig(path, dpi=300)
            plt.close(fig)
            created.append(str(path.relative_to(output)))
            # Chapter 3 replacement figure: preserve comparator MRR (unaffected
            # by their Hits@K bug) and replace only the R-GCN panel.
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
            reasoners = (("owl2vec", "OWL2Vec* projection + TransE"), ("box2el", "Box2EL"), ("rgcn", "Corrected fixed-checkpoint R-GCN"))
            for ax, (reasoner, title) in zip(axes, reasoners):
                for task in ("membership", "link_prediction"):
                    condition_names = [dataset] + [f"{dataset}_{kind}_{level}" for level in LEVELS]
                    if reasoner == "rgcn":
                        ys = [float(keyed[(dataset, c, task)]["mrr_mean"]) for c in condition_names]
                        sds = [float(keyed[(dataset, c, task)]["mrr_sd"]) for c in condition_names]
                        ax.errorbar(xs, ys, yerr=sds, marker="o", capsize=3, label=labels[task], color=colors[task])
                    else:
                        ys = [parse_historical(root / "models" / "results" / reasoner / f"{c}.txt")[task][0] for c in condition_names]
                        ax.plot(xs, ys, marker="o", label=labels[task], color=colors[task])
                ax.set(xlabel="Noise level", title=title, ylim=(0, 1.02))
                ax.set_xticks(xs, ["0%", "25%", "50%", "75%", "100%"])
                ax.grid(alpha=.25)
            axes[0].set_ylabel("MRR")
            axes[-1].legend(fontsize=8)
            fig.suptitle(f"{dataset} - {kind} noise (comparator MRR retained; R-GCN corrected)")
            fig.suptitle(f"{dataset} — {kind} noise (comparator MRR retained; R-GCN corrected)")
            fig.tight_layout()
            path = figure_dir / f"{dataset}_{kind}_chapter3_comparison_mrr.png"
            fig.savefig(path, dpi=300)
            plt.close(fig)
            created.append(str(path.relative_to(output)))
    return created


def write_latex_table(path: Path, aggregate: list[dict[str, object]]) -> None:
    lines = ["% Corrected fixed-checkpoint R-GCN; mean (sample SD) across seeds 42--46.", "\\begin{tabular}{lllrrrr}", "\\toprule", "Dataset & Condition & Task & MRR & H@1 & H@5 & H@10 \\\\", "\\midrule"]
    for row in aggregate:
        values = [f"{float(row[f'{m}_mean']):.3f} ({float(row[f'{m}_sd']):.3f})" for m in METRICS]
        safe_dataset = str(row["dataset"]).replace("_", "\\_")
        safe_condition = str(row["condition"]).replace("_", "\\_")
        lines.append(f"{safe_dataset} & {safe_condition} & {row['task']} & " + " & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(output: Path, integrity: dict[str, object], aggregate: list[dict[str, object]], comparison: list[dict[str, object]], sensitivity: list[dict[str, object]], historical_sens: dict[tuple[str, str, str], float], figures: list[str]) -> None:
    clean = [r for r in aggregate if r["noise_type"] == "clean"]
    largest = sorted(comparison, key=lambda r: abs(float(r["delta_mrr"])), reverse=True)[:12]
    affected = sorted(sensitivity, key=lambda r: float(r["absolute_change_at_100_percent"]))[:12]
    lines = [
        "# Corrected fixed-checkpoint R-GCN audit", "",
        f"**Status: {integrity['status']}.** Experimental commit `{COMMIT}`; 20 independently trained models and 260 fixed-checkpoint evaluations.", "",
        "## Integrity and protocol", "",
    ]
    lines.extend(f"- {item}." for item in integrity["verified_checks"])
    lines += ["", "All primary results below use `all_transductive`, the prespecified dataset-wide typed vocabulary. `clean_vocab_supported` is retained as a coverage diagnostic and is not substituted for the primary population.", "", "## Clean-condition corrected results", "", "| Dataset | Task | MRR mean (SD) | H@1 | H@5 | H@10 |", "|---|---|---:|---:|---:|---:|"]
    for row in clean:
        lines.append(f"| {row['dataset']} | {row['task']} | {float(row['mrr_mean']):.6f} ({float(row['mrr_sd']):.6f}) | {float(row['hits_at_1_mean']):.6f} | {float(row['hits_at_5_mean']):.6f} | {float(row['hits_at_10_mean']):.6f} |")
    lines += ["", "## Largest absolute MRR changes versus historical R-GCN", "", "Historical files report three-decimal means, so deltas inherit approximately +/-0.0005 rounding uncertainty.", "", "| Dataset | Condition | Task | Historical | Corrected | Delta |", "|---|---|---|---:|---:|---:|"]
    for row in largest:
        lines.append(f"| {row['dataset']} | {row['condition']} | {row['task']} | {float(row['historical_mrr_rounded']):.3f} | {float(row['corrected_mrr_mean']):.6f} | {float(row['delta_mrr']):+.6f} |")
    lines += ["", "## Noise sensitivity", "", "The following are the largest corrected clean-to-100% MRR decreases. The full table contains every dataset, task and noise type.", "", "| Dataset | Task | Noise | Corrected change | Historical change |", "|---|---|---|---:|---:|"]
    for row in affected:
        old = historical_sens[(str(row["dataset"]), str(row["task"]), str(row["noise_type"]))]
        lines.append(f"| {row['dataset']} | {row['task']} | {row['noise_type']} | {float(row['absolute_change_at_100_percent']):+.6f} | {old:+.3f} |")
    lines += [
        "", "## Manuscript changes required", "",
        "- Replace every Chapter 3 historical R-GCN table cell and curve with the corrected five-seed values in `corrected_five_seed_aggregate.csv` and the regenerated figure assets.",
        "- Describe the final R-GCN design as 20 training runs (one per dataset and seed) and 260 evaluations, with validation-selected checkpoints fixed across all 13 conditions. Do not describe R-GCN as retrained per noise condition.",
        "- Remove conclusions based on the historical union/re-split R-GCN protocol and reassess absolute rankings and noise-sensitivity claims from `corrected_vs_historical_rgcn.csv` and `noise_sensitivity.csv`.",
        "- In Chapter 5, update every cross-chapter table, figure, ranking, or prose comparison that quotes or interprets Chapter 3 R-GCN. Enhanced-GAT artifacts themselves are unchanged and must not be described as using this fixed-checkpoint design; architecture-only causal claims remain unsupported.",
        "- Rename the historical OWL2Vec comparator as `OWL2Vec* ontology projection + TransE` where method identity matters.",
        "- Box2EL and OWL2Vec* projection + TransE MRR is usable. Their retained historical values labelled Hits@1/5/10 were calculated with zero-based `rank <= K` and therefore correspond to conventional Hits@2/6/11. Do not present them as conventional Hits@1/5/10. Exact conventional Box2EL Hits are unrecoverable from retained aggregate-only artifacts without prohibited retraining; projection+TransE can be recomputed by evaluation only, but was not rerun in this audit.",
        "", "## Artifact paths", "",
        "- `integrity_report.json`: machine-readable PASS/FAIL evidence.",
        "- `SHA256SUMS.txt`: checksum inventory for the transferred campaign tree.",
        "- `corrected_five_seed_aggregate.csv`: exact mean, sample SD, minimum and maximum for every metric.",
        "- `corrected_vs_historical_rgcn.csv`: exact corrected values and deltas from rounded historical means.",
        "- `noise_sensitivity.csv`: clean-to-noisy endpoint and mean-over-level effects.",
        "- `chapter3_corrected_rgcn_table.tex`: manuscript-ready numerical table source (not inserted into the thesis).",
        f"- `chapter3_figures/`: {len(figures)} regenerated 300-dpi figures: 12 all-task corrected R-GCN figures and 12 Chapter 3 comparison figures retaining valid historical comparator MRR while replacing R-GCN.",
        "", "The thesis manuscript was not modified. No training or model evaluation was launched.",
    ]
    (output / "AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_chapter5_impact(output: Path) -> None:
    text = """# Chapter 5 comparisons affected by corrected Chapter 3 R-GCN

## Numerically affected

Every Chapter 5 table, figure, caption, or prose passage that directly quotes a
Chapter 3 R-GCN MRR or Hits value must use `corrected_five_seed_aggregate.csv`.
Every cross-method ranking or claim about R-GCN's relative robustness must be
recalculated.  This includes comparisons against Enhanced-GAT, Box2EL, and the
method historically called OWL2Vec.

## Interpretively affected

- Claims that Enhanced-GAT and corrected R-GCN share the same training unit or
  checkpoint policy: Enhanced-GAT's retained NSORN protocol is
  condition-specific, while the final corrected R-GCN protocol fixes one
  validation-selected checkpoint per dataset and seed across 13 conditions.
- Claims that performance gaps isolate architecture: objectives, candidate
  vocabularies, negative sampling, regularization, and checkpoint policies are
  not identical, so architecture-only causation is unsupported.
- Claims that logical noise is universally the most damaging noise source must
  be checked per dataset and task against `noise_sensitivity.csv`.
- Claims based on historical R-GCN union/re-split behavior or apparent
  improvement under increasing noise must be withdrawn or rewritten.

## Repository artifacts that are not to be regenerated

The Enhanced-GAT repository artifacts previously identified as Chapter 5-facing
are `README.md`, `src/nsorn_protocol.py`, its `*_test_nsorn_protocol.txt`
outputs, `plot_results.ipynb`, and `plot_boxplot.ipynb`.  They do not consume
NSORN R-GCN files and therefore require no retraining or numerical modification.
Only manuscript material that places their results beside, ranks them against,
or interprets them through Chapter 3 R-GCN is affected.

## Comparator metric boundary

Box2EL and OWL2Vec* projection + TransE historical MRR remains usable.  Their
historical columns labelled Hits@1/5/10 are actually conventional Hits@2/6/11
because the implementation used zero-based ranks with `rank <= K`.  Those
values must be relabelled explicitly or withdrawn, never silently copied as
conventional Hits@1/5/10.  Exact conventional Box2EL Hits are not recoverable
from the retained aggregate-only evidence without retraining, which is outside
this audit and explicitly prohibited.

No thesis or Enhanced-GAT file was modified.
"""
    (output / "CHAPTER5_AFFECTED_COMPARISONS.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    campaign = (args.campaign or root / "corrected_outputs" / "rgcn_fixed_checkpoint").resolve()
    output = (args.output or root / "corrected_outputs" / "rgcn_fixed_checkpoint_audit").resolve()
    output.mkdir(parents=True, exist_ok=True)
    integrity, per_seed = verify_campaign(root, campaign)
    (output / "integrity_report.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if integrity["status"] != "PASS":
        raise SystemExit("Integrity verification failed; see integrity_report.json")
    aggregate = aggregate_rows(per_seed)
    comparison = compare_historical(root, aggregate)
    sensitivity = noise_sensitivity(aggregate)
    historical_sens = historical_sensitivity(root)
    write_csv(output / "corrected_five_seed_aggregate.csv", aggregate)
    write_csv(output / "corrected_vs_historical_rgcn.csv", comparison)
    write_csv(output / "noise_sensitivity.csv", sensitivity)
    write_latex_table(output / "chapter3_corrected_rgcn_table.tex", aggregate)
    figures = make_figures(root, aggregate, output)
    write_chapter5_impact(output)
    checksum_lines = []
    for path in sorted(p for p in campaign.rglob("*") if p.is_file()):
        checksum_lines.append(f"{sha256_file(path)}  {path.relative_to(campaign).as_posix()}")
    (output / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    write_report(output, integrity, aggregate, comparison, sensitivity, historical_sens, figures)
    print(json.dumps({"status": "PASS", "aggregate_rows": len(aggregate), "figures": len(figures), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
