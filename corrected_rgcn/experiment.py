"""Deterministic, split-preserving R-GCN training and evaluation.

This module deliberately does not import :mod:`src.gnn`: the historical runner
unions and re-splits train/validation/test data.  All outputs are written below
``corrected_outputs`` by default and historical ``models`` artifacts are never
read or overwritten by training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import rdflib
import torch
import torch.nn.functional as F
import torch_geometric
from rdflib import RDF, RDFS
from rdflib.compare import to_canonical_graph
from torch import nn
from torch_geometric.nn import RGCNConv
from torch_geometric.utils import negative_sampling


DATASETS = ("family", "OWL2DL-1", "pizza_100", "pizza_250")
LEVELS = ("0.25", "0.5", "0.75", "1")
NOISE_TYPES = ("gnn", "random", "logical")


def conditions(dataset: str) -> list[str]:
    return [dataset] + [
        f"{dataset}_{kind}_{level}"
        for level in LEVELS
        for kind in NOISE_TYPES
    ]


def namespace(dataset: str) -> str:
    if dataset == "family":
        return "http://www.example.com/genealogy.owl#"
    if dataset.startswith("OWL2DL-"):
        return "https://kracr.iiitd.edu.in/OWL2Bench#"
    if dataset.startswith("pizza"):
        return "http://www.co-ode.org/ontologies/pizza/pizza.owl#"
    raise ValueError(f"Unsupported dataset: {dataset}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_graph(path: Path) -> rdflib.Graph:
    graph = rdflib.Graph()
    graph.parse(path.as_uri())
    # Canonical blank-node labels make mappings reproducible across processes.
    return to_canonical_graph(graph)


def term_key(term: rdflib.term.Node) -> str:
    if isinstance(term, rdflib.BNode):
        return f"_:canonical:{term}"
    if isinstance(term, rdflib.Literal):
        return term.n3()
    return str(term)


def triples(graph: rdflib.Graph) -> list[tuple[str, str, str]]:
    return sorted((term_key(s), term_key(p), term_key(o)) for s, p, o in graph)


@dataclass(frozen=True)
class MappingBundle:
    node_to_id: dict[str, int]
    relation_to_id: dict[str, int]
    clean_node_count: int
    clean_relation_count: int
    mapping_hash: str


def make_mapping(
    train: list[tuple[str, str, str]],
    validation: list[tuple[str, str, str]],
    tests: Iterable[list[tuple[str, str, str]]],
) -> MappingBundle:
    clean_nodes = sorted({x for t in train + validation for x in (t[0], t[2])})
    clean_relations = sorted({t[1] for t in train + validation})
    all_test = [t for condition_triples in tests for t in condition_triples]
    extra_nodes = sorted(
        {x for t in all_test for x in (t[0], t[2])}.difference(clean_nodes)
    )
    extra_relations = sorted({t[1] for t in all_test}.difference(clean_relations))
    nodes = clean_nodes + extra_nodes
    relations = clean_relations + extra_relations
    payload = {"nodes": nodes, "relations": relations,
               "clean_node_count": len(clean_nodes),
               "clean_relation_count": len(clean_relations)}
    return MappingBundle(
        node_to_id={node: idx for idx, node in enumerate(nodes)},
        relation_to_id={relation: idx for idx, relation in enumerate(relations)},
        clean_node_count=len(clean_nodes),
        clean_relation_count=len(clean_relations),
        mapping_hash=stable_hash(payload),
    )


def tensorize(
    source: list[tuple[str, str, str]], mapping: MappingBundle
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [[mapping.node_to_id[s], mapping.node_to_id[o]] for s, _, o in source]
    edge_index = (
        torch.tensor(encoded, dtype=torch.long).T.contiguous()
        if encoded else torch.empty((2, 0), dtype=torch.long)
    )
    edge_type = torch.tensor(
        [mapping.relation_to_id[p] for _, p, _ in source], dtype=torch.long
    )
    return edge_index, edge_type


class RGCNEncoder(nn.Module):
    def __init__(self, num_nodes: int, hidden_channels: int, num_relations: int):
        super().__init__()
        self.node_emb = nn.Parameter(torch.empty(num_nodes, hidden_channels))
        self.conv1 = RGCNConv(hidden_channels, hidden_channels, num_relations, num_blocks=5)
        self.conv2 = RGCNConv(hidden_channels, hidden_channels, num_relations, num_blocks=5)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.node_emb)
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def forward(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        z = self.conv1(self.node_emb, edge_index, edge_type).relu_()
        z = F.dropout(z, p=0.2, training=self.training)
        return self.conv2(z, edge_index, edge_type)


class DistMultDecoder(nn.Module):
    def __init__(self, num_relations: int, hidden_channels: int):
        super().__init__()
        self.rel_emb = nn.Parameter(torch.empty(num_relations, hidden_channels))
        nn.init.xavier_uniform_(self.rel_emb)

    def forward(self, z: torch.Tensor, edges: torch.Tensor, rels: torch.Tensor) -> torch.Tensor:
        return torch.sum(z[edges[0]] * self.rel_emb[rels] * z[edges[1]], dim=1)


class CorrectedRGCN(nn.Module):
    def __init__(self, num_nodes: int, num_relations: int, rdf_type_id: int | None):
        super().__init__()
        self.hidden_channels = 200
        self.encoder = RGCNEncoder(num_nodes, self.hidden_channels, num_relations)
        self.decoder = DistMultDecoder(num_relations, self.hidden_channels)
        self.rdf_type_id = rdf_type_id


@dataclass(frozen=True)
class TrainingConfig:
    dataset: str
    seed: int
    epochs: int = 300
    learning_rate: float = 0.01
    validation_interval: int = 50
    hidden_channels: int = 200
    dropout: float = 0.2
    regularization: float = 1e-2


def parameter_hash(model_or_state: nn.Module | dict[str, torch.Tensor]) -> str:
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def relation_aware_negatives(
    positive_edges: torch.Tensor,
    positive_types: torch.Tensor,
    clean_node_count: int,
    rdf_type_id: int | None,
    class_nodes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    edges: list[torch.Tensor] = []
    types: list[torch.Tensor] = []
    for relation in positive_types.unique(sorted=True):
        mask = positive_types == relation
        relation_edges = positive_edges[:, mask]
        count = relation_edges.shape[1]
        if rdf_type_id is not None and relation.item() == rdf_type_id:
            sampled = class_nodes[torch.randint(
                0, len(class_nodes), (count,), device=class_nodes.device
            )]
            negative = torch.stack((relation_edges[0], sampled))
        else:
            negative = negative_sampling(
                relation_edges, num_nodes=clean_node_count, num_neg_samples=count
            )
        edges.append(negative)
        types.append(torch.full(
            (count,), int(relation), dtype=torch.long, device=positive_types.device
        ))
    return torch.cat(edges, dim=1), torch.cat(types)


def loss_for_edges(
    model: CorrectedRGCN,
    z: torch.Tensor,
    positive_edges: torch.Tensor,
    positive_types: torch.Tensor,
    negative_edges: torch.Tensor,
    negative_types: torch.Tensor,
    clean_node_count: int,
    clean_relation_count: int,
) -> torch.Tensor:
    pos = model.decoder(z, positive_edges, positive_types)
    neg = model.decoder(z, negative_edges, negative_types)
    labels = torch.cat((torch.ones_like(pos), torch.zeros_like(neg)))
    cross_entropy = F.binary_cross_entropy_with_logits(torch.cat((pos, neg)), labels)
    # Test-only allocated embeddings are excluded from the training objective.
    regularization = (
        z[:clean_node_count].pow(2).mean()
        + model.decoder.rel_emb[:clean_relation_count].pow(2).mean()
    )
    return cross_entropy + 1e-2 * regularization


def fixed_validation_negatives(
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    mapping: MappingBundle,
    rdf_type_id: int | None,
    class_nodes: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    devices = [edge_index.device.index or 0] if edge_index.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed + 1_000_000)
        if edge_index.is_cuda:
            torch.cuda.manual_seed_all(seed + 1_000_000)
        return relation_aware_negatives(
            edge_index, edge_type, mapping.clean_node_count, rdf_type_id, class_nodes
        )


def repo_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare_dataset(root: Path, dataset: str, vocabulary_condition: str | None = None) -> tuple[
    list[tuple[str, str, str]], list[tuple[str, str, str]],
    dict[str, list[tuple[str, str, str]]], MappingBundle, dict[str, str]
]:
    paths = {
        "train": root / "datasets" / f"{dataset}_train.owl",
        "validation": root / "datasets" / f"{dataset}_val.owl",
    }
    selected_test_conditions = (
        conditions(dataset) if vocabulary_condition is None else (vocabulary_condition,)
    )
    for condition in selected_test_conditions:
        paths[f"test:{condition}"] = root / "datasets" / f"{condition}_test.owl"
    loaded = {name: triples(load_graph(path)) for name, path in paths.items()}
    tests = {
        name.split(":", 1)[1]: value
        for name, value in loaded.items() if name.startswith("test:")
    }
    mapping_tests = (
        [tests[vocabulary_condition]] if vocabulary_condition is not None else tests.values()
    )
    mapping = make_mapping(loaded["train"], loaded["validation"], mapping_tests)
    return (
        loaded["train"], loaded["validation"], tests, mapping,
        {name: sha256_file(path) for name, path in paths.items()},
    )


def train_once(
    root: Path,
    config: TrainingConfig,
    condition_label: str,
    output_dir: Path,
    device: torch.device,
    vocabulary_condition: str | None = None,
) -> dict[str, object]:
    train, validation, _, mapping, input_hashes = prepare_dataset(
        root, config.dataset, vocabulary_condition
    )
    train_edges, train_types = (x.to(device) for x in tensorize(train, mapping))
    val_edges, val_types = (x.to(device) for x in tensorize(validation, mapping))
    rdf_type_id = mapping.relation_to_id.get(str(RDF.type))
    class_nodes = train_edges[1, train_types == rdf_type_id].unique() if rdf_type_id is not None else torch.empty(0, dtype=torch.long)

    set_seed(config.seed)
    model = CorrectedRGCN(
        len(mapping.node_to_id), len(mapping.relation_to_id), rdf_type_id
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    initialization_hash = parameter_hash(model)
    train_input_hash = stable_hash({"edges": train_edges.tolist(), "types": train_types.tolist()})
    validation_input_hash = stable_hash({"edges": val_edges.tolist(), "types": val_types.tolist()})
    val_neg_edges, val_neg_types = fixed_validation_negatives(
        val_edges, val_types, mapping, rdf_type_id, class_nodes, config.seed
    )
    validation_negative_hash = stable_hash(
        {"edges": val_neg_edges.tolist(), "types": val_neg_types.tolist()}
    )

    best_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    trajectory: list[dict[str, object]] = []
    started = time.perf_counter()
    for epoch in range(config.epochs + 1):  # preserve historical 0..300 behavior
        model.train()
        optimizer.zero_grad()
        set_seed(config.seed + epoch)
        z = model.encoder(train_edges, train_types)
        neg_edges, neg_types = relation_aware_negatives(
            train_edges, train_types, mapping.clean_node_count, rdf_type_id, class_nodes
        )
        loss = loss_for_edges(
            model, z, train_edges, train_types, neg_edges, neg_types,
            mapping.clean_node_count, mapping.clean_relation_count,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row: dict[str, object] = {"epoch": epoch, "training_loss": float(loss.detach())}
        if epoch % config.validation_interval == 0 or epoch == config.epochs:
            model.eval()
            with torch.no_grad():
                val_z = model.encoder(train_edges, train_types)
                val_loss = loss_for_edges(
                    model, val_z, val_edges, val_types, val_neg_edges,
                    val_neg_types, mapping.clean_node_count,
                    mapping.clean_relation_count,
                )
            row["validation_loss"] = float(val_loss)
            row["parameter_hash"] = parameter_hash(model)
            if float(val_loss) < best_loss:
                best_loss = float(val_loss)
                best_epoch = epoch
                best_state = clone_state(model)
        trajectory.append(row)
    elapsed = time.perf_counter() - started
    assert best_state is not None
    model.load_state_dict(best_state)

    run_dir = output_dir / condition_label
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    torch.save(best_state, checkpoint_path)
    mapping_payload = {
        "node_to_id": mapping.node_to_id,
        "relation_to_id": mapping.relation_to_id,
        "clean_node_count": mapping.clean_node_count,
        "clean_relation_count": mapping.clean_relation_count,
        "mapping_hash": mapping.mapping_hash,
        "policy": (
            "clean train+validation vocabulary first; current-condition test vocabulary appended; "
            "test edges excluded from message passing, optimization, negative sampling, "
            "validation, and checkpoint selection"
            if vocabulary_condition is not None else
            "clean train+validation vocabulary first; dataset-wide union of all 13 test "
            "vocabularies appended; test edges excluded from message passing, optimization, "
            "negative sampling, validation, and checkpoint selection"
        ),
    }
    (run_dir / "mapping.json").write_text(json.dumps(mapping_payload, indent=2, sort_keys=True), encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "condition_label": condition_label,
        "vocabulary_condition": vocabulary_condition,
        "config": asdict(config),
        "architecture": "two-layer RGCN(200, num_blocks=5) + DistMult",
        "training_input_hash": train_input_hash,
        "validation_input_hash": validation_input_hash,
        "validation_negative_hash": validation_negative_hash,
        "mapping_hash": mapping.mapping_hash,
        "initialization_hash": initialization_hash,
        "trajectory_hash": stable_hash(trajectory),
        "selected_epoch": best_epoch,
        "selected_validation_loss": best_loss,
        "selected_parameter_hash": parameter_hash(best_state),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "elapsed_seconds": elapsed,
        "input_sha256": input_hashes,
        "trajectory": trajectory,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "rdflib": rdflib.__version__,
            "platform": platform.platform(),
            "git_commit": repo_commit(root),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "argv": sys.argv,
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def task_for_predicate(dataset: str, predicate: str) -> str | None:
    if predicate == str(RDFS.subClassOf):
        return "subsumption"
    if predicate == str(RDF.type):
        return "membership"
    if predicate.startswith(namespace(dataset)):
        return "link_prediction"
    return None


@torch.no_grad()
def evaluate_condition(
    root: Path,
    dataset: str,
    condition: str,
    checkpoint_path: Path,
    mapping_path: Path,
    output_dir: Path,
    device: torch.device,
    vocabulary_condition: str | None = None,
) -> dict[str, object]:
    """Evaluate all historical-style targets and persist one row per query.

    Two populations are recorded in every row: ``all_transductive`` uses the
    dataset-wide, test-informed vocabulary but never test edges during message
    passing; ``clean_vocab_supported`` is the subset whose complete triple was
    present in the clean train/validation vocabulary.
    """
    evaluation_started = time.perf_counter()
    train, validation, tests, prepared_mapping, input_hashes = prepare_dataset(
        root, dataset, vocabulary_condition
    )
    mapping_payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping = MappingBundle(
        mapping_payload["node_to_id"], mapping_payload["relation_to_id"],
        mapping_payload["clean_node_count"], mapping_payload["clean_relation_count"],
        mapping_payload["mapping_hash"],
    )
    if mapping.mapping_hash != prepared_mapping.mapping_hash:
        raise ValueError("Persisted mapping does not match the current pinned inputs")
    train_edges, train_types = (x.to(device) for x in tensorize(train, mapping))
    rdf_type_id = mapping.relation_to_id.get(str(RDF.type))
    model = CorrectedRGCN(
        len(mapping.node_to_id), len(mapping.relation_to_id), rdf_type_id
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    z = model.encoder(train_edges, train_types)

    vocabulary_tests = (
        tests.values() if vocabulary_condition is None else [tests[vocabulary_condition]]
    )
    all_triples = train + validation + [edge for values in vocabulary_tests for edge in values]
    class_terms = {
        node for s, p, o in all_triples for node in (
            (s, o) if p == str(RDFS.subClassOf) else ((o,) if p == str(RDF.type) else ())
        )
    }
    individual_terms = {
        node for s, p, o in all_triples if p.startswith(namespace(dataset)) for node in (s, o)
    }
    clean_nodes = set(list(mapping.node_to_id)[:mapping.clean_node_count])
    clean_relations = set(list(mapping.relation_to_id)[:mapping.clean_relation_count])
    candidates = {
        "subsumption": sorted(mapping.node_to_id[x] for x in class_terms),
        "membership": sorted(mapping.node_to_id[x] for x in class_terms),
        "link_prediction": sorted(mapping.node_to_id[x] for x in individual_terms),
    }
    rows: list[dict[str, object]] = []
    for subject, predicate, obj in tests[condition]:
        task = task_for_predicate(dataset, predicate)
        if task is None:
            continue
        subject_id = mapping.node_to_id[subject]
        relation_id = mapping.relation_to_id[predicate]
        object_id = mapping.node_to_id[obj]
        candidate_ids = torch.tensor(candidates[task], dtype=torch.long, device=device)
        if not bool((candidate_ids == object_id).any()):
            candidate_ids = torch.cat((candidate_ids, torch.tensor([object_id], device=device)))
        negative_ids = candidate_ids[candidate_ids != object_id]
        positive_score = torch.sum(
            z[subject_id] * model.decoder.rel_emb[relation_id] * z[object_id]
        )
        negative_scores = torch.sum(
            z[subject_id].unsqueeze(0)
            * model.decoder.rel_emb[relation_id].unsqueeze(0)
            * z[negative_ids], dim=1,
        )
        rank = int((negative_scores >= positive_score).sum()) + 1
        supported = subject in clean_nodes and obj in clean_nodes and predicate in clean_relations
        rows.append({
            "dataset": dataset, "condition": condition, "task": task,
            "subject": subject, "predicate": predicate, "object": obj,
            "rank_one_based_pessimistic": rank,
            "candidate_count": int(candidate_ids.numel()),
            "clean_vocab_supported": supported,
            "subject_in_clean_vocab": subject in clean_nodes,
            "object_in_clean_vocab": obj in clean_nodes,
            "relation_in_clean_vocab": predicate in clean_relations,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    ranks_path = output_dir / f"{condition}_ranks.csv"
    with ranks_path.open("w", encoding="utf-8", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary: dict[str, object] = {
        "dataset": dataset, "condition": condition,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "mapping_hash": mapping.mapping_hash,
        "test_input_sha256": input_hashes[f"test:{condition}"],
        "vocabulary_condition": vocabulary_condition,
        "candidate_policy": (
            "condition-specific typed vocabulary from clean train, clean validation, and the "
            "current test condition; classes for subsumption/membership tails and individuals "
            "for link-prediction tails"
            if vocabulary_condition is not None else
            "dataset-wide typed vocabulary from clean train, clean validation, and all 13 test "
            "ontologies; classes for subsumption/membership tails and individuals for "
            "link-prediction tails"
        ),
        "rank_policy": "one-based pessimistic rank; ties count ahead",
        "tasks": {},
    }
    for task in ("subsumption", "membership", "link_prediction"):
        task_rows = [row for row in rows if row["task"] == task]
        supported_rows = [row for row in task_rows if row["clean_vocab_supported"]]
        summary["tasks"][task] = {
            "all_transductive_count": len(task_rows),
            "clean_vocab_supported_count": len(supported_rows),
            "excluded_from_clean_vocab_count": len(task_rows) - len(supported_rows),
            "all_transductive_mrr": (sum(1 / int(row["rank_one_based_pessimistic"]) for row in task_rows) / len(task_rows)) if task_rows else None,
            "clean_vocab_supported_mrr": (sum(1 / int(row["rank_one_based_pessimistic"]) for row in supported_rows) / len(supported_rows)) if supported_rows else None,
        }
        for population, population_rows in (
            ("all_transductive", task_rows),
            ("clean_vocab_supported", supported_rows),
        ):
            for k in (1, 5, 10):
                summary["tasks"][task][f"{population}_hits_at_{k}"] = (
                    sum(int(row["rank_one_based_pessimistic"]) <= k for row in population_rows)
                    / len(population_rows)
                    if population_rows else None
                )
    summary["evaluation_elapsed_seconds"] = time.perf_counter() - evaluation_started
    (output_dir / f"{condition}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def run_evaluation(args: argparse.Namespace) -> None:
    summary = evaluate_condition(
        Path(args.root).resolve(), args.dataset, args.condition,
        Path(args.checkpoint).resolve(), Path(args.mapping).resolve(),
        Path(args.output).resolve(), resolve_device(args.device),
        vocabulary_condition=args.vocabulary_condition,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def run_campaign(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    device = resolve_device(args.device)
    selected_datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    selected_seeds = range(42, 47) if args.seed is None else (args.seed,)
    total_models = len(selected_datasets) * len(selected_seeds)
    completed_models = skipped_models = completed_evaluations = skipped_evaluations = 0
    for dataset in selected_datasets:
        for seed in selected_seeds:
            run_dir = output / dataset / f"seed_{seed}"
            checkpoint = run_dir / "model" / "best.pt"
            mapping = run_dir / "model" / "mapping.json"
            manifest = run_dir / "model" / "manifest.json"
            model_number = completed_models + skipped_models + 1
            if checkpoint.exists() and mapping.exists() and manifest.exists() and not args.force:
                skipped_models += 1
                print(f"SKIP MODEL {dataset} seed={seed} ({model_number}/{total_models})", flush=True)
            else:
                config = TrainingConfig(dataset=dataset, seed=seed, epochs=args.epochs)
                print(f"TRAIN MODEL {dataset} seed={seed} ({model_number}/{total_models})", flush=True)
                train_once(root, config, "model", run_dir, device)
                completed_models += 1
            for condition in conditions(dataset):
                summary_path = run_dir / "evaluation" / f"{condition}_summary.json"
                if summary_path.exists() and not args.force:
                    skipped_evaluations += 1
                    print(f"SKIP EVAL {dataset} {condition} seed={seed}", flush=True)
                    continue
                print(f"EVAL {dataset} {condition} seed={seed}", flush=True)
                evaluate_condition(
                    root, dataset, condition, checkpoint, mapping,
                    run_dir / "evaluation", device,
                )
                completed_evaluations += 1
    print(json.dumps({
        "planned_models": total_models,
        "trained_now": completed_models,
        "skipped_models": skipped_models,
        "planned_evaluations": total_models * 13,
        "evaluated_now": completed_evaluations,
        "skipped_evaluations": skipped_evaluations,
    }, sort_keys=True))


def run_condition_campaign(args: argparse.Namespace) -> None:
    """Train and evaluate one independent model per dataset/condition/seed."""
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    device = resolve_device(args.device)
    selected_datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    selected_seeds = range(42, 47) if args.seed is None else (args.seed,)
    selected_conditions = {
        dataset: conditions(dataset) if args.condition is None else (args.condition,)
        for dataset in selected_datasets
    }
    planned = sum(len(selected_conditions[d]) * len(selected_seeds) for d in selected_datasets)
    trained = skipped_training = evaluated = skipped_evaluation = 0
    for dataset in selected_datasets:
        for condition in selected_conditions[dataset]:
            if condition not in conditions(dataset):
                raise ValueError(f"Condition {condition!r} does not belong to {dataset!r}")
            for seed in selected_seeds:
                run_dir = output / dataset / condition / f"seed_{seed}"
                model_dir = run_dir / "model"
                checkpoint = model_dir / "best.pt"
                mapping = model_dir / "mapping.json"
                manifest = model_dir / "manifest.json"
                if checkpoint.exists() and mapping.exists() and manifest.exists() and not args.force:
                    skipped_training += 1
                    print(f"SKIP TRAIN {dataset} {condition} seed={seed}", flush=True)
                else:
                    print(f"TRAIN {dataset} {condition} seed={seed}", flush=True)
                    train_once(
                        root, TrainingConfig(dataset, seed, args.epochs), "model",
                        run_dir, device, vocabulary_condition=condition,
                    )
                    trained += 1
                summary_path = run_dir / "evaluation" / f"{condition}_summary.json"
                if summary_path.exists() and not args.force:
                    skipped_evaluation += 1
                    print(f"SKIP EVAL {dataset} {condition} seed={seed}", flush=True)
                else:
                    print(f"EVAL {dataset} {condition} seed={seed}", flush=True)
                    evaluate_condition(
                        root, dataset, condition, checkpoint, mapping,
                        run_dir / "evaluation", device, vocabulary_condition=condition,
                    )
                    evaluated += 1
    print(json.dumps({
        "planned_training_runs": planned, "trained_now": trained,
        "skipped_training_runs": skipped_training, "planned_evaluations": planned,
        "evaluated_now": evaluated, "skipped_evaluations": skipped_evaluation,
    }, sort_keys=True))


def run_aggregate(args: argparse.Namespace) -> None:
    root = Path(args.output).resolve()
    summaries = []
    for path in sorted(root.rglob("evaluation/*_summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        seed_part = next(part for part in reversed(path.parts) if part.startswith("seed_"))
        payload["seed"] = int(seed_part.split("_", 1)[1])
        payload["summary_path"] = str(path)
        summaries.append(payload)
    aggregate = {
        "schema_version": 1,
        "expected_models": 20,
        "expected_evaluations": 260,
        "completed_evaluations": len(summaries),
        "complete": len(summaries) == 260,
        "runs": summaries,
    }
    destination = root / "campaign_aggregate.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(aggregate, indent=2, sort_keys=True), encoding="utf-8")
    csv_path = root / "campaign_metrics.csv"
    metric_fields = [
        "dataset", "condition", "seed", "task", "population", "count",
        "mrr", "hits_at_1", "hits_at_5", "hits_at_10",
        "checkpoint_sha256", "mapping_hash", "test_input_sha256",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_fields)
        writer.writeheader()
        for summary in summaries:
            for task, metrics in summary["tasks"].items():
                for population in ("all_transductive", "clean_vocab_supported"):
                    writer.writerow({
                        "dataset": summary["dataset"],
                        "condition": summary["condition"],
                        "seed": summary["seed"],
                        "task": task,
                        "population": population,
                        "count": metrics[f"{population}_count"],
                        "mrr": metrics[f"{population}_mrr"],
                        "hits_at_1": metrics[f"{population}_hits_at_1"],
                        "hits_at_5": metrics[f"{population}_hits_at_5"],
                        "hits_at_10": metrics[f"{population}_hits_at_10"],
                        "checkpoint_sha256": summary["checkpoint_sha256"],
                        "mapping_hash": summary["mapping_hash"],
                        "test_input_sha256": summary["test_input_sha256"],
                    })
    print(json.dumps({k: aggregate[k] for k in ("expected_models", "expected_evaluations", "completed_evaluations", "complete")}, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--root", default=".")
    evaluation.add_argument("--dataset", choices=DATASETS, required=True)
    evaluation.add_argument("--condition", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--mapping", required=True)
    evaluation.add_argument("--vocabulary-condition")
    evaluation.add_argument("--output", default="corrected_outputs/rgcn_evaluation")
    evaluation.add_argument("--device", default="auto")
    evaluation.set_defaults(func=run_evaluation)
    campaign = subparsers.add_parser("campaign")
    campaign.add_argument("--root", default=".")
    campaign.add_argument("--output", default="corrected_outputs/rgcn_campaign")
    campaign.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    campaign.add_argument("--seed", type=int, choices=range(42, 47))
    campaign.add_argument("--epochs", type=int, default=300)
    campaign.add_argument("--device", default="auto")
    campaign.add_argument("--force", action="store_true")
    campaign.set_defaults(func=run_campaign)
    condition_campaign = subparsers.add_parser("condition-campaign")
    condition_campaign.add_argument("--root", default=".")
    condition_campaign.add_argument(
        "--output", default="corrected_outputs/rgcn_condition_specific"
    )
    condition_campaign.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    condition_campaign.add_argument("--condition")
    condition_campaign.add_argument("--seed", type=int, choices=range(42, 47))
    condition_campaign.add_argument("--epochs", type=int, default=300)
    condition_campaign.add_argument("--device", default="auto")
    condition_campaign.add_argument("--force", action="store_true")
    condition_campaign.set_defaults(func=run_condition_campaign)
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--output", default="corrected_outputs/rgcn_campaign")
    aggregate.set_defaults(func=run_aggregate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
