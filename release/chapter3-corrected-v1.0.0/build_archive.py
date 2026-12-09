"""Build and verify the deterministic corrected Chapter 3 release archive.

This packages existing evidence only. It never imports experiment modules,
trains a model, evaluates a checkpoint, or writes below datasets/models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path


EXPERIMENT_COMMIT = "349fd5708bea0886ba5e37f68ece943dca232030"
ARCHIVE_ROOT = "NSORN-chapter3-corrected-v1.0.0"
FIXED_TIME = (2026, 12, 9, 0, 0, 0)
DATASETS = ("family", "OWL2DL-1", "pizza_100", "pizza_250")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob(root: Path, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{EXPERIMENT_COMMIT}:{path}"], cwd=root)


def zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{name}", FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def add(payloads: dict[str, bytes | Path], name: str, value: bytes | Path) -> None:
    if name in payloads:
        raise ValueError(f"duplicate archive path: {name}")
    payloads[name] = value


def collect(root: Path) -> tuple[dict[str, bytes | Path], dict[str, object]]:
    payloads: dict[str, bytes | Path] = {}
    pinned_sources = (
        "corrected_rgcn/__init__.py", "corrected_rgcn/experiment.py",
        "corrected_rgcn/METHODOLOGY.md", "corrected_rgcn/README.md",
        "corrected_rgcn/requirements-cuda.txt",
    )
    historical_sources = (
        "README.md", "pipeline_reasoner.py", "src/__init__.py", "src/elmodule.py",
        "src/gnn.py", "src/graph_model.py", "src/kge.py", "src/owl2vec.py", "src/utils.py",
    )
    for path in pinned_sources:
        add(payloads, path, git_blob(root, path))
    for path in historical_sources:
        add(payloads, f"historical/source/{path}", git_blob(root, path))

    campaign = root / "corrected_outputs" / "rgcn_fixed_checkpoint"
    for path in sorted(p for p in campaign.rglob("*") if p.is_file()):
        if path.name != "campaign.pid":
            add(payloads, path.relative_to(root).as_posix(), path)

    for dataset in DATASETS:
        conditions = [dataset] + [
            f"{dataset}_{kind}_{level}"
            for kind in ("gnn", "random", "logical")
            for level in ("0.25", "0.5", "0.75", "1")
        ]
        for path in (root / "datasets" / f"{dataset}_train.owl", root / "datasets" / f"{dataset}_val.owl"):
            add(payloads, path.relative_to(root).as_posix(), path)
        for condition in conditions:
            path = root / "datasets" / f"{condition}_test.owl"
            add(payloads, path.relative_to(root).as_posix(), path)

    audit = root / "corrected_outputs" / "rgcn_fixed_checkpoint_audit"
    for path in sorted(p for p in audit.rglob("*") if p.is_file()):
        add(payloads, f"audit/{path.relative_to(audit).as_posix()}", path)

    for method in ("box2el", "owl2vec"):
        base = root / "models" / "results" / method
        for path in sorted(base.glob("*.txt")):
            add(payloads, f"historical/results/{method}/{path.name}", path)

    current_files = {
        "release/README.md": root / "release" / "chapter3-corrected-v1.0.0" / "README.md",
        "release/RELEASE_NOTES.md": root / "release" / "chapter3-corrected-v1.0.0" / "RELEASE_NOTES.md",
        "release/build_archive.py": root / "release" / "chapter3-corrected-v1.0.0" / "build_archive.py",
        "audit_source/audit_fixed_checkpoint.py": root / "corrected_rgcn" / "audit_fixed_checkpoint.py",
        "requirements/requirements-rgcn-linux.txt": root / "requirements-rgcn-linux.txt",
        "requirements/historical-requirements.txt": root / "requirements.txt",
        "LICENSE": root / "LICENSE",
    }
    for name, path in current_files.items():
        add(payloads, name, path)

    counts = {
        "checkpoints": sum(name.endswith("/model/best.pt") for name in payloads),
        "model_manifests": sum(name.endswith("/model/manifest.json") for name in payloads),
        "entity_mappings": sum(name.endswith("/model/mapping.json") for name in payloads),
        "evaluation_summaries": sum(name.endswith("_summary.json") and "/evaluation/" in name for name in payloads),
        "evaluation_rank_files": sum(name.endswith("_ranks.csv") and "/evaluation/" in name for name in payloads),
        "dataset_files": sum(name.startswith("datasets/") for name in payloads),
        "historical_box2el_results": sum(name.startswith("historical/results/box2el/") for name in payloads),
        "historical_owl2vec_results": sum(name.startswith("historical/results/owl2vec/") for name in payloads),
        "comparative_mrr_figures": sum(name.startswith("audit/chapter3_figures/") and name.endswith("_chapter3_comparison_mrr.png") for name in payloads),
    }
    expected = {
        "checkpoints": 20, "model_manifests": 20, "entity_mappings": 20,
        "evaluation_summaries": 260, "evaluation_rank_files": 260,
        "dataset_files": 60, "historical_box2el_results": 52,
        "historical_owl2vec_results": 52, "comparative_mrr_figures": 12,
    }
    if counts != expected:
        raise RuntimeError(f"artifact count mismatch: actual={counts}, expected={expected}")
    integrity = json.loads((audit / "integrity_report.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "PASS":
        raise RuntimeError("audit integrity report is not PASS")
    manifest = {
        "archive": ARCHIVE_ROOT,
        "release_version": "v1.0.0",
        "experimental_commit": EXPERIMENT_COMMIT,
        "release_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "protocol": "corrected fixed-checkpoint R-GCN",
        "counts": counts,
        "integrity_status": "PASS",
        "historical_hits_boundary": {
            "stored_labels": ["Hits@1", "Hits@5", "Hits@10"],
            "actual_conventional_metrics": ["Hits@2", "Hits@6", "Hits@11"],
            "mrr_affected": False,
            "thesis_reports_only_mrr": True,
        },
        "excluded": [
            "virtual environments, caches and temporary files",
            "pilot, smoke and condition-specific corrected outputs",
            "historical comparator checkpoints and projected graph intermediates",
            "thesis manuscript files",
            "campaign.pid (ephemeral process identifier)",
        ],
    }
    add(payloads, "ARCHIVE_MANIFEST.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return payloads, manifest


def build(root: Path, output: Path) -> dict[str, object]:
    payloads, manifest = collect(root)
    hashes = {
        name: sha256_bytes(value) if isinstance(value, bytes) else sha256_file(value)
        for name, value in payloads.items()
    }
    checksum = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip.tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True, compresslevel=9) as archive:
            for name in sorted(payloads):
                value = payloads[name]
                archive.writestr(zip_info(name), value if isinstance(value, bytes) else value.read_bytes())
            archive.writestr(zip_info("SHA256SUMS.txt"), checksum)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()

    with zipfile.ZipFile(output) as archive:
        expected_names = {f"{ARCHIVE_ROOT}/{name}" for name in payloads} | {f"{ARCHIVE_ROOT}/SHA256SUMS.txt"}
        if set(archive.namelist()) != expected_names:
            raise RuntimeError("ZIP member set differs from planned payload")
        for name, expected_hash in hashes.items():
            if sha256_bytes(archive.read(f"{ARCHIVE_ROOT}/{name}")) != expected_hash:
                raise RuntimeError(f"ZIP verification failed: {name}")
        if archive.read(f"{ARCHIVE_ROOT}/SHA256SUMS.txt") != checksum:
            raise RuntimeError("internal checksum manifest verification failed")

    result = {
        **manifest, "zip_path": str(output), "zip_bytes": output.stat().st_size,
        "zip_sha256": sha256_file(output), "payload_files": len(payloads),
        "zip_entries": len(payloads) + 1, "verification": "PASS",
    }
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{result['zip_sha256']}  {output.name}\n", encoding="utf-8"
    )
    output.with_suffix(output.suffix + ".manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / "release_artifacts" / f"{ARCHIVE_ROOT}.zip").resolve()
    print(json.dumps(build(root, output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
