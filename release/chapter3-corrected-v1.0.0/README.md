# NSORN corrected Chapter 3 reproducibility archive

## Scope

This minimal archive preserves the completed corrected fixed-checkpoint R-GCN
campaign used to reassess Chapter 3 of the thesis. It contains 20 independently
trained checkpoints (four datasets, seeds 42--46), 20 entity/relation mappings,
20 model manifests, and 260 fixed-checkpoint evaluations (13 conditions per
dataset and seed). Each evaluation includes its summary and per-query ranks.

The experimental implementation is pinned to Git commit
`349fd5708bea0886ba5e37f68ece943dca232030`. The release tag contains later
audit and packaging code, but no later source is presented as the code that
produced the checkpoints.

No experiment was rerun to prepare this archive and no thesis file was changed.
The aggregate tables and figures were recomputed only from the saved rank CSVs.

## Archive layout

- `corrected_rgcn/`: implementation and instructions exactly as stored at the
  experimental commit.
- `corrected_outputs/rgcn_fixed_checkpoint/`: 20 checkpoints, mappings and
  manifests; 260 summary JSON files and 260 rank CSV files; campaign aggregates.
- `datasets/`: the 60 retained train, validation and test OWL inputs referenced
  by the manifests.
- `audit/`: independent integrity report, aggregate CSV files, LaTeX table,
  comparative MRR figures, and the audit report.
- `historical/results/box2el/`: 52 retained Box2EL result summaries.
- `historical/results/owl2vec/`: 52 retained summaries for the method more
  precisely described as OWL2Vec* ontology projection + TransE.
- `historical/source/`: historical evaluator/training source from the
  experimental commit, retained to document the comparator protocol.
- `release/`: this guide, release notes, and the packaging script.
- `requirements/`: the corrected Linux/CUDA environment freeze, the concise
  corrected dependency file, and the historical repository requirements.
- `ARCHIVE_MANIFEST.json`: machine-readable provenance, counts and exclusions.
- `SHA256SUMS.txt`: SHA-256 for every other archive payload.

## Corrected R-GCN protocol

For each dataset and seed, one two-layer R-GCN was trained on the retained clean
training ontology. Checkpoint selection used only the clean validation ontology
and fixed validation corruptions. The selected checkpoint was reused unchanged
for the clean test condition and all twelve noisy test conditions.

The vocabulary is dataset-wide and transductive: clean train/validation symbols
are assigned first, followed by symbols found across all thirteen test
ontologies. Test assertions do not enter message passing, optimization,
negative sampling, regularization, validation, or checkpoint selection.
Test-only embeddings remain randomly initialized. Results therefore retain both
the prespecified `all_transductive` population and a
`clean_vocab_supported` diagnostic population.

The archive audit independently reconstructs input and mapping hashes, verifies
minimum-validation-loss checkpoint selection, checks that one checkpoint and
mapping are reused across all conditions, and recomputes all 260 summaries from
one-based pessimistic per-query ranks.

## Historical comparator protocols and limitations

Historical Box2EL and OWL2Vec* projection + TransE trained a fresh model for
each dataset, noise condition and run. Their vocabularies were condition-specific
and included the current test ontology signature. Test assertions were not used
as positive training examples, but test-only entities could participate in
negative sampling; Box2EL could also update them through dense ABox labels.
They did not use the corrected R-GCN validation-selected fixed-checkpoint policy.
Their MRR curves are retained as historical comparators, not as controlled
architecture-only comparisons with the corrected R-GCN.

Box2EL retained only aggregate text results. Exact conventional Hits@K and
per-query ranks cannot be recovered without rerunning training, which was
prohibited. The OWL2Vec* projection + TransE checkpoints were available outside
this minimal archive, but evaluation was not rerun during archive preparation.

### Historical Hits@K indexing error

The historical evaluators stored zero-based ranks but tested `rank <= K` for
labels Hits@1, Hits@5 and Hits@10. Those columns therefore measure conventional
Hits@2, Hits@6 and Hits@11. MRR used `1 / (rank + 1)` and is unaffected.

The thesis reports only MRR. Consequently, the indexing error does not change
the metric values reported in the thesis. Historical Hits columns remain in the
raw result files as provenance and must not be presented as conventional
Hits@1/5/10.

## Verification without training or evaluation

From the extracted archive root, verify every payload:

```bash
sha256sum -c SHA256SUMS.txt
```

On PowerShell:

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
  $hash, $path = $_ -split '  ', 2
  if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLower() -ne $hash) {
    throw "Checksum mismatch: $path"
  }
}
```

The machine-readable `audit/integrity_report.json` must report `"status":
"PASS"`, 20 checkpoints/mappings/manifests, and 260 evaluation summaries and
rank files.

## Reproduction instructions

Reproduction is distinct from archive verification and launches training. On a
Linux CUDA 12.8 system with Python 3.12:

```bash
python3.12 -m venv .venv-rgcn
source .venv-rgcn/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r corrected_rgcn/requirements-cuda.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m corrected_rgcn.experiment campaign \
  --root "$PWD" --output "$PWD/reproduced_outputs/rgcn_fixed_checkpoint" \
  --dataset all --epochs 300 --device cuda
```

Use a new output directory; do not overwrite archived evidence. Reproduced CUDA
floating-point bytes are not guaranteed to match across hardware/software
stacks. Compare manifests, protocol fields and recomputed metrics, and preserve
the new environment provenance. The archive itself requires no training.

## Exclusions

The archive omits virtual environments, caches, intermediate model directories,
historical comparator checkpoints/projected graphs, pilot/smoke outputs,
condition-specific corrected R-GCN code/results, and thesis files. These are not
needed to verify the corrected 20-checkpoint/260-evaluation campaign. Historical
comparator checkpoints are omitted for minimality; the retained aggregate
results and protocol source are sufficient for the Chapter 3 MRR comparison but
not for reconstruction of conventional historical Hits@K.
