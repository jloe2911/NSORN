# Corrected Chapter 3 R-GCN

This isolated module preserves the historical architecture, hyperparameters,
datasets, and seeds while keeping the original train, validation, and test files
in their declared roles. It never writes below `models/` or `datasets/`.

The mapping policy is transductive but edge-isolated: clean train/validation
terms receive the first contiguous IDs and the union of test vocabularies is
appended deterministically. Test edges never enter training, validation,
negative sampling, or checkpoint selection. This supports a comparator-like
diagnostic for test-only entities while allowing a clean-vocabulary-supported
primary population to be reported separately.

The campaign trains 20 independent models (four datasets, seeds 42--46) and
evaluates each selected checkpoint on all 13 conditions (260 evaluations).
It is resumable: an existing complete model is reused and an existing condition
summary is skipped. Use `--force` only to deliberately replace corrected runs.

A separate `condition-campaign` protocol aligns the training unit with the
historical Box2EL and OWL2Vec* + TransE runners: four datasets x 13 conditions
x five seeds are 260 independent training runs and 260 evaluations. Each run's
vocabulary is built only from clean train, clean validation, and that run's test
condition. The fixed-checkpoint protocol above remains available and unchanged.

## Environment

Use Python 3.12 and install `requirements-cuda.txt`. On an A40 server, install
the pinned CUDA 12.8 PyTorch wheel first, then the remaining requirements:

```bash
python3.12 -m venv .venv-rgcn
source .venv-rgcn/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r corrected_rgcn/requirements-cuda.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Deterministic CUDA execution requires this environment variable in every job:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

`requirements-cuda.txt` intentionally does not repeat `torch`, so the CUDA
wheel cannot be silently replaced by a CPU wheel.

Comparator coverage recovery:

```powershell
python -m corrected_rgcn.comparator_coverage
```

Evaluation writes a CSV row for every query rank plus a population summary:

```bash
python -m corrected_rgcn.experiment evaluate \
  --dataset OWL2DL-1 --condition OWL2DL-1_logical_1 \
  --checkpoint corrected_outputs/rgcn_pilot/OWL2DL-1/seed_42/model/best.pt \
  --mapping corrected_outputs/rgcn_pilot/OWL2DL-1/seed_42/model/mapping.json
```

Single-model pilot on the GPU server (one training run and 13 evaluations):

```bash
python -m corrected_rgcn.experiment campaign \
  --root "$PWD" --output "$PWD/corrected_outputs/rgcn_pilot" \
  --dataset OWL2DL-1 --seed 42 --epochs 300 --device cuda
```

Complete resumable campaign:

```bash
python -m corrected_rgcn.experiment campaign \
  --root "$PWD" --output "$PWD/corrected_outputs/rgcn_fixed_checkpoint" \
  --dataset all --epochs 300 --device cuda
```

## Condition-specific protocol

The largest dataset is `family`: its clean training ontology is 13,250,134
bytes (versus 3,026,443 bytes for the next-largest, `pizza_250`). Use a
representative high-noise condition for the university GPU pilot:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
/usr/bin/time -v python -u -m corrected_rgcn.experiment condition-campaign \
  --root "$PWD" --output "$PWD/corrected_outputs/rgcn_condition_pilot" \
  --dataset family --condition family_logical_1 --seed 42 \
  --epochs 300 --device cuda \
  2>&1 | tee "$PWD/corrected_outputs/rgcn_condition_pilot.log"
```

Do not extrapolate from the earlier OWL2DL-1 fixed-checkpoint pilot alone. The
training manifest records `elapsed_seconds`; the evaluation summary separately
records `evaluation_elapsed_seconds`. Use those two values from this largest-
dataset pilot to estimate the full 260-run campaign.

Report the two timings after the pilot (no retraining):

```bash
jq '{training_seconds: .elapsed_seconds}' \
  corrected_outputs/rgcn_condition_pilot/family/family_logical_1/seed_42/model/manifest.json
jq '{evaluation_seconds: .evaluation_elapsed_seconds}' \
  corrected_outputs/rgcn_condition_pilot/family/family_logical_1/seed_42/evaluation/family_logical_1_summary.json
```

Complete resumable condition-specific campaign:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$PWD/corrected_outputs/rgcn_condition_specific"
nohup python -u -m corrected_rgcn.experiment condition-campaign \
  --root "$PWD" --output "$PWD/corrected_outputs/rgcn_condition_specific" \
  --dataset all --epochs 300 --device cuda \
  > "$PWD/corrected_outputs/rgcn_condition_specific/campaign.log" 2>&1 &
echo $! > "$PWD/corrected_outputs/rgcn_condition_specific/campaign.pid"
```

Reissue the same command to resume. A run is skipped only when checkpoint,
mapping, manifest, and evaluation summary exist; never add `--force` to resume.

For an unattended server job, capture the process ID and log:

```bash
mkdir -p "$PWD/corrected_outputs/rgcn_fixed_checkpoint"
nohup python -u -m corrected_rgcn.experiment campaign \
  --root "$PWD" --output "$PWD/corrected_outputs/rgcn_fixed_checkpoint" \
  --dataset all --epochs 300 --device cuda \
  > "$PWD/corrected_outputs/rgcn_fixed_checkpoint/campaign.log" 2>&1 &
echo $! > "$PWD/corrected_outputs/rgcn_fixed_checkpoint/campaign.pid"
```

Monitor without changing the run:

```bash
tail -f "$PWD/corrected_outputs/rgcn_fixed_checkpoint/campaign.log"
ps -fp "$(cat "$PWD/corrected_outputs/rgcn_fixed_checkpoint/campaign.pid")"
find "$PWD/corrected_outputs/rgcn_fixed_checkpoint" -name manifest.json | wc -l
find "$PWD/corrected_outputs/rgcn_fixed_checkpoint" -name '*_summary.json' | wc -l
nvidia-smi
```

Reissuing the same campaign command resumes completed models/evaluations. Do
not add `--force` when resuming.

Aggregate all completed evaluations without training:

```bash
python -m corrected_rgcn.experiment aggregate \
  --output "$PWD/corrected_outputs/rgcn_fixed_checkpoint"
```

## Methodological boundaries

- Train, validation, and test files are never unioned or re-split.
- Checkpoint selection uses only clean validation data and fixed validation
  negatives; the selected state is cloned and reloaded.
- A single deterministic per-dataset mapping is used for every condition.
  Clean terms occupy the first contiguous IDs; the union of vocabulary from all
  13 test ontologies is appended. This is explicitly transductive.
- Test-only nodes and relations are excluded from training negative sampling and
  regularization. Their all-target scores are transductive diagnostics, not
  evidence of learned representations.
- Every evaluation reports both all-target transductive metrics and the
  clean-vocabulary-supported subset, with explicit counts. Per-query ranks are
  retained to permit metric recomputation without retraining.
- Historical `datasets/` and `models/` paths are read-only inputs. Generated
  files belong below `corrected_outputs/`, which is ignored by Git.
