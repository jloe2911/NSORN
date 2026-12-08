# Chapter 3 (NSORN) precommittee audit

## Scope, provenance, and evidential standard

This is a targeted audit of the historical experiment implementation and the locally retained experiment artifacts. No model was trained, no noisy dataset was regenerated, no historical artifact was modified, and no thesis source was edited.

- Professor-inspected commit: `fc40828bd66b8e5d8e2b857ef55ef6d0b759db59`.
- Audit checkout: clean at exactly that commit before this report was created (`git rev-parse HEAD` and `git status --short`).
- The 2025 experiment outputs are ignored by Git (`datasets/`, `models/`) and therefore are not themselves commit-pinned. Their internal result timestamps and their agreement with the code provide execution evidence, but Git cannot authenticate their creation history.
- **Verified historical execution** below means that retained outputs (results, checkpoints, projected graphs, or generated noisy ontologies) corroborate the executable path. **Static-code observation** means that the behavior is certain for the inspected source but the exact historical runtime state is not fully serialized.
- Result files cover four datasets (`family`, `OWL2DL-1`, `pizza_100`, `pizza_250`), 13 conditions per dataset (clean plus 3 noise types at 4 requested levels), and 5 runs per condition. There are 52 result files per model. Embedded timestamps span 2025-11-22 to 2025-11-24.

## Executive findings

1. **R-GCN did use the protocol identified by the professor.** For every dataset/noise condition and seed, the code unions the original train, original validation, and condition-specific (noisy) test RDF graphs, shuffles all unioned edges, and creates fresh 10% validation, 20% test, and approximately 70% training partitions. It then trains a new model. Consequently, noisy evaluation triples can enter training, original training triples can enter evaluation, neither the training graph nor the parameters are fixed across noise conditions, and the reported R-GCN curves are not evaluation of one fixed trained reasoner under progressively noisy test inputs.
2. **Box2EL and the component labelled OWL2Vec do not perform that union/re-split.** They load the unchanged clean train and validation files and the condition-specific test file. Nevertheless, both instantiate and train a fresh model five times for every condition. Their training RDF graph is fixed across noise conditions, but learned parameters are not reused or held fixed.
3. **The “OWL2Vec” implementation is an OWL2Vec* ontology projection followed by a TransE knowledge-graph embedding model.** It does not implement OWL2Vec* random walks plus Word2Vec. This principally changes the method description and interpretation; the retained results are results for projection+TransE.
4. **The off-by-one Hits@K defect affects Box2EL and projection+TransE, but not R-GCN.** In the first two, a zero-based rank is counted using `rank <= K`, so the reported “Hits@1/5/10” are actually Hits@2/6/11 in conventional one-based terminology. Their MRR uses `1/(rank+1)` and is correct. R-GCN constructs one-based ranks and correctly uses `<= K`; its Hits and MRR formulas are correct.
5. No retained rank arrays or prediction arrays were found. Exact corrected Box2EL/TransE Hits cannot be derived from the aggregate result text. Projection+TransE has retained checkpoints and evaluation graphs/mappings, so corrected Hits can be obtained by evaluation only, without retraining. Box2EL has neither checkpoints nor ranks/predictions, so exact corrected Hits require either historical artifacts from elsewhere or retraining. R-GCN needs no metric correction.
6. Requested noise levels use the number of triples in the clean **test RDF graph** as the denominator, not the number of ABox assertions, held-out target triples, or candidate corruptions. Random and statistical generation frequently miss or exceed the requested number; logical generation can collapse duplicates and, for `family`, realizes only 13.46–28.56% despite requests of 25–100%.

## 1. R-GCN training and evaluation protocol

### Implementation

`src/gnn.py:315-325` loads `datasets/{dataset}_train.owl`, `datasets/{condition}_test.owl`, and `datasets/{dataset}_val.owl`, then unions all three graphs. `src/gnn.py:330-337` converts that union to edges and calls `split_edges(... test_ratio=0.2, val_ratio=0.1, seed=seed)`. `src/gnn.py:229-250` performs a seeded random permutation and assigns the first 10% to validation, the next 20% to test, and the remainder to training.

The executable runner at `src/gnn.py:454-483` iterates all 13 conditions, runs seeds 42–46, calls `train_gnn_reasoner(...)` for each condition/seed, and only then evaluates that newly trained model. Results are skipped only if the condition's result text file already exists (`src/gnn.py:460-465`).

Therefore:

- **Noisy evaluation triples entered the training candidate pool:** yes. Each noisy test graph is unioned before repartitioning. Approximately 70% of unique union edges are assigned to that run's training partition, subject to RDF set union and integer rounding.
- **Original training triples entered the test candidate pool:** yes. Original train edges are in the same union, of which approximately 20% is assigned to the new test partition.
- **Retrained for each noise condition:** yes, and for each of five seeds.
- **Fixed training graph across noise conditions:** no. Both union contents and seeded permutation inputs change with the condition.
- **Fixed learned parameters across noise conditions:** no.
- **What was evaluated:** the final in-memory model. Although `best_state` is selected by validation loss and saved at `src/gnn.py:341-364`, the function returns `model`, not a model loaded with `best_state` (`src/gnn.py:366`), and the runner immediately evaluates it (`src/gnn.py:473-476`). The saved “best” checkpoint is not the state used for the retained result table unless the final epoch happened to be best.

This protocol also means the labels “original train/validation/test” no longer describe the effective R-GCN partitions. The test set is condition- and seed-dependent, so values across noise conditions are not computed on a common evaluation set.

### Historical execution evidence

- `models/results/rgcn_reasoner/*.txt`: 52 condition result files, each containing five runs and means; embedded timestamps span 2025-11-22 15:05:49 to 2025-11-23 21:35:36.
- `models/RGCN_reasoner/{condition}/run_{0..4}_best.pt`: 260 expected checkpoints are present (52 × 5). A read-only SHA-256 inventory found **260 distinct hashes**, directly ruling out reuse of one saved parameter state across conditions or seeds.
- Representative evidence: `models/results/rgcn_reasoner/family.txt` and `models/RGCN_reasoner/family/run_0_best.pt`; the same layout exists for all conditions.

The artifacts establish that condition-specific training jobs ran and emitted distinct checkpoints/results. They do **not** serialize the shuffled edge partitions, node/relation mappings, training logs, CLI command lines, package lock, or the evaluated final state. Exact membership of a historical edge in train/validation/test therefore cannot be reconstructed with forensic certainty merely from a saved checkpoint. RDFLib iteration order precedes the seeded Torch permutation, so the seed alone is not a complete portable partition manifest.

## Equivalent verification: Box2EL

`src/elmodule.py:320-348` creates a new model five times per condition. Each run loads:

- clean `datasets/{dataset}_train.owl` (`src/elmodule.py:325`),
- condition-specific `datasets/{condition}_test.owl` (`src/elmodule.py:326`), and
- clean `datasets/{dataset}_val.owl` (`src/elmodule.py:327`).

It constructs an mOWL `Dataset` with those explicit roles (`src/elmodule.py:329-345`) and trains on the training ontology (`src/elmodule.py:109-210`). Evaluation reads the testing datasets (`src/elmodule.py:238-265`). There is no union/re-split in this path.

- Noisy test triples enter the Box2EL training ontology: **no, according to the executable path**.
- Original train triples enter the condition test file through repartitioning: **no repartitioning occurs**. However, the serialized RDF files can share schema/base triples. Direct RDF-set intersections between clean train and clean test are 135 (`family`), 590 (`OWL2DL-1`), and zero for the two Pizza files; blank-node serialization makes raw set intersection an imperfect semantic-overlap test. This is pre-existing split/schema overlap, not leakage caused by the model runner.
- Retrained for every condition: **yes**, five fresh models per condition.
- Training ontology fixed across conditions: **yes for a dataset**.
- Learned parameters fixed across conditions: **no**; new independent training occurs. No explicit seed is set in `run_box2el`.

Historical support is limited to 52 result files in `models/results/box2el/*.txt` (timestamps 2025-11-22 16:06:16 through 2025-11-24 08:12:30). No Box2EL checkpoint directory, rank arrays, prediction arrays, per-run configuration files, or logs are retained. The result layout supports execution of five runs per condition, but the absence of parameter artifacts makes execution provenance weaker than for the other models.

## Equivalent verification: component labelled OWL2Vec

`src/graph_model.py:84-108` assigns the clean train and validation files and the condition-specific test file to explicit mOWL dataset roles. `src/graph_model.py:115-130` projects each role separately. Only `train_graph` is selected for the training dataloader (`src/graph_model.py:380-428`; `src/owl2vec.py:63-94`). Thus noisy test triples are not fed to the training dataloader.

`src/owl2vec.py:106-162` creates a new output directory and new model for every condition/run, using seeds 42–46, TransE, 256 dimensions, margin 0.1, batch size 8192, learning rate 0.001, one negative, and 300 epochs (`src/owl2vec.py:125-145`). It does not reuse the clean model under noisy conditions.

- Noisy test triples enter training: **no, according to the executable path**.
- Original train triples enter test through repartitioning: **no repartitioning**; the same caveat about schema/base overlap in the serialized split files applies.
- Retrained for every condition: **yes**, five seeds each.
- Training projection fixed across conditions: **intended yes**, because it always projects the same clean train ontology. Condition-named train edge lists exist; their equality should not be confused with parameter reuse.
- Learned parameters fixed across conditions: **no**.

Historical evidence comprises 52 result files under `models/results/owl2vec/`, 260 `models/owl2vec/{dataset}/{condition}/run_{0..4}/model.pt` files, and projected `.edgelist` plus entity/property mapping `.tsv` files. A read-only SHA-256 inventory found **260 distinct model hashes**. Note that `src/owl2vec.py:96-100` saves every 25 epochs and testing reloads `model.pt` (`src/graph_model.py:436-443`), so the retained/evaluated checkpoint is the epoch-275 save, not the post-epoch-299 in-memory state.

## Protocol comparison

| Question | R-GCN | Box2EL | “OWL2Vec” projection+TransE |
|---|---|---|---|
| Effective train input | Fresh ~70% of union(clean train + clean val + condition test) | Clean train ontology | OWL2Vec* projection of clean train ontology |
| Effective test input | Fresh ~20% of the same union | Condition-specific test ontology | Separate projection of condition-specific test ontology |
| Same test set across conditions/seeds | No | Yes within each condition; clean held-out base plus that condition's noise | Yes within each condition; clean held-out base plus that condition's noise |
| Noise can be learned during reasoner training | Yes | No | No |
| Fresh training per condition | Yes | Yes | Yes |
| Fixed parameters across noise conditions | No | No | No |
| Retained parameters | 260 best-validation checkpoints, but results evaluate final in-memory models | None found | 260 epoch-275 checkpoints |
| Retained ranks/predictions | None found | None found | None found |

The three curves therefore do not share one experimental estimand. R-GCN measures performance after noise-dependent data mixing and retraining; Box2EL and projection+TransE measure independently retrained models on a fixed clean training ontology with noisy test ontologies. None measures a single fixed parameterization exposed to increasing test noise.

## 2. Hits@K and MRR

### R-GCN

`src/gnn.py:201-214` removes the true target from candidates and constructs a **one-based** rank as `count(negative_score >= positive_score) + 1`. `src/gnn.py:216-220` computes MRR as mean `1/rank` and Hits@K as `rank <= K`. There is no off-by-one error in this implementation.

Tie handling is pessimistic (`>=` counts tied negatives ahead), but internally consistent. This is not the professor's identified zero-based defect.

### Box2EL and projection+TransE

Both use zero-based positions from `torch.where(argsort(...) == true_tail)[0].item()`:

- Box2EL: `src/elmodule.py:278-292`.
- Projection+TransE: `src/graph_model.py:468-495`.

Both correctly calculate MRR as `1/(rank+1)`, but both test `rank <= 1`, `rank <= 5`, and `rank <= 10`. Correct zero-based comparisons are `< 1`, `< 5`, and `< 10`. Consequently:

- reported Hits@1 = conventional Hits@2,
- reported Hits@5 = conventional Hits@6,
- reported Hits@10 = conventional Hits@11.

The reported Hits values are inflated by the fraction of cases at one-based ranks 2, 6, and 11 respectively. MRR is numerically unaffected.

### Recoverability

- **R-GCN:** no correction required.
- **Projection+TransE:** exact corrected Hits are not directly recoverable from the aggregate text because rank histograms/predictions were not saved. They are recoverable **without retraining** by loading each retained checkpoint and rerunning evaluation on the retained projected graphs/mappings, changing only the aggregation boundary. That would be metric recomputation, not new model training, but it was deliberately not performed in this read-only report-first audit.
- **Box2EL:** exact corrected Hits are not recoverable from retained artifacts in this checkout. Only aggregate MRR/Hits text remains; many rank distributions are compatible with those rounded aggregates. Unless checkpoints/ranks/predictions exist elsewhere, exact corrected Hits require rerunning model training and evaluation.

## 3. What the historical “OWL2Vec” implementation is

The exact implementation is:

1. `OWL2VecStarProjector(bidirectional_taxonomy=True)` (`src/graph_model.py:12`, `src/graph_model.py:82`).
2. Separate projection of train, validation, and test ontologies to edge lists (`src/graph_model.py:115-130`).
3. A PyKEEN-style KGE module configured as `kge_model="transe"` (`src/owl2vec.py:129-145`; the TransE branch is in `src/kge.py:3-33`).
4. Pairwise ranking/BPR-like training with randomly corrupted tails (`src/owl2vec.py:46-94`).

There is no random-walk generator, walk corpus, `gensim.models.Word2Vec`, skip-gram/CBOW configuration, or Word2Vec model artifact in the inspected implementation or retained model tree. “OWL2Vec” is therefore an imprecise label: the ontology is projected using the OWL2Vec* projector, but embeddings are learned by TransE rather than by Word2Vec over random walks.

Supporting artifacts include condition-specific projected edge lists and mappings under `models/owl2vec/{dataset}/` and TransE state dictionaries at `models/owl2vec/{dataset}/{condition}/run_{0..4}/model.pt`.

This issue changes **method identity and interpretation**. It does not, by itself, invalidate the numbers as measurements of the implemented projection+TransE system; it invalidates attributing them to the standard random-walk/Word2Vec OWL2Vec* pipeline.

## 4. Noise definitions, denominators, and realized proportions

### Shared denominator and placement

`add_noise.py:16-19` loads `datasets/{dataset}_test.owl`. The requested target is based on `len(g_no_noise)`, i.e. all distinct RDF triples in that clean test serialization. The noisy triples are saved separately in `datasets/noise/{dataset}_{type}_{level}.owl`, while a noisy test ontology is saved to `datasets/{dataset}_{type}_{level}_test.owl` (`add_noise.py:149-187`).

Thus “25/50/75/100% noise” is a requested number of additions relative to the entire clean test RDF graph, including schema/structural triples—not a verified contamination fraction among target ABox assertions. Noise is additive except that logical generation first removes triples whose object is in the OWL or RDFS namespaces (`src/noise.py:63-78`, `src/noise.py:205-210`), so the logical noisy test can also omit clean triples.

### Random noise

`src/noise.py:86-116` samples `int(level * len(clean_test))` existing RDF triples without replacement, randomly replaces either subject or object using the graph-wide subject/object sets, and adds the candidate only if it differs and is absent from the clean graph. Rejected candidates are **not retried**. RDFLib graphs deduplicate repeated accepted candidates. Therefore realized counts are normally below requested counts.

### Statistical noise (files labelled `gnn`)

One R-GCN is trained on a 70/10/20 split of the clean test graph (`add_noise.py:131-140`; `src/noise.py:118-125`) and reused by the generator for all four levels (`add_noise.py:163-175`). `src/noise.py:127-164` computes embedding cosine similarities, chooses the lowest-scoring node pairs per relation, excludes existing edges, and adds relation-labelled pairs. The per-relation request is `int(level * len(clean_test) / number_of_relations)`, followed by top-k selection and a `row < col` filter. There is no final global trim/deduplication to the requested count. Consequently the realized total may be below or above the requested target. This is model-guided low-similarity edge addition, not statistical sampling from an empirical corruption distribution.

### Logical noise

`src/noise.py:185-334` attempts disjoint-class assertions, disjoint-property assertions, domain violations, and range violations; if too few candidate list entries exist it creates fake individuals. Candidates already in the clean graph are rejected (`src/noise.py:279-280`). The target is `int(level * len(clean_test))` (`src/noise.py:205`). The implementation sizes/trims a Python list, but adds it to RDFLib graphs, where duplicate triples collapse. It does not deduplicate before comparing list length to the target, explaining substantial shortfalls, especially for `family`.

### Recovered requested and realized counts

The following are read directly from the retained clean test and noise-only RDF graphs. `realized %` is `100 * len(noise-only graph) / len(clean test graph)`. Counts after RDF/XML parsing are distinct RDF triples.

| Dataset (clean-test denominator) | Noise | 25%: requested / realized (%) | 50% | 75% | 100% |
|---|---|---:|---:|---:|---:|
| family (28,987) | random | 7,246 / 6,449 (22.248%) | 14,493 / 12,754 (43.999%) | 21,740 / 18,924 (65.284%) | 28,987 / 24,975 (86.159%) |
| family (28,987) | statistical | 7,246 / 7,300 (25.184%) | 14,493 / 14,491 (49.991%) | 21,740 / 21,811 (75.244%) | 28,987 / 29,054 (100.231%) |
| family (28,987) | logical | 7,246 / 3,902 (13.461%) | 14,493 / 4,990 (17.215%) | 21,740 / 5,370 (18.526%) | 28,987 / 8,279 (28.561%) |
| OWL2DL-1 (1,462) | random | 365 / 357 (24.419%) | 731 / 714 (48.837%) | 1,096 / 1,078 (73.735%) | 1,462 / 1,426 (97.538%) |
| OWL2DL-1 (1,462) | statistical | 365 / 400 (27.360%) | 731 / 727 (49.726%) | 1,096 / 1,077 (73.666%) | 1,462 / 1,474 (100.821%) |
| OWL2DL-1 (1,462) | logical | 365 / 365 (24.966%) | 731 / 731 (50.000%) | 1,096 / 1,096 (74.966%) | 1,462 / 1,462 (100.000%) |
| pizza_100 (4,701) | random | 1,175 / 1,112 (23.655%) | 2,350 / 2,198 (46.756%) | 3,525 / 3,317 (70.559%) | 4,701 / 4,399 (93.576%) |
| pizza_100 (4,701) | statistical | 1,175 / 1,128 (23.995%) | 2,350 / 2,260 (48.075%) | 3,525 / 3,500 (74.452%) | 4,701 / 4,598 (97.809%) |
| pizza_100 (4,701) | logical | 1,175 / 1,175 (24.995%) | 2,350 / 2,350 (49.989%) | 3,525 / 3,525 (74.984%) | 4,701 / 4,701 (100.000%) |
| pizza_250 (5,941) | random | 1,485 / 1,383 (23.279%) | 2,970 / 2,758 (46.423%) | 4,455 / 4,179 (70.342%) | 5,941 / 5,526 (93.015%) |
| pizza_250 (5,941) | statistical | 1,485 / 1,443 (24.289%) | 2,970 / 3,088 (51.978%) | 4,455 / 4,526 (76.182%) | 5,941 / 6,049 (101.818%) |
| pizza_250 (5,941) | logical | 1,485 / 1,485 (24.996%) | 2,970 / 2,970 (49.992%) | 4,455 / 4,455 (74.987%) | 5,941 / 5,941 (100.000%) |

The small percentage differences where realized count equals the integer target are due to flooring. The larger differences are generator behavior, not rounding.

## 5. Effect classification

| Issue | Numerical results | Interpretation |
|---|---|---|
| R-GCN union and fresh split | Yes: changes training and evaluated edges for every condition/seed | Yes: not fixed-model robustness and not evaluation on the original test split |
| Box2EL/TransE retraining per condition | Results are valid for independent retraining, but not directly paired fixed-parameter comparisons | Yes: curves combine test-noise effects with training stochasticity |
| Box2EL/TransE Hits off-by-one | Yes, all reported Hits@1/5/10 are inflated | Yes; MRR remains usable |
| R-GCN Hits/MRR | No identified off-by-one; formulas correct | No correction needed, separate protocol caveat remains |
| OWL2Vec* label | Numbers remain those of implemented system | Yes: method is OWL2Vec* projection + TransE, not walks + Word2Vec |
| Requested vs realized noise | Yes: x-axis/requested levels do not equal realized corruption proportions | Yes: especially severe for family logical noise |
| Denominator is all test RDF triples | Not a calculation error once stated, but affects magnitude | Yes: levels are not percentages of target ABox/evaluation triples |

## 6. Minimum manuscript corrections

1. Replace the R-GCN protocol description with the actual one: for every condition and seed, clean train + clean validation + condition test were unioned, reshuffled, repartitioned 70/10/20, and a new R-GCN was trained. State plainly that noise could enter training and that the effective test set changed across conditions and seeds. Do not describe the R-GCN results as evaluation on the original held-out test set or as a fixed trained model's robustness.
2. State that Box2EL and projection+TransE used the clean training ontology and condition-specific noisy test ontology, but were independently retrained five times for every condition. Remove any claim that learned parameters were held fixed across noise levels.
3. Rename the OWL2Vec method in Chapter 3 to **“OWL2Vec* ontology projection + TransE”** (or equivalent) and replace random-walk/Word2Vec implementation claims with the exact configuration above.
4. Correct the metric definition. Preserve MRR. For Box2EL and projection+TransE, either (a) recompute Hits from retained evaluation state where possible, or (b) remove/mark the affected Hits columns and state that the historical labels correspond to Hits@2/6/11. Do not relabel the numerical values as corrected Hits@1/5/10.
5. Define each noise generator operationally and say that requested levels were targets relative to all clean-test RDF triples. Report realized proportions (at minimum, in a supplementary table) and use realized rather than requested levels when making quantitative dose-response claims. Explicitly flag the family logical shortfall.
6. Qualify cross-model comparisons because the R-GCN estimand differs from those of Box2EL and projection+TransE.

These are the minimum corrections needed to make the historical results accurately described. They do not require changing historical files.

## 7. Are additional experiments strictly necessary?

**For a transparent correction of what was historically run: no.** The protocol, implementation identity, metric defect, and realized noise levels can be disclosed from retained evidence. MRR can be retained for all models, and R-GCN Hits need no off-by-one correction.

**For exact conventional Hits@K tables:** projection+TransE requires evaluation-only recomputation, not retraining. Box2EL requires locating missing historical checkpoints/ranks/predictions or retraining; otherwise its affected Hits should be withdrawn or explicitly relabelled as historical Hits@2/6/11.

**For the stronger scientific claim of comparable fixed-model robustness on one held-out test set:** new controlled experiments would be necessary, particularly for R-GCN. The historical R-GCN outputs cannot be transformed into that design because the effective partitions and evaluated final model states were not saved. Such corrective experiments are not required merely to report the historical work honestly, but they are required if the thesis continues to make the stronger fixed-protocol claim.

## 8. Unresolved uncertainties

- The ignored `datasets/` and `models/` trees have no manifest, checksums, commit identifier, command capture, or immutable archive. Internal timestamps and complete expected layouts support historical execution but do not cryptographically bind outputs to a source commit.
- Result creation (2025-11-22 to 2025-11-24) straddles commit `cef3ba8` (2025-11-23 15:26) and precedes commit `cf5e5fa` (2025-11-24 14:09), which renamed the OWL2DL experiment key/namespace. The present paths show that the `OWL2DL-1` variant ran, but the exact uncommitted/local source state used for every OWL2DL job is not recorded.
- R-GCN shuffled partitions, node/relation mappings, final evaluated states, and full logs are absent. Exact historical edge membership and exact rerun equivalence are unresolved.
- Box2EL random seeds, checkpoints, predictions, and ranks are absent. The five-run result text alone cannot establish exact RNG state or recover corrected Hits.
- Projection+TransE has checkpoints and projected evaluation inputs, but no saved ranks/predictions. Evaluation-only recomputation should first pin the historical dependency environment and confirm checkpoint/mapping compatibility.
- Noise-only graphs establish realized distinct RDF triples, but sanitization replaces blank nodes with synthetic IRIs. Comparing noisy-test files directly against clean-test files therefore overcounts apparent set differences; the noise-only artifacts are the appropriate retained source for realized addition counts.
- No audit was made of thesis prose or tables themselves, by instruction. The mapping from every result file to every manuscript cell remains to be checked during the manuscript-correction stage.

## Key evidence paths

- Protocol runners: `pipeline_reasoner.py:11-32`, `src/gnn.py:312-483`, `src/elmodule.py:310-362`, `src/owl2vec.py:106-163`.
- Metrics: `src/gnn.py:175-222`, `src/elmodule.py:238-300`, `src/graph_model.py:441-507`.
- Projection/KGE identity: `src/graph_model.py:82-130`, `src/owl2vec.py:46-100`, `src/owl2vec.py:129-145`, `src/kge.py:3-33`.
- Dataset split construction: `split.py:75-122`; the later graph-level alternative is in `train_test_val_split.py:75-258`.
- Noise generation: `add_noise.py:16-19`, `add_noise.py:128-188`, `src/noise.py:63-164`, `src/noise.py:185-334`.
- Historical result tables: `models/results/{rgcn_reasoner,box2el,owl2vec}/*.txt`.
- R-GCN checkpoints: `models/RGCN_reasoner/{condition}/run_{0..4}_best.pt`.
- Projection+TransE artifacts: `models/owl2vec/{dataset}/{condition}/run_{0..4}/model.pt` and `models/owl2vec/{dataset}/*.{edgelist,tsv}`.
- Clean/noisy inputs and noise-only graphs: `datasets/{dataset}_{train,val,test}.owl`, `datasets/{condition}_test.owl`, `datasets/noise/{condition}.owl`.
