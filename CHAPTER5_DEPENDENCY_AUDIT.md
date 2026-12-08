# Chapter 5 dependency audit for corrected Chapter 3 R-GCN results

## Scope and provenance

This was a read-only inspection of the Enhanced-GAT repository on branch
`thesis-submission` at commit `59aecbdc9a0d5f8783331274bf6c2b721fb91d14`.
No Enhanced-GAT files or experiments were modified or rerun. The repository
does not contain the thesis manuscript or numbered Chapter 5 tables/figures, so
the findings below identify repository artifacts and the manuscript claims they
can support; final thesis table and figure numbers must be mapped in the thesis
source separately.

## Direct dependencies

No tracked Enhanced-GAT source, result file, analysis report, or plotting
notebook imports historical NSORN R-GCN checkpoints or parses historical NSORN
R-GCN result files. Searches for `R-GCN` and `RGCN` found no Chapter 3 result
dependency. The checked-in Chapter 5 result files contain only the Enhanced-GAT
variants `GAT`, `2-Hop GAT`, and `Filtered 2-Hop GAT`.

Accordingly, corrected Chapter 3 R-GCN values do not require retraining or
numerically changing the checked-in Enhanced-GAT models or their within-family
tables and figures.

## Comparisons and interpretations that must be revisited

The following Chapter 5-facing artifacts establish a comparison to the NSORN
experimental setting and therefore need interpretation review when corrected
R-GCN results are inserted into the thesis:

- `README.md:12,73-75` calls `src/nsorn_protocol.py` the protocol used for thesis
  comparison and describes it as a direct NSORN comparison.
- `src/nsorn_protocol.py` and the `*_test_nsorn_protocol.txt` files implement and
  retain condition-specific Enhanced-GAT runs. They must not be described as
  sharing the corrected R-GCN fixed-checkpoint training design.
- `plot_results.ipynb` generates the 12 per-dataset/per-noise-type mean-MRR
  figures from those condition-specific Enhanced-GAT result files.
- `plot_boxplot.ipynb` generates membership and link-prediction MRR boxplots for
  the four datasets from the same condition-specific result files.
- Any Chapter 5 table or prose that places Enhanced-GAT beside Chapter 3 R-GCN,
  calls the protocols directly comparable, ranks methods across those values,
  or attributes differences solely to architecture depends on the historical
  R-GCN results and must be updated after corrected aggregation.
- The revised primary corrected R-GCN protocol is condition-specific: historical
  Box2EL, OWL2Vec* projection + TransE, Enhanced-GAT's NSORN protocol, and the
  aligned R-GCN now all train one model per condition and seed. The R-GCN total
  is 260 training runs and 260 evaluations. This improves training-unit and
  vocabulary-scope comparability, but does not make objectives, negative
  sampling pools, or regularization identical; claims of complete protocol
  identity or architecture-only causation remain unsupported.
- The earlier corrected R-GCN fixed-checkpoint outputs remain a separately
  labelled sensitivity analysis (20 checkpoints and 260 evaluations) and must
  not be mixed into tables described as the aligned primary comparison.

## Related but not numerically dependent

`analysis/path_coverage_report.md`,
`analysis/nsorn_membership_nonoverlap_coverage.md`, and their generated CSV/TeX
tables analyze structural coverage of the NSORN split files. They do not consume
historical R-GCN metrics and need no numerical recomputation merely because the
R-GCN results change. Their interpretation remains relevant to any explanation
of corrected R-GCN membership/subsumption performance.

## Required Chapter 5 update boundary

After the corrected R-GCN campaign, update only manuscript comparisons that
quote, plot, rank, or interpret R-GCN values. Preserve Enhanced-GAT experimental
outputs unless a separate protocol-alignment study is explicitly authorized.
