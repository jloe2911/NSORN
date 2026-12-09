# NSORN corrected Chapter 3 experiments v1.0.0

This immutable release archives the corrected fixed-checkpoint R-GCN campaign:

- 20 validation-selected checkpoints, mappings and experiment manifests;
- 260 evaluation summaries and 260 per-query rank files;
- retained input ontologies and exact experimental source at commit
  `349fd5708bea0886ba5e37f68ece943dca232030`;
- independently regenerated aggregates, comparative MRR figures and a PASS
  integrity audit;
- historical Box2EL and OWL2Vec* ontology projection + TransE MRR results,
  with protocol and comparability limitations;
- explicit documentation that historical zero-based `rank <= K` columns are
  conventional Hits@2/6/11, not Hits@1/5/10; MRR is unaffected and the thesis
  reports only MRR;
- pinned dependency requirements, reproduction instructions, internal payload
  checksums, and an outer SHA-256 checksum.

No experiment was rerun and no thesis file was modified during preparation.
