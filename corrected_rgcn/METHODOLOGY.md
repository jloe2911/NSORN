# Chapter 3 corrected R-GCN methodology

## Fixed-checkpoint design

The corrected experiment trains five independent models per dataset with seeds
42--46: 20 training runs in total. Each best checkpoint is evaluated unchanged
against the clean test ontology and the 12 noisy test ontologies, producing 260
evaluations. This isolates sensitivity to corrupted evaluation targets from
condition-specific training stochasticity.

The mapping is deliberately dataset-wide and transductive. It is constructed
deterministically from clean training, clean validation, and the union of terms
and predicates occurring in all 13 test ontologies. Test assertions are never
used as message-passing edges, positive examples, validation examples, or for
checkpoint selection. IDs belonging only to test vocabulary are excluded from
negative sampling and regularization. Their randomly initialized embeddings are
therefore untrained, and all-target results must be interpreted accordingly.

Training preserves the historical two-layer 200-dimensional R-GCN with five
basis blocks, ReLU, dropout 0.2, DistMult decoder, Adam at 0.01, one negative per
positive within each relation, gradient clipping at 1.0, L2 coefficient 0.01,
validation every 50 epochs, and epochs 0--300 inclusive. RDF.type negatives use
training-observed class tails; other negatives draw only from the clean node ID
range. Fixed validation negatives are generated once per seed. The lowest clean
validation loss selects a deep-cloned checkpoint, which is reloaded for every
condition evaluation.

## Historical comparator behavior

Box2EL constructs its mOWL `Dataset` from clean train, clean validation, and the
current condition test ontology. Its class, individual, and object-property
tables therefore include test signatures. Test-only class and individual
embeddings are allocated and can be updated through all-individual ABox labels
or negative sampling. Test triples are not filtered. Ranking uses all dataset
classes for subsumption/membership tails and all dataset individuals for link
prediction tails.

Projection+TransE also creates node IDs from projected train, validation, and
test graphs plus ontology signatures. Its training negative tails are sampled
from that full node table, so test-only nodes can be trained as negatives. Its
relation table originates from the training projection; unseen test relations
are mapped to an added `<UNK>` ID. Test triples are not excluded. Ranking uses
the union-signature class or individual candidate tables.

Unlike corrected R-GCN, the historical Box2EL and projection+TransE experiments
created a fresh model for each condition (260 training runs per method). Their
vocabularies were condition-specific, built from clean train/validation plus the
current condition test ontology. The corrected fixed-checkpoint R-GCN therefore
answers a different question: sensitivity of unchanged learned parameters to
corrupted evaluation targets. Cross-method curves are not controlled estimates
of the same training protocol.

Consequently, filtering corrected R-GCN to clean-vocabulary-supported triples
alone would change the historical evaluation population. The correction keeps
two explicitly labelled populations:

1. `all_transductive`: every target with a dataset-wide typed candidate set;
   test-only representations remain untrained and are disclosed as such.
2. `clean_vocab_supported`: a sensitivity population requiring subject,
   predicate, and object to occur in clean train or validation.

The all-target result is closest to the historical comparator population, while
the supported subset separates performance that can be attributed to trained
vocabulary. Neither population feeds test edges into optimization.

Exact recovered projection+TransE counts are in
`evidence/comparator_coverage.csv`. They are also a strong proxy for Box2EL's
target population because both consume the same OWL roles, but Box2EL did not
retain per-query targets or ranks; exact Box2EL post-preprocessing coverage is
therefore not independently recoverable from its result text.

## Condition-specific alignment protocol

The aligned protocol is intentionally separate from the fixed-checkpoint design.
It creates 260 models and evaluations: one for each dataset, condition, and seed
42--46. The clean train and validation files remain in their declared roles.
Only the current test condition contributes vocabulary allocation and typed
evaluation candidates; none of its assertions contributes message-passing
edges, positives, negatives, validation loss, or checkpoint selection.

This matches the historical comparators' condition-specific model and vocabulary
scope without copying their leakage into optimization. Historical Box2EL builds
an mOWL `Dataset(train, validation, current test)`. Its class/individual tables
therefore include current-test signatures, and its GCI and object-property
negative sampling draws from those full tables. It uses Adam without explicit
weight decay; geometric module constraints provide model-specific inductive
regularization.

Historical OWL2Vec* + TransE likewise builds its node table from projected clean
train, clean validation, current test, and ontology signatures. PyKEEN training
uses the clean projected triples but its entity table contains test-signature
nodes, so they may be selected as corruptions. The runner specifies one negative
per positive and `weight_decay=0.0`; TransE's own representation constraints are
model-specific. Its relation table comes from training projection and unseen
test relations use `<UNK>`.

The aligned R-GCN retains its historical corrected choices: relation-aware tail
corruption restricted to clean vocabulary, one negative per positive, and L2
coefficient 0.01 over clean-node encoded representations and clean relation
embeddings. Thus training-unit and vocabulary scope are aligned, while negative
candidate scope, objective, and regularization remain architecture-specific and
explicitly documented rather than silently harmonized. Changing those choices
would be a separate sensitivity experiment and is not part of this campaign.
