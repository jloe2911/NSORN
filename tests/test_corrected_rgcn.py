import torch

from corrected_rgcn.experiment import (
    DATASETS,
    clone_state,
    conditions,
    make_mapping,
    stable_hash,
)


def test_mapping_keeps_clean_vocabulary_first_and_is_condition_order_invariant():
    train = [("a", "r", "b")]
    validation = [("b", "r", "c")]
    tests_a = [[("x", "q", "a")], [("y", "r", "b")]]
    tests_b = list(reversed(tests_a))
    first = make_mapping(train, validation, tests_a)
    second = make_mapping(train, validation, tests_b)
    assert first == second
    assert first.clean_node_count == 3
    assert [first.node_to_id[x] for x in ("a", "b", "c")] == [0, 1, 2]
    assert first.node_to_id["x"] >= first.clean_node_count
    assert first.relation_to_id["q"] >= first.clean_relation_count


def test_stable_hash_ignores_dictionary_order():
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})


def test_cloned_checkpoint_is_immutable():
    model = torch.nn.Linear(2, 1)
    checkpoint = clone_state(model)
    original = checkpoint["weight"].clone()
    with torch.no_grad():
        model.weight.add_(1)
    assert torch.equal(checkpoint["weight"], original)
    assert not torch.equal(checkpoint["weight"], model.weight)


def test_campaign_shape_is_twenty_models_and_260_evaluations():
    assert len(DATASETS) == 4
    assert all(len(conditions(dataset)) == 13 for dataset in DATASETS)
    assert len(DATASETS) * 5 == 20
    assert sum(len(conditions(dataset)) * 5 for dataset in DATASETS) == 260
