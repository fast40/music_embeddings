import math

import pytest
import torch

from music_embeddings.retrieval import evaluate, rank_neighbors


def test_self_is_not_relevant_and_singleton_query_is_excluded():
    # The singleton ranks between both same-instrument clips. Each valid AP is 1/2.
    emb = torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])
    emb = torch.nn.functional.normalize(emb)
    stats = evaluate(emb, [0, 0, 1], k_values=(1, 2))
    assert stats == {"mAP": 0.5, "queries": 2, "P@1": 0., "P@2": 0.5, "R@10": 1.}
    assert not (rank_neighbors(emb) == torch.arange(3)[:, None]).any()


def test_all_singletons_have_no_evaluable_queries():
    stats = evaluate(torch.eye(3), [0, 1, 2])
    assert stats["queries"] == 0
    assert math.isnan(stats["mAP"])


def test_nonfinite_embeddings_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        rank_neighbors(torch.tensor([[float("nan")]]))
