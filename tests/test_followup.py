import pytest
import torch

from music_embeddings.followup import filtered_metrics
from music_embeddings.retrieval import rank_neighbors
from music_embeddings.stage1 import balanced_batches


def test_pitch_filter_compacts_ranks_and_recomputes_positive_counts():
    # Identical embeddings give a known ranking (ascending index, self excluded).
    # After filtering, the first three queries have AP=1; the last two have
    # their only hit at rank 2 and rank 3, respectively.
    ranking = rank_neighbors(torch.ones(5, 1))
    metrics = filtered_metrics(ranking, [0, 0, 0, 1, 1], [60, 60, 62, 60, 62])
    assert metrics["queries"] == 5
    assert metrics["mAP"] == pytest.approx(23 / 30)
    assert metrics["P@1"] == pytest.approx(0.6)
    assert metrics["R@10"] == 1


def test_pitch_sampler_prefers_distinct_pitches_and_keeps_distinct_clips():
    y = torch.tensor([0] * 4 + [1] * 4)
    pitches = [12, 12, 30, 41, 27, 27, 27, 40]
    batches = balanced_batches(y, 50, 10, 2, 3, pitches=pitches)
    for batch in batches:
        assert len(set(batch)) == 6
        assert len({pitches[i] for i in batch if y[i] == 0}) == 3
        assert len({pitches[i] for i in batch if y[i] == 1}) == 2
