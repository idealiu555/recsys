import math

import numpy as np
import pytest
import torch

from offline.dataset import time_split
from offline.evaluate import classification, ranking_metrics
from offline.preprocess import prepare
from offline.sampling import STRATEGIES, NegativePool, ranking_samples


@pytest.fixture
def events(raw_data):
    movies, ratings, users = raw_data
    # Disjoint early preferences, a tie, then movies already seen by the other user.
    ratings = ratings.copy()
    ratings.loc[ratings.user_id == 209, "movie_id"] = [75, 56, 47, 38, 29, 10, 90, 12]
    ratings.loc[ratings.timestamp == 10, "rating"] = 9
    ratings.loc[0, "rating"] = 2
    return prepare(movies, ratings, users, length=2)


def test_first_rating_and_ties(events):
    assert not events["positive"][0] and events["positive"][8]
    train, validation, test = time_split(events["time"])
    t = events["time"]
    assert t[train].max() < t[validation].min() <= t[validation].max() < t[test].min()
    assert not events["hist_movie_id"][0].any()
    assert torch.equal(events["hist_movie_id"][1], events["hist_movie_id"][2])


def test_pool_distribution_and_fallback():
    pool = NegativePool([[], [1], [2], [1], [2], [3]])
    for mid in [1] * 9 + [2]:
        pool.observe(mid)
    rng = np.random.default_rng(42)

    def draw(method, count=1):
        return list(pool.sample(method, count, 3, [2], set(), rng))

    assert sum(draw("popularity")[0][1] == 1 for _ in range(1000)) > 850
    assert draw("category") == [("category", 1)]
    assert draw("hard", 4) == [("hard", 2), ("random", 1)]
    pool.observe(3)
    pool.observe(4)
    pool.observe(5)
    selected = list(pool.sample("mixed", 4, 3, [1, 2, 4, 5], {3}, rng))
    assert [source for source, _ in selected] == ["hard", "random", "hard", "popularity"]
    assert {mid for _, mid in selected} == {1, 2, 4, 5}


@pytest.mark.parametrize("method", STRATEGIES)
def test_sampling_is_causal_and_evaluation_is_fixed(method, events):
    s = ranking_samples(events, strategy=method, count=4, seed=7)
    ref = ranking_samples(events, count=0, seed=9)
    assert s.candidates == ref.candidates
    for split in ("validation", "test"):
        a, b = getattr(s, split), getattr(ref, split)
        assert torch.equal(s.movies[a], ref.movies[b])
        assert torch.equal(s.rows[a], ref.rows[b])
    n = len(events["movie"])
    assert len(s.train[s.train >= n]) > 0
    assert torch.equal(s.labels[:n], events["positive"].float())
    assert not s.labels[n:].any()
    pairs = set()
    for row, mid in zip(s.rows[n:].tolist(), s.movies[n:].tolist()):
        assert events["positive"][row]
        assert (row, mid) not in pairs
        pairs.add((row, mid))
        before = events["time"] < events["time"][row]
        assert mid in events["movie"][before]
        watched = (events["user"] == events["user"][row]) & (events["time"] <= events["time"][row])
        assert mid not in events["movie"][watched]
    if method == "hard":
        assert s.sources["train"]["hard"] > 0


def test_future_ratings_do_not_change_training_or_validation(events):
    before = ranking_samples(events, strategy="mixed", count=4)
    test = before.test[before.test < len(events["movie"])]
    events["movie"][test] = 11
    events["positive"][test] = False
    after = ranking_samples(events, strategy="mixed", count=4)
    for split in ("train", "validation"):
        a, b = getattr(before, split), getattr(after, split)
        assert torch.equal(before.rows[a], after.rows[b])
        assert torch.equal(before.movies[a], after.movies[b])
    assert before.candidates["validation"] == after.candidates["validation"]
    assert torch.equal(before.popularity, after.popularity)


def test_ranking_counts_missing_positives_and_single_class():
    queries = [(1, [1, 2], {2, 3}), (2, [4], {5})]
    scores = ranking_metrics(queries, [2.0, 1.0, 0.0])
    assert scores["candidate_recall"] == scores["recall@10"] == 0.25
    assert scores["ndcg@10"] == pytest.approx(0.5 / (1 + math.log2(3)))
    assert ranking_metrics([], [])["recall@10"] is None
    result = classification(torch.ones(2), torch.zeros(2), torch.tensor([1, 1]))
    assert result["auc"] is result["gauc"] is None
    assert result["logloss"] == pytest.approx(math.log(2))


def test_miner_never_trains_on_the_query_or_holdout(events, monkeypatch):
    from offline import sampling

    latest = -1
    cutoffs = []
    update = sampling.update_retriever
    shortlist = sampling.shortlist

    def track_update(model, optimizer, samples, rows, catalog):
        nonlocal latest
        latest = events["time"][rows].max().item()
        assert set(catalog) == set(events["movie"][events["time"] <= latest].tolist())
        return update(model, optimizer, samples, rows, catalog)

    def track_queries(model, samples, rows, catalog, k):
        assert latest < events["time"][rows].min()
        cutoffs.append(latest)
        return shortlist(model, samples, rows, catalog, k)

    monkeypatch.setattr(sampling, "update_retriever", track_update)
    monkeypatch.setattr(sampling, "shortlist", track_queries)
    ranking_samples(events, strategy="hard")
    train, _, _ = time_split(events["time"])
    assert len(cutoffs) >= 3
    assert cutoffs[-2:] == [events["time"][train].max().item()] * 2


def test_low_history_does_not_make_low_ratings_positive(events):
    assert not events["positive"][1]


def test_recall_masks_history_outside_window_and_excludes_unknown(samples):
    from offline.dataset import Samples
    from offline.evaluate import retrieval_metrics

    view = Samples(samples, True)

    class Model:
        def items(self, ids):
            return -ids[:, None].float()

        def __call__(self, batch):
            return torch.ones(len(batch["user_id"]), 1)

    # Movie 6 is behind five watched items, two outside the length-three window.
    assert retrieval_metrics(Model(), view, torch.tensor([5]), 1, "cpu")["recall@5"] == 1
    assert retrieval_metrics(Model(), view, torch.tensor([7]), 1, "cpu")["recall@10"] == 0


def test_replay_freezes_catalog_and_filters_full_history(events):
    from offline.dataset import Samples
    from offline.replay import catalog, recall
    from recsys.models.registry import build_model

    view = Samples(events, True)
    train, _, test = time_split(events["time"])
    items = {m["movie_id"]: m for m in catalog(events, train)}
    events["rating"][test] = 1
    assert list(items.values()) == catalog(events, train)
    model = build_model("retrieval", view.schema, 16).eval()
    queries = [(0, [], {1}), (7, [], {8})]
    cold, regular = list(recall(view, model, queries, items, 10, 2))
    assert cold == (True, (0, [], {1}))
    assert not regular[0]
    assert regular[1][1] and not set(regular[1][1]).intersection(events["movie"][:7].tolist())
