"""Mine training negatives from the past and freeze one candidate set for all rankers."""

from collections import Counter, defaultdict
from itertools import groupby, islice, repeat

import numpy as np
import torch

from recsys.features import USER_FIELDS
from recsys.models.registry import build_model

from .dataset import Samples

STRATEGIES = ("random", "popularity", "category", "hard", "mixed")
MIX = ("hard", "random", "hard", "popularity")


def draw(pool, blocked, selected, rng):
    """Repeated IDs in the popularity pool give frequency-proportional sampling."""
    if not len(pool):
        return None
    for _ in range(8):
        mid = pool[rng.integers(len(pool))]
        if mid not in blocked and mid not in selected:
            return mid
    available = [m for m in pool if m not in blocked and m not in selected]
    return rng.choice(available) if available else None


class NegativePool:
    """Catalog and frequencies advance only after a complete training timestamp."""

    def __init__(self, genres):
        self.genres = genres
        self.catalog = []
        self.events = []
        self.by_genre = defaultdict(list)
        self.popularity = np.zeros(len(genres), dtype=np.int64)

    def observe(self, mid):
        if not self.popularity[mid]:
            self.catalog.append(mid)
            for tag in self.genres[mid]:
                self.by_genre[tag].append(mid)
        self.events.append(mid)
        self.popularity[mid] += 1

    def sample(self, strategy, count, target, hard, blocked, rng):
        selected = set()
        tags = self.genres[target]
        pools = {
            "random": self.catalog,
            "popularity": self.events,
            "category": self.by_genre[tags[0]] if tags else (),
            "hard": hard,
        }
        for i in range(count):
            source = MIX[i % len(MIX)] if strategy == "mixed" else strategy
            mid = draw(pools[source], blocked, selected, rng)
            if mid is None and source != "random":
                source = "random"
                mid = draw(self.catalog, blocked, selected, rng)
            if mid is None:
                break
            selected.add(mid)
            yield source, mid


def blocks(rows, times):
    """At most five forward-only snapshots. Never split simultaneous events."""
    cuts = np.arange(1, 5) * len(rows) // 5
    stamps = times[rows]
    for part in np.split(rows, np.unique(stamps.searchsorted(stamps[cuts]))):
        if len(part):
            yield part


def update_retriever(model, optimizer, samples, rows, catalog):
    rows = torch.from_numpy(rows)
    rows = rows[samples.data["hist_movie_id"][rows, -1].ne(0)]
    if not len(rows) or len(catalog) < 2:
        return 0
    catalog = torch.tensor(sorted(catalog))
    model.train()
    for idx in rows.split(256):
        batch = samples.batch(idx, samples.movies[idx], "cpu", retrieval=True)
        for field, known in samples.miner_fields.items():
            known[batch[field]] = True
        optimizer.zero_grad(set_to_none=True)
        model.loss(batch, catalog).backward()
        optimizer.step()
    return len(rows)


@torch.no_grad()
def shortlist(model, samples, rows, catalog, k):
    model.eval()
    ids = torch.as_tensor(catalog)
    vectors = model.items(ids)
    known = torch.zeros_like(samples.known)
    known[ids] = True
    for idx in torch.from_numpy(rows).split(256):
        bounds = samples.data["bounds"][idx]
        extra = int((bounds[:, 1] - bounds[:, 0]).max())
        batch = samples.batch(idx, None, "cpu", retrieval=True)
        history = batch["hist_movie_id"]
        history[~known[history]] = 0
        for field, supported in samples.miner_fields.items():
            values = batch[field]
            values[~supported[values]] = 0
        scores = model(batch) @ vectors.T
        yield from ids[scores.topk(min(k + extra, len(ids))).indices].tolist()


def sample_block(samples, part, ranked, pool, seen, strategy, count, rng, split):
    data = samples.data
    times, users, movies, positive = (
        data[k].numpy() for k in ("time", "user", "movie", "positive")
    )
    for _, simultaneous in groupby(part, key=times.__getitem__):
        simultaneous = list(simultaneous)
        for uid, group in groupby(simultaneous, key=users.__getitem__):
            group = list(group)
            watched = seen[uid]
            targets = [i for i in group if positive[i]]
            if targets:
                candidates = list(
                    islice((m for m in next(ranked) if m not in watched), samples.top_k)
                )
                if split != "train":
                    relevant = {movies[i] for i in targets}
                    samples.candidates[split].append((targets[0], candidates, relevant))
            watched.update(movies[i] for i in group)
            for row in targets:
                for source, mid in pool.sample(
                    strategy, count, movies[row], candidates, watched, rng
                ):
                    samples.sources[split][source] += 1
                    yield row, mid
        if split == "train":
            for row in simultaneous:
                pool.observe(movies[row])


def ranking_samples(
    data,
    *,
    strategy="random",
    count=2,
    eval_strategy="random",
    eval_count=2,
    top_k=50,
    seed=42,
    validation_only=False,
):
    """Generate one shared comparison set, independent of ranker order and initialization."""
    samples = Samples(data, retrieval=False, validation_only=validation_only)
    samples.top_k = top_k
    samples.candidates = {split: [] for split in samples.eval_splits}
    samples.sources = {}
    times, users, positive = (data[k].numpy() for k in ("time", "user", "positive"))
    pool = NegativePool(data["schema"]["genres"])
    seen = defaultdict(set)
    neg_rows, neg_ids = [], []

    # Never reuse a published checkpoint: its training dates are unknown.
    torch.manual_seed(42)
    model = build_model("retrieval", data["schema"], 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    vocab = data["schema"]["vocab"]
    samples.miner_fields = {
        field: torch.zeros(len(vocab[field]) + 1, dtype=torch.bool) for field in USER_FIELDS
    }
    samples.miner_fields["hist_genres"] = torch.zeros(len(vocab["genres"]) + 1, dtype=torch.bool)
    trained = 0
    seeds = {"train": seed, "validation": 43, "test": 44}
    for split in ("train", *samples.eval_splits):
        train = split == "train"
        method, n = (strategy, count) if train else (eval_strategy, eval_count)
        rng = np.random.default_rng(seeds[split])
        rows = getattr(samples, split).numpy()
        samples.sources[split] = Counter()
        start = len(neg_ids)
        for part in blocks(rows, times) if train else (rows,):
            ranked = repeat(())
            if trained and (not train or (n and method in ("hard", "mixed"))):
                # One recall query per (user, timestamp), regardless of target count.
                targets = part[positive[part]]
                if len(targets):
                    first = np.r_[
                        True, (np.diff(times[targets]) != 0) | (np.diff(users[targets]) != 0)
                    ]
                    ranked = shortlist(model, samples, targets[first], tuple(pool.catalog), top_k)
            for row, mid in sample_block(samples, part, ranked, pool, seen, method, n, rng, split):
                neg_rows.append(row)
                neg_ids.append(mid)
            if train:
                trained += update_retriever(model, optimizer, samples, part, pool.catalog)
        extras = torch.arange(start, len(neg_ids)) + len(samples.rows)
        setattr(samples, split, torch.cat((torch.from_numpy(rows), extras)))

    samples.popularity = torch.from_numpy(pool.popularity)
    samples.rows = torch.cat((samples.rows, torch.tensor(neg_rows, dtype=torch.long)))
    samples.movies = torch.cat((samples.movies, torch.tensor(neg_ids, dtype=torch.long)))
    samples.labels = torch.cat((samples.labels, torch.zeros(len(neg_ids))))
    return samples
