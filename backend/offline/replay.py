"""Replay past-only requests with the trained retrieval tower and frozen catalog statistics."""

from functools import lru_cache
from itertools import islice

import torch

from offline.dataset import Samples
from offline.evaluate import candidate_scores, ranking_metrics
from online.reranking import disperse
from recsys import config
from recsys.artifacts import load
from recsys.history import RECENT, preferences
from recsys.recall import (
    COLD_THRESHOLD,
    GENRE_COUNT,
    GENRE_RATING,
    POPULAR_COUNT,
    POPULAR_RATING,
    POPULAR_YEAR,
    PREFERENCE_RATING,
    merge,
    round_robin,
    sources,
)


def catalog(data, train):
    schema = data["schema"]
    years = {v: int(k) for k, v in schema["vocab"]["startYear"].items()}
    years[0] = None
    movies = data["movie"][train]
    count = movies.bincount(minlength=len(schema["items"]))
    totals = movies.bincount(data["rating"][train].double(), minlength=len(count))
    return [
        {
            "movie_id": mid,
            "genres": schema["genres"][mid],
            "year": years[item[3]],
            "count": n,
            "avg": total / n if n else 0,
        }
        for mid, (item, n, total) in enumerate(
            zip(schema["items"], count.tolist(), totals.tolist())
        )
        if mid
    ]


@torch.inference_mode()
def recall(view, model, queries, items, k, size):
    data = view.data
    events = data["movie"].tolist()
    ratings = data["rating"].tolist()
    ordered = sorted(items.values(), key=lambda m: (m["count"], m["avg"]), reverse=True)
    popular = [
        m
        for m in ordered
        if m["count"] >= POPULAR_COUNT
        and m["avg"] >= POPULAR_RATING
        and (m["year"] or 0) >= POPULAR_YEAR
    ]
    tags = list(data["schema"]["vocab"]["genres"].values())

    @lru_cache(maxsize=256)
    def matching(genres, cold):
        minimum, n = (GENRE_RATING, GENRE_COUNT) if cold else (PREFERENCE_RATING, 1)
        return [
            m
            for m in ordered
            if m["avg"] >= minimum and m["count"] >= n and genres.intersection(m["genres"])
        ]

    ids = view.known.nonzero().flatten()
    vectors = model.items(ids)
    positions = {m: i for i, m in enumerate(ids.tolist())}

    def unseen(pool, seen):
        return list(islice((m for m in pool if m["movie_id"] not in seen), k))

    def nearest(values, seen):
        top = values.topk(min(len(ids), k + len(seen))).indices
        return unseen((items[m] for m in ids[top].tolist()), seen)

    for start in range(0, len(queries), size):
        group = queries[start : start + size]
        rows = torch.tensor([r for r, _, _ in group])
        scores = model(view.batch(rows, None, "cpu", retrieval=True)) @ vectors.T
        for (row, _, relevant), score, (a, b) in zip(group, scores, data["bounds"][rows].tolist()):
            history = events[a:b]
            seen = set(history)
            profile = preferences(
                (ratings[j], items[events[j]]["genres"])
                for j in range(b - 1, max(a, b - RECENT) - 1, -1)
            )
            cold = len(seen) < COLD_THRESHOLD
            if cold:
                channels = [
                    (weight, matching(frozenset(g), True) if g else popular)
                    for _, weight, g in sources(profile, tags)
                ]
                chosen = merge(channels, seen, 20)
            else:
                last = next((positions[m] for m in reversed(history) if m in positions), None)
                similar = nearest(vectors @ vectors[last], seen) if last is not None else []
                preferred = matching(frozenset(profile["frequent_genres"]), False)
                chosen = round_robin([unseen(preferred, seen), similar, nearest(score, seen)], k)
            yield cold, (row, [m["movie_id"] for m in chosen], relevant)


@torch.inference_mode()
def replay(samples, names, size):
    def trained(name):
        return load(config.WORK / "saved_models" / f"{name}.pt", name).model

    view = Samples(samples.data, True)
    train = samples.train[samples.train < len(view.movies)]
    items = {m["movie_id"]: m for m in catalog(view.data, train)}
    tower = trained("retrieval")
    rankers = {name: trained(name) for name in names}
    results = {}
    for split, queries in samples.candidates.items():
        cold, warm = [], []
        for is_cold, query in recall(view, tower, queries, items, samples.top_k, size):
            (cold if is_cold else warm).append(query)
        covered = sum(
            len(relevant.intersection(ids)) / len(relevant)
            for group in (warm, cold)
            for _, ids, relevant in group
        )
        results[split] = {
            "queries": len(queries),
            "cold_start": len(cold),
            "candidate_recall": covered / len(queries) if queries else None,
        }

        def rerank(row, ids, targets):
            ranked = disperse([items[m] for m in ids])
            return row, [m["movie_id"] for m in ranked], targets

        cold_results = [rerank(*q) for q in cold]
        for name, model in rankers.items():
            scores = candidate_scores(model, samples, warm, size, "cpu")
            final = cold_results.copy()
            for row, ids, targets in warm:
                values = torch.tensor(list(islice(scores, len(ids))))
                top = values.topk(min(len(ids), 20)).indices.tolist()
                final.append(rerank(row, [ids[i] for i in top], targets))
            metrics = ranking_metrics(final)
            metrics["recall@20"] = metrics.pop("candidate_recall")
            results[split][name] = metrics
    return results
