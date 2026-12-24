"""Separate observed preferences, sampled classification and end-to-end ranking."""

import math
from itertools import islice

import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F


def classification(labels, scores, users, *, logits=True):
    def auc(y, pred):
        return float(roc_auc_score(y.numpy(), pred.numpy())) if y.min() != y.max() else None

    weighted = total = 0
    for idx in users.argsort().split(users.unique(return_counts=True)[1].tolist()):
        value = auc(labels[idx], scores[idx])
        if value is not None:
            weighted += len(idx) * value
            total += len(idx)
    metrics = {"auc": auc(labels, scores), "gauc": weighted / total if total else None}
    if logits:
        metrics["logloss"] = F.binary_cross_entropy_with_logits(scores, labels).item()
    return metrics


@torch.inference_mode()
def predict(model, samples, idx, size, device):
    return torch.cat([model(batch).cpu() for _, batch in samples.batches(idx, size, device)])


@torch.inference_mode()
def retrieval_metrics(model, samples, indices, size, device):
    if not len(indices):
        return {"recall@5": None, "recall@10": None}
    ids = samples.known.nonzero().flatten()
    columns = torch.full((len(samples.items),), -1, dtype=torch.long)
    columns[ids] = torch.arange(len(ids))
    movie_columns = columns[samples.movies]
    ids = ids.to(device)
    vectors = model.items(ids)
    hits = {5: 0, 10: 0}
    for idx, batch in samples.batches(indices, size, device):
        scores = model(batch) @ vectors.T
        # One batched mask update, including watches outside the model window.
        starts, ends = samples.data["bounds"][idx].T
        lengths = ends - starts
        rows, offsets = torch.where(torch.arange(lengths.max()) < lengths[:, None])
        seen = movie_columns[starts[rows] + offsets]
        valid = seen >= 0
        scores[rows[valid].to(device), seen[valid].to(device)] = -torch.inf
        values, top = scores.topk(min(10, len(ids)))
        correct = ids[top].eq(samples.movies[idx, None].to(device)) & values.isfinite()
        for k in hits:
            hits[k] += correct[:, :k].sum().item()
    return {f"recall@{k}": count / len(indices) for k, count in hits.items()}


def ranking_metrics(queries, scores=None):
    """Macro average by (user, timestamp). Unretrieved positives remain in the denominator."""
    discount = [1 / math.log2(i + 2) for i in range(10)]
    coverage = recall = ndcg = 0.0
    scores = iter(scores) if scores is not None else None
    for _, ids, relevant in queries:
        order = range(len(ids))
        if scores is not None:
            values = list(islice(scores, len(ids)))
            order = sorted(order, key=values.__getitem__, reverse=True)
        hits = [ids[i] in relevant for i in order[:10]]
        coverage += len(relevant.intersection(ids)) / len(relevant)
        recall += sum(hits) / len(relevant)
        ndcg += sum(w for w, hit in zip(discount, hits) if hit) / sum(discount[: len(relevant)])
    return {
        key: value / len(queries) if queries else None
        for key, value in (("candidate_recall", coverage), ("recall@10", recall), ("ndcg@10", ndcg))
    }


@torch.inference_mode()
def evaluate(model, samples, split, size, device):
    idx = getattr(samples, split)
    if samples.retrieval:
        return retrieval_metrics(model, samples, idx, size, device)

    # None is the train-only popularity baseline, whose counts are not logits.
    baseline = model is None
    scores = (
        samples.popularity[samples.movies[idx]]
        if baseline
        else predict(model, samples, idx, size, device)
    )
    labels = samples.labels[idx]
    users = samples.data["user"][samples.rows[idx]]
    observed = idx < len(samples.data["movie"])
    metrics = {
        "observed": classification(
            labels[observed], scores[observed], users[observed], logits=not baseline
        )
    }
    warm = samples.warm[users]
    for label, group in (("warm", warm), ("cold", ~warm)):
        subset = observed & group
        y = labels[subset]
        metrics[label] = {
            "count": len(y),
            "auc": float(roc_auc_score(y, scores[subset]))
            if len(y) and y.min() != y.max()
            else None,
        }
    if not observed.all():
        metrics["sampled"] = classification(labels, scores, users, logits=not baseline)

    queries = samples.candidates[split]
    values = candidate_scores(model, samples, queries, size, device)
    metrics["ranking"] = ranking_metrics(queries, values)
    return metrics


def candidate_scores(model, samples, queries, size, device):
    """Stream scores in request order without holding all candidate logits in memory."""
    for start in range(0, len(queries), 256):
        group = queries[start : start + 256]
        movies = torch.tensor([m for _, ids, _ in group for m in ids], dtype=torch.long)
        if model is None:
            yield from samples.popularity[movies].tolist()
        elif len(movies):
            rows = torch.tensor([r for r, ids, _ in group for _ in ids])
            for r, m in zip(rows.split(size), movies.split(size)):
                yield from model(samples.batch(r, m, device)).tolist()
