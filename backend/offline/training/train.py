"""Batched indexing avoids collating millions of per-example Python dictionaries."""

import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from recsys import config
from recsys.artifacts import build, save
from recsys.features import ITEM_FIELDS, USER_FIELDS


class Samples:
    def __init__(self, data, retrieval):
        self.data = data
        self.items = torch.tensor(data["schema"]["items"])
        self.rows = torch.arange(len(data["user"]))
        self.movies = data["movie"]
        if retrieval:
            has_history = data["hist_movie_id"][:, -1] != 0
            self.train = self.rows[has_history & ~data["last"]]
            self.test = self.rows[has_history & data["last"]]
        else:
            self.rows = torch.cat([self.rows, data["neg_rows"]])
            self.movies = torch.cat([self.movies, data["neg_ids"]])
            self.labels = torch.cat([data["click"], torch.zeros(len(data["neg_rows"]))])
            cutoff = data["time"].kthvalue(max(1, int(0.8 * len(data["time"])))).values
            train = data["time"][self.rows] <= cutoff
            self.train = torch.where(train)[0]
            self.test = torch.where(~train)[0]
        if not len(self.train) or not len(self.test):
            raise ValueError("Not enough distinct event times for training and evaluation")

    def batches(self, training, size, device):
        indices = self.train[torch.randperm(len(self.train))] if training else self.test
        for idx in indices.split(size):
            rows = self.rows[idx]
            profiles = self.data["profiles"][self.data["user"][rows]]
            batch = dict(zip(USER_FIELDS, profiles.T))
            batch.update(zip(ITEM_FIELDS, self.items[self.movies[idx]].T))
            for name in ("hist_movie_id", "hist_genres"):
                batch[name] = self.data[name][rows].long()
            yield idx, {k: v.to(device) for k, v in batch.items()}


@torch.inference_mode()
def evaluate(model, samples, retrieval, size, device):
    model.eval()
    if retrieval:
        n = len(samples.items) - 1
        vectors = model.items(torch.arange(1, n + 1, device=device))
        hits = {5: 0, 10: 0}
        for _, batch in samples.batches(False, size, device):
            top = (model(batch) @ vectors.T).topk(min(10, n)).indices + 1
            correct = top.eq(batch["movie_id"][:, None])
            for k in hits:
                hits[k] += correct[:, :k].sum().item()
        return {f"recall@{k}": count / len(samples.test) for k, count in hits.items()}

    logits = torch.cat([model(b).cpu() for _, b in samples.batches(False, size, device)])
    labels = samples.labels[samples.test]
    users = samples.data["user"][samples.rows[samples.test]]
    order = users.argsort()
    groups = order.split(users.unique(return_counts=True)[1].tolist())
    weighted = total = 0
    for idx in groups:
        y = labels[idx]
        if y.min() != y.max():
            weighted += len(idx) * roc_auc_score(y.numpy(), logits[idx].numpy())
            total += len(idx)
    return {
        "auc": float(roc_auc_score(labels.numpy(), logits.numpy()))
        if labels.min() != labels.max()
        else None,
        "gauc": float(weighted / total) if total else None,
        "logloss": F.binary_cross_entropy_with_logits(logits, labels).item(),
    }


def train(name, epochs=3, size=512, device="cpu", dim=16):
    torch.manual_seed(42)
    data = torch.load(config.WORK / "samples.pt", weights_only=True, map_location="cpu")
    retrieval = name == "retrieval"
    samples = Samples(data, retrieval)
    model = build(name, data["schema"], dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        for idx, batch in samples.batches(True, size, device):
            optimizer.zero_grad(set_to_none=True)
            if retrieval:
                loss = model.loss(batch)
            else:
                loss = F.binary_cross_entropy_with_logits(
                    model(batch), samples.labels[idx].to(device)
                )
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        if not torch.isfinite(total):
            raise ValueError(f"{name}: non-finite training loss")
        print(f"{name} epoch {epoch + 1}: loss={total.item() / len(samples.train):.5f}")
    metrics = evaluate(model, samples, retrieval, size, device)
    print(name, metrics)
    save(config.WORK / "saved_models" / f"{name}.pt", name, model, data["schema"], dim, metrics)
    return metrics
