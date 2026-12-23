import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F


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
