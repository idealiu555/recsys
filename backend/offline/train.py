import math
from copy import deepcopy

import torch
from torch.nn import functional as F

from recsys import config
from recsys.artifacts import save
from recsys.models.registry import build_model

from .evaluate import evaluate, predict


def train(name, samples, epochs=3, size=config.DEFAULT_BATCH_SIZE, device="cpu", dim=16, seed=42):
    torch.manual_seed(seed)
    if not len(samples.train):
        raise ValueError(f"No training examples for {name}")
    schema = samples.schema
    model = build_model(name, schema, dim).to(device)
    if samples.retrieval:
        catalog = samples.known.nonzero().flatten().to(device)
        if len(catalog) < 2:
            raise ValueError("Retrieval training needs at least two observed movies")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    shuffle = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    best_epoch = epochs
    validation = samples.validation[samples.validation < len(samples.data["movie"])]
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        order = samples.train[torch.randperm(len(samples.train), generator=shuffle)]
        for idx, batch in samples.batches(order, size, device):
            optimizer.zero_grad(set_to_none=True)
            loss = (
                model.loss(batch, catalog)
                if samples.retrieval
                else F.binary_cross_entropy_with_logits(
                    model(batch), samples.labels[idx].to(device)
                )
            )
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        if not torch.isfinite(total):
            raise ValueError(f"{name}: non-finite training loss")
        print(f"{name} epoch {epoch}: loss={total.item() / len(order):.5f}")
        model.eval()
        if not samples.retrieval:
            scores = predict(model, samples, validation, size, device)
            loss = F.binary_cross_entropy_with_logits(scores, samples.labels[validation]).item()
            if not math.isfinite(loss):
                raise ValueError(f"{name}: non-finite validation loss")
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
                best = deepcopy(model.state_dict())

    if not samples.retrieval:
        model.load_state_dict(best)
    metrics = {"epoch": best_epoch}
    for split in samples.eval_splits:
        metrics[split] = evaluate(model, samples, split, size, device)
    print(name, metrics)
    save(config.WORK / "saved_models" / f"{name}.pt", name, model, schema, dim, metrics)
    return metrics
