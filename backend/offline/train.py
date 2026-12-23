import torch
from torch.nn import functional as F

from recsys import config
from recsys.artifacts import save
from recsys.models.registry import build_model

from .dataset import Samples
from .evaluate import evaluate


def train(name, data, epochs=3, size=512, device="cpu", dim=16):
    torch.manual_seed(42)
    retrieval = name == "retrieval"
    samples = Samples(data, retrieval)
    model = build_model(name, data["schema"], dim).to(device)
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
