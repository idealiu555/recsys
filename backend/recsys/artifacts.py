"""A checkpoint owns its exact vocabulary, catalog and weights."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .models import RANKERS, YouTubeDNN


@dataclass
class Predictor:
    model: torch.nn.Module
    schema: dict


def build(name, schema, dim):
    factory = YouTubeDNN if name == "retrieval" else RANKERS[name]
    sizes = {k: len(values) + 1 for k, values in schema["vocab"].items()}
    return factory(sizes, dim)


def save(path, name, model, schema, dim, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "schema": schema,
        "dim": dim,
        "weights": model.state_dict(),
        "metrics": metrics,
    }
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        torch.save(payload, tmp)
        tmp.replace(path)


def load(path, name):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["name"] != name:
        raise ValueError(f"Expected {name}, found {data['name']}")
    model = build(name, data["schema"], data["dim"])
    model.load_state_dict(data["weights"])
    return Predictor(model.eval(), data["schema"])
