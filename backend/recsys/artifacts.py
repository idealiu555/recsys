"""A checkpoint owns its exact vocabulary, catalog and weights."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from .models.registry import build_model


@dataclass
class Predictor:
    model: torch.nn.Module
    schema: dict


def save(path, name, model, schema, dim, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "model_version": uuid4().hex,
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
    model = build_model(name, data["schema"], data["dim"])
    model.load_state_dict(data["weights"])
    return Predictor(model.eval(), data["schema"])
