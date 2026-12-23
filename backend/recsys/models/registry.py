"""Model construction shared by training and checkpoint loading."""

from .ranking.deepfm import DeepFM
from .ranking.fm import FM
from .retrieval.youtubednn import YouTubeDNN

# Rankers return one raw logit per candidate.
RANKERS = {"deepfm": DeepFM, "fm": FM}


def build_model(name, schema, dim):
    factory = YouTubeDNN if name == "retrieval" else RANKERS[name]
    sizes = {k: len(values) + 1 for k, values in schema["vocab"].items()}
    return factory(sizes, dim)
