"""Model construction shared by training and checkpoint loading."""

from .ranking.deepfm import DeepFM
from .ranking.fm import FM
from .ranking.onetrans import OneTrans
from .ranking.tokenformer import TokenFormer
from .retrieval.youtubednn import YouTubeDNN

# Rankers return one raw logit per candidate.
RANKERS = {"deepfm": DeepFM, "fm": FM, "onetrans": OneTrans, "tokenformer": TokenFormer}


def build_model(name, schema, dim):
    factory = YouTubeDNN if name == "retrieval" else RANKERS[name]
    sizes = {k: len(values) + 1 for k, values in schema["vocab"].items()}
    if factory in (OneTrans, TokenFormer):
        return factory(sizes, dim, schema["items"])
    return factory(sizes, dim)
