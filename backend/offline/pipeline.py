"""Run shared preprocessing, training, optional Redis ingestion and deployment."""

import argparse

import torch

from offline.deploy import deploy_local
from offline.preprocess import load_raw_data, prepare
from offline.redis_ingest import ingest_to_redis
from offline.train import train
from recsys import config
from recsys.models.registry import RANKERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", default="all", help="all or comma-separated preprocess,train,ingest,deploy"
    )
    parser.add_argument(
        "--models", nargs="+", choices=["retrieval", *RANKERS], default=["retrieval", *RANKERS]
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--flush-redis", action="store_true")
    args = parser.parse_args()
    args.models = list(dict.fromkeys(args.models))
    stages = {"preprocess", "train", "ingest", "deploy"}
    steps = stages if args.steps == "all" else set(args.steps.split(","))
    if not steps <= stages or min(args.epochs, args.batch_size) < 1:
        parser.error("Invalid steps, epochs or batch size")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if steps & {"preprocess", "ingest"}:
        raw = load_raw_data()
    if "preprocess" in steps:
        data = prepare(*raw)
    if "train" in steps:
        if "preprocess" not in steps:
            data = torch.load(config.WORK / "samples.pt", weights_only=True, map_location="cpu")
        for name in args.models:
            train(name, data, args.epochs, args.batch_size, args.device)
    if "ingest" in steps:
        ingest_to_redis(*raw, flush=args.flush_redis)
    if "deploy" in steps:
        deploy_local(args.models)


if __name__ == "__main__":
    main()
