"""Run shared preprocessing, training, optional Redis ingestion and deployment."""

import argparse

import torch

from offline.feature.prepare import prepare
from offline.storage.local_deploy import deploy_local
from offline.storage.redis_ingest import ingest_to_redis
from offline.training.train import train
from recsys.models import RANKERS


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
    stages = {"preprocess", "train", "ingest", "deploy"}
    steps = stages if args.steps == "all" else set(args.steps.split(","))
    if not steps <= stages or min(args.epochs, args.batch_size) < 1:
        parser.error("Invalid steps, epochs or batch size")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if "preprocess" in steps:
        prepare()
    if "train" in steps:
        for name in args.models:
            train(name, args.epochs, args.batch_size, args.device)
    if "ingest" in steps:
        ingest_to_redis(args.flush_redis)
    if "deploy" in steps:
        deploy_local(args.models)


if __name__ == "__main__":
    main()
