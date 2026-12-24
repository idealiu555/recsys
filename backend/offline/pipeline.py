"""Run shared preprocessing, training, optional Redis ingestion and deployment."""

import argparse
import json

import torch

from offline.dataset import Samples
from offline.deploy import deploy_local
from offline.evaluate import evaluate
from offline.preprocess import load_raw_data, prepare
from offline.redis_ingest import ingest_to_redis
from offline.sampling import STRATEGIES, ranking_samples
from offline.train import train
from recsys import config
from recsys.models.registry import RANKERS


def train_models(data, args):
    results = {}
    report = {"config": vars(args), "history_length": data["schema"]["length"], "metrics": results}
    report["dataset_id"] = data["schema"]["dataset_id"]
    report["label_policy"] = data["schema"]["label_policy"]
    if any(name in RANKERS for name in args.models):
        ranking = ranking_samples(
            data,
            strategy=args.negative_sampling,
            count=args.negatives,
            eval_strategy=args.eval_negative_sampling,
            eval_count=args.eval_negatives,
            top_k=args.candidate_size,
            seed=args.seed,
            validation_only=args.validation_only,
        )
        report["splits"] = {}
        for split, sources in ranking.sources.items():
            indices = getattr(ranking, split)
            rows = ranking.rows[indices[indices < len(data["movie"])]]
            stamps = data["time"][rows]
            report["splits"][split] = {
                "start": int(stamps.min()),
                "end": int(stamps.max()),
                "users": int(data["user"][rows].unique().numel()),
                "observed": len(rows),
                "positive": int(data["positive"][rows].sum()),
                "negatives": dict(sources),
            }
        for split, queries in ranking.candidates.items():
            report["splits"][split]["queries"] = len(queries)
        results["popularity"] = {
            split: evaluate(None, ranking, split, args.batch_size, "cpu")
            for split in ranking.eval_splits
        }
        print("popularity", results["popularity"])
    for name in args.models:
        samples = (
            Samples(data, retrieval=True, validation_only=args.validation_only)
            if name == "retrieval"
            else ranking
        )
        results[name] = train(
            name, samples, args.epochs, args.batch_size, args.device, seed=args.seed
        )
    if args.replay:
        from offline.replay import replay

        report["replay"] = replay(
            ranking, [n for n in args.models if n in RANKERS], args.batch_size
        )
        print("replay", report["replay"])
    (config.WORK / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", default="all", help="all or comma-separated preprocess,train,ingest,deploy"
    )
    parser.add_argument(
        "--models", nargs="+", choices=["retrieval", *RANKERS], default=["retrieval", *RANKERS]
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--history-length",
        type=int,
        default=config.DEFAULT_HISTORY_LENGTH,
        help="Events per user window during preprocessing",
    )
    parser.add_argument("--negative-sampling", choices=STRATEGIES, default="random")
    parser.add_argument("--negatives", type=int, default=2)
    parser.add_argument("--eval-negative-sampling", choices=STRATEGIES, default="random")
    parser.add_argument("--eval-negatives", type=int, default=2)
    parser.add_argument("--candidate-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-only", action="store_true", help="Skip test evaluation during tuning"
    )
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument(
        "--replay", action="store_true", help="Replay trained retrieval, ranking and dispersion"
    )
    args = parser.parse_args()
    args.models = list(dict.fromkeys(args.models))
    stages = {"preprocess", "train", "ingest", "deploy"}
    steps = stages if args.steps == "all" else set(args.steps.split(","))
    if args.replay and (
        "train" not in steps or "retrieval" not in args.models or len(args.models) < 2
    ):
        parser.error("--replay requires training retrieval and at least one ranker together")
    if not steps <= stages or min(args.epochs, args.batch_size, args.history_length) < 1:
        parser.error("Invalid steps, epochs, batch size or history length")
    if min(args.negatives, args.eval_negatives, args.seed) < 0 or args.candidate_size < 1:
        parser.error("Expected nonnegative counts and seed, and a positive candidate size")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if steps & {"preprocess", "ingest"}:
        raw = load_raw_data()
    if "preprocess" in steps:
        data = prepare(*raw, length=args.history_length)
    if "train" in steps:
        if "preprocess" not in steps:
            data = torch.load(config.WORK / "samples.pt", weights_only=True, map_location="cpu")
        if data["schema"].get("feature_version") != config.FEATURE_VERSION:
            parser.error("Old samples.pt format. Run preprocess again.")
        train_models(data, args)
    if "ingest" in steps:
        ingest_to_redis(*raw)
    if "deploy" in steps:
        deploy_local(args.models)


if __name__ == "__main__":
    main()
