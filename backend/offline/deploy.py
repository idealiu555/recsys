"""Validate a complete release before switching the relative symlink."""

from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import mkdtemp

import torch
from filelock import FileLock

from recsys import config
from recsys.artifacts import load


def deploy_local(names):
    root = config.DEPLOY
    root.mkdir(parents=True, exist_ok=True)
    # Concurrent partial releases must inherit each other's unchanged checkpoints.
    with FileLock(root / ".publish.lock"):
        _publish(root, names)


def _publish(root, names):
    previous = config.live_dir()
    release = Path(mkdtemp(prefix="release-", dir=root))
    pointer = root / f".{release.name}"
    try:
        for old in previous.glob("*.pt"):
            if old.stem not in names:
                (release / old.name).hardlink_to(old)
        for name in names:
            src = config.WORK / "saved_models" / f"{name}.pt"
            copyfile(src, release / src.name)

        versions = set()
        for path in release.glob("*.pt"):
            predictor = load(path, path.stem)
            if any(not torch.isfinite(p).all() for p in predictor.model.parameters()):
                raise ValueError(f"Non-finite weights in {path.name}")
            schema = predictor.schema
            if schema.get("feature_version") != config.FEATURE_VERSION:
                raise ValueError("Outdated feature schema. Rebuild samples and models.")
            versions.add(
                (
                    schema["dataset_id"],
                    schema["training_cutoff"],
                    schema["length"],
                    schema["label_policy"],
                )
            )
        if len(versions) != 1:
            raise ValueError("Incompatible checkpoints. Publish all models from the same samples.")
        pointer.symlink_to(release.name)
        pointer.replace(root / "current")
    except Exception:
        pointer.unlink(missing_ok=True)
        rmtree(release)
        raise
    print(f"Published {release}")
