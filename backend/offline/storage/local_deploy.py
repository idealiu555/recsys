"""Check all models first. Each file is published via a same-directory rename."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from recsys import config
from recsys.artifacts import load


def deploy_local(names):
    config.DEPLOY.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=config.DEPLOY) as directory:
        staged = []
        for name in names:
            src = config.WORK / "saved_models" / f"{name}.pt"
            path = copyfile(src, Path(directory) / src.name)
            load(path, name)
            staged.append((path, config.DEPLOY / src.name))
        for path, destination in staged:
            path.replace(destination)
            print(f"Deployed {destination}")
