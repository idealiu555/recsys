"""Refresh on atomic checkpoint replacement, keeping in-flight predictors intact."""

from threading import Lock

from recsys import config
from recsys.artifacts import load


class Checkpoint:
    def __init__(self, name, prepare=lambda predictor: predictor, directory=None):
        self.name = name
        self.directory = directory
        self.prepare = prepare
        self._lock = Lock()
        self._version = None
        self._value = None

    @property
    def path(self):
        return (self.directory or config.live_dir()) / f"{self.name}.pt"

    def get(self):
        with self._lock:
            path = self.path
            stat = path.stat()
            version = (stat.st_ino, stat.st_mtime_ns)
            if version != self._version:
                self._value = self.prepare(load(path, self.name))
                self._version = version
            return self._value
