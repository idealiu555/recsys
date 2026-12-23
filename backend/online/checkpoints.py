"""Refresh on atomic checkpoint replacement, keeping in-flight predictors intact."""

from threading import Lock

from recsys import config
from recsys.artifacts import load


class Checkpoint:
    def __init__(self, name, prepare=lambda predictor: predictor):
        self.name = name
        self.path = config.DEPLOY / f"{name}.pt"
        self.prepare = prepare
        self._lock = Lock()
        self._version = None
        self._value = None

    def get(self):
        with self._lock:
            stat = self.path.stat()
            version = (stat.st_ino, stat.st_mtime_ns)
            if version != self._version:
                self._value = self.prepare(load(self.path, self.name))
                self._version = version
            return self._value
