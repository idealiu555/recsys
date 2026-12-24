import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA = Path(os.getenv("FUNREC_RAW_DATA_PATH", ROOT / "data"))
WORK = Path(os.getenv("FUNREC_PROCESSED_DATA_PATH", ROOT / "tmp"))
DEPLOY = Path(os.getenv("MODEL_DEPLOY_DIR", WORK / "deployed_models"))
DEFAULT_RANKER = os.getenv("RANKING_MODEL", "deepfm")
DEFAULT_HISTORY_LENGTH = 50
DEFAULT_BATCH_SIZE = 128

FEATURE_VERSION = 3


def live_dir():
    current = DEPLOY / "current"
    return current.resolve()
