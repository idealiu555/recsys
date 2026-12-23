import pytest

from offline.dataset import Samples
from offline.deploy import deploy_local
from recsys import config


def test_last_timestamp_group_stays_in_test(samples):
    samples["time"].clamp_max_(5)
    split = Samples(samples, retrieval=False)
    times = samples["time"][split.rows]
    assert (times[split.train] < 5).all()
    assert (times[split.test] == 5).all()


def test_invalid_deploy_keeps_previous_files(deployed):
    before = (config.DEPLOY / "fm.pt").read_bytes()
    (config.WORK / "saved_models/fm.pt").write_bytes((config.DEPLOY / "deepfm.pt").read_bytes())
    with pytest.raises(ValueError, match="Expected fm"):
        deploy_local(["retrieval", "fm"])
    assert (config.DEPLOY / "fm.pt").read_bytes() == before


def test_train_selected_model_from_saved_samples(samples, monkeypatch):
    from offline.pipeline import main

    monkeypatch.setattr(
        "sys.argv", ["pipeline", "--steps", "train,deploy", "--models", "fm", "--epochs", "1"]
    )
    main()
    assert list(config.DEPLOY.glob("*.pt")) == [config.DEPLOY / "fm.pt"]
