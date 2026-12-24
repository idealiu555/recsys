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
    before = (config.live_dir() / "fm.pt").read_bytes()
    (config.WORK / "saved_models/fm.pt").write_bytes((config.live_dir() / "deepfm.pt").read_bytes())
    with pytest.raises(ValueError, match="Expected fm"):
        deploy_local(["retrieval", "fm"])
    assert (config.live_dir() / "fm.pt").read_bytes() == before


def test_train_selected_model_from_saved_samples(samples, monkeypatch):
    from offline.pipeline import main

    monkeypatch.setattr(
        "sys.argv", ["pipeline", "--steps", "train,deploy", "--models", "fm", "--epochs", "1"]
    )
    main()
    assert list(config.live_dir().glob("*.pt")) == [config.live_dir() / "fm.pt"]


def test_train_sequence_models_from_cli(dataset, monkeypatch):
    from offline.pipeline import main
    from online.ranking import RankingService

    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline",
            "--steps",
            "preprocess,train,deploy",
            "--models",
            "onetrans",
            "tokenformer",
            "--history-length",
            "40",
            "--epochs",
            "1",
        ],
    )
    main()
    for name in ("onetrans", "tokenformer"):
        monkeypatch.setattr(config, "DEFAULT_RANKER", name)
        service = RankingService()
        assert service.active_strategy == name and service.is_ready
        assert service.models[name].get().schema["length"] == 40


def test_validation_only_skips_test_and_sampled_metrics(samples, monkeypatch):
    import json

    from offline.pipeline import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline",
            "--steps",
            "train",
            "--models",
            "fm",
            "retrieval",
            "--epochs",
            "2",
            "--negative-sampling",
            "mixed",
            "--negatives",
            "4",
            "--eval-negatives",
            "0",
            "--validation-only",
            "--replay",
        ],
    )
    main()
    report = json.loads((config.WORK / "metrics.json").read_text())
    assert set(report["replay"]) == {"validation"}
    assert set(report["splits"]) == {"train", "validation"}
    for result in report["metrics"].values():
        assert "test" not in result
        assert "sampled" not in result["validation"]
    assert report["metrics"]["fm"]["epoch"] in (1, 2)


def test_release_is_pinned_and_incompatible_update_is_rejected(deployed):
    import torch

    from online.pipeline import get_pipeline

    first = get_pipeline()
    old = config.live_dir()
    deploy_local(["fm"])
    second = get_pipeline()
    assert (
        first.retrieval_service.index.path.parent
        == first.ranking_service.models["fm"].path.parent
        == old
    )
    assert second is not first and second.retrieval_service.index.path.parent == config.live_dir()
    path = config.WORK / "saved_models/fm.pt"
    data = torch.load(path, weights_only=True)
    data["schema"]["dataset_id"] = "other"
    torch.save(data, path)
    with pytest.raises(ValueError, match="Incompatible"):
        deploy_local(["fm"])
    assert get_pipeline() is second
    assert second.ranking_service.models["fm"].get().schema["dataset_id"] != "other"


def test_concurrent_partial_releases_keep_both_updates(deployed):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import torch

    names = ("fm", "deepfm")
    ready = Barrier(2)

    def publish(name):
        path = config.WORK / "saved_models" / f"{name}.pt"
        checkpoint = torch.load(path, weights_only=True)
        checkpoint["model_version"] = f"new-{name}"
        torch.save(checkpoint, path)
        ready.wait()
        deploy_local([name])

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(publish, names))
    for name in names:
        checkpoint = torch.load(config.live_dir() / f"{name}.pt", weights_only=True)
        assert checkpoint["model_version"] == f"new-{name}"


def test_invalid_weights_do_not_replace_release(deployed):
    import torch

    before = config.live_dir()
    path = config.WORK / "saved_models/fm.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["weights"]["bias"].fill_(float("nan"))
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Non-finite weights"):
        deploy_local(["fm"])
    assert config.live_dir() == before
