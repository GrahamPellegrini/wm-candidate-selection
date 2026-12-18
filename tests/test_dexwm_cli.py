"""Check DexWM recipe and validation arguments at the CLI boundary."""

import sys

from wm_candidate_selection.cli import dexwm_train, dexwm_validate_artifacts


def test_fixed_exposure_training_options(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(dexwm_train, "run_dexwm_training", lambda cfg: seen.append(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--repo-dir",
            str(tmp_path),
            "--action-dim",
            "18",
            "--action-diff",
            "--keys",
            "wrist_se3",
            "--fixed-exposure-items",
            "100000",
            "--max-train-batches",
            "8333",
            "--devices",
            "3",
            "--batch-size",
            "4",
            "--prepare-only",
        ],
    )
    dexwm_train.main()
    cfg = seen[0]
    assert (cfg.action_dim, cfg.action_diff, cfg.keys) == (18, True, "wrist_se3")
    assert (cfg.fixed_exposure_items, cfg.max_train_batches) == (100000, 8333)
    assert (cfg.devices, cfg.batch_size, cfg.prepare_only) == (3, 4, True)
    assert cfg.dataset_mode == "egodex"


def test_feature_validation_passes_strict_options(monkeypatch, tmp_path):
    seen = []

    def validate(path, **kwargs):
        seen.append((path, kwargs))
        return {"valid": True}

    monkeypatch.setattr(dexwm_validate_artifacts, "validate_dexwm_features", validate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "features",
            "--extraction-dir",
            str(tmp_path),
            "--require-wrist-se3",
            "--full-token-scan",
        ],
    )
    dexwm_validate_artifacts.main()
    assert seen[0][0] == tmp_path
    assert seen[0][1]["full_token_scan"]
    assert seen[0][1]["require_wrist_se3"]
    assert seen[0][1]["require_native_augmentation"]
