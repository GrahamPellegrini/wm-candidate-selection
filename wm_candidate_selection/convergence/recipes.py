"""Bounded training recipes for the seven-family EgoDex v3 exposure study.

Inputs are explicit, immutable extraction/index paths chosen by the caller.
Planned historical exposure is retained separately from execution settings and
actual consumption. Preparing a command never marks a study cell completed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from wm_candidate_selection.convergence.exposure import get_sample_names, plan_exposure


def build_recipe(model, size, inputs, output_dir, *, seed=42, device="cuda"):
    """Return argv and provenance; do not load a model or execute training."""
    if size not in get_sample_names() or size == "all":
        raise ValueError("The completed v3 schedule has six named finite sizes")
    if seed not in (42, 43, 44) or (model == "dexwm" and seed != 42):
        raise ValueError("v3 seeds are 42/43/44; DexWM has seed42 only")
    plan = plan_exposure(model_type=model, sample_size=size)
    steps = plan.optimizer_steps_requested
    batch = plan.per_device_batch_size
    world_size = plan.world_size
    command = [sys.executable, "-m", "wm_candidate_selection"]
    note = None
    generated = {}

    def required(key):
        value = inputs[key]
        if not value:
            raise ValueError(f"Missing explicit input {key}")
        return str(value)

    if model in {"act", "diffusion"}:
        command += [
            "train",
            model,
            "--split",
            "train_part1_2_3",
            "--windows-pkl",
            required("windows_pkl"),
            "--output-root",
            str(output_dir),
            "--epochs",
            "1",
            "--batch-size",
            str(batch),
            "--max-train-batches",
            str(steps),
            "--seed",
            str(seed),
            "--device",
            device,
        ]
        if world_size > 1:
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node",
                str(world_size),
                "--module",
                "wm_candidate_selection",
                *command[3:],
                "--distributed",
            ]
            if device == "cpu":
                command += ["--ddp-backend", "gloo"]
    elif model in {"vjepa2_ac", "vjepa2_no_ac", "action_degradation"}:
        family = {
            "vjepa2_ac": "vjepa2-action-head",
            "vjepa2_no_ac": "vjepa2-no-ac",
            "action_degradation": "action-degradation",
        }[model]
        command += [
            "train",
            family,
            "--split_name",
            "train_part1_2_3",
            "--windows_pkl",
            required("windows_pkl"),
            "--world_model_dir",
            required("world_model_dir"),
            "--output_root",
            str(output_dir),
            "--epochs",
            "1",
            "--batch_size",
            str(batch),
            "--max_pairs",
            str(plan.effective_train_items),
            "--seed",
            str(seed),
            "--device",
            device,
        ]
        if model == "vjepa2_ac":
            command += [
                "--stage_exposure_items",
                str(plan.effective_train_items),
                "--patience",
                "0",
            ]
        note = "Pair caps are planned opportunities; distinct available pairs can be fewer."
    elif model == "lewm":
        config = dict(inputs["lewm_config"])
        config.update(
            output_root=str(output_dir),
            split_name="train_part1_2_3",
            batch_size=batch,
            max_steps=steps,
            max_epochs=1,
            train_accelerator="cpu" if device == "cpu" else "gpu",
            train_devices=1 if device == "cpu" else world_size,
        )
        generated["lewm_config.json"] = config
        command += ["train", "lewm", "--config-json", str(output_dir / "lewm_config.json")]
        note = (
            "LeWM seed43/44 are repeat labels, not independently seeded training. "
            "CPU executes one process; historical planned world size remains two. "
            "Actual consumed items must be measured by the trainer."
        )
    elif model == "dexwm":
        command += [
            "train",
            "dexwm",
            "--split",
            "train_part1_2_3",
            "--repo-dir",
            required("repo_dir"),
            "--egodex-train-dir",
            required("egodex_train_dir"),
            "--extracted-train-dir",
            required("extracted_train_dir"),
            "--output-root",
            str(output_dir),
            "--devices",
            str(world_size),
            "--batch-size",
            str(batch),
            "--max-train-batches",
            str(steps),
            "--epochs",
            "1",
            "--num-workers",
            "2",
            "--do-compile",
            "--action-dim",
            "18",
            "--action-diff",
            "--keys",
            "wrist_se3",
            "--global-seed",
            "0",
        ]
        if device == "cpu":
            raise ValueError("The retained DexWM recipe requires accelerator execution")
        note = "DexWM seed42 only; historical world size is four at 50k/100k, two below."
    else:
        raise ValueError(f"Unknown model: {model}")
    return {
        "schema_version": "wm_candidate_selection.convergence_command.v1",
        "historical_plan": asdict(plan),
        "seed_label": seed,
        "device": device,
        "command": command,
        "generated_configs": generated,
        "note": note,
        "actual_consumed_items": None,
        "status": "prepared",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--size", required=True)
    parser.add_argument("--inputs-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    inputs = json.loads(args.inputs_json.read_text())
    output = args.output_dir.resolve()
    recipe = build_recipe(args.model, args.size, inputs, output, seed=args.seed, device=args.device)
    output.mkdir(parents=True, exist_ok=True)
    for name, config in recipe["generated_configs"].items():
        (output / name).write_text(json.dumps(config, indent=2) + "\n")
    plan_path = output / "command_plan.json"
    plan_path.write_text(json.dumps(recipe, indent=2) + "\n")
    if not args.prepare_only:
        if args.model == "dexwm":
            from wm_candidate_selection.world_model.dexwm.artifacts import validate_dexwm_features

            validate_dexwm_features(
                Path(inputs["extracted_train_dir"]),
                expected_windows=int(inputs["feature_window_count"]),
                expected_selection_sha256=inputs["selection_sha256"],
                phase2_frames_dir=Path(inputs["frames_dir"]),
                full_token_scan=True,
                require_wrist_se3=True,
            )
        subprocess.run(recipe["command"], check=True)
    print(plan_path)


if __name__ == "__main__":
    main()
