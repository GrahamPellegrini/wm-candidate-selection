"""One lazy dispatcher for portable, bounded EgoDex commands.

Every command runs one operation and exits. Model handlers load their optional
runtime only after the user has selected that handler. There is no monitoring,
latest-checkpoint discovery, shell evaluation, or automatic stage chaining.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from importlib.metadata import version
from typing import Sequence

HANDLERS = {
    "index": {
        "windows": "cli.index_make_windows",
        "vjepa2": "cli.world_model_build_vjepa2_ac_index",
        "curriculum": "cli.prepare_vjepa2_curriculum_pilot",
        "validation": "cli.prepare_vjepa2_downstream_validation",
        "lewm-diagnostic": "cli.prepare_lewm_causal_diagnostic",
    },
    "extract": {
        "dexwm": "cli.dexwm_extract_training",
        "dexwm-bank": "cli.dexwm_extract",
        "slices": "cli.export_egodex_slices",
        "lewm": "cli.lewm_export_episodes",
        "wrist": "cli.extract_wrist_se3_actions",
        "action-stats": "cli.build_training_action_stats",
        "lewm-support": "cli.build_lewm_support_bank",
        "dexwm-support": "cli.dexwm_prepare_support",
        "cache": "cli.data_extract",
    },
    "train": {
        "recipe": "cli.run_recipe",
        "act": "cli.policy_train_act",
        "diffusion": "cli.policy_train_diffusion",
        "vjepa2-action-head": "cli.world_model_train_ac",
        "vjepa2-no-ac": "cli.world_model_train_no_ac",
        "action-degradation": "cli.evaluate_action_degradation",
        "dexwm": "cli.dexwm_train",
        "lewm": "cli.train_lewm",
    },
    "freeze": {"policy": "cli.policy_guard_generic"},
    "evaluate": {
        "act": "cli.policy_eval_act",
        "guard": "cli.policy_guard",
        "generic": "cli.policy_guard_generic",
        "lewm": "cli.policy_guard_lewm",
        "dexwm": "cli.dexwm_native_eval",
        "training-action-prior": "cli.evaluate_training_action_prior",
        "baselines": "cli.evaluate_baselines",
        "compare": "cli.policy_chunk_eval",
        "oracle": "cli.oracle_bound_eval",
        "sweep": "cli.policy_guard_sweep",
        "lewm-sweep": "cli.lewm_objective_sweep",
    },
    "validate": {
        "evaluation": "cli.validate_fair_evaluation",
        "candidates": "cli.validate_frozen_candidates",
        "dexwm": "cli.dexwm_validate_artifacts",
        "result": "convergence.result_schema",
        "dexwm-checkpoint": "cli.dexwm_audit",
        "lewm-diagnostic": "cli.validate_lewm_causal_diagnostic",
    },
    "summarize": {
        "runs": "cli.report_results",
        "causal": "cli.analyze_causal_guard_results",
        "dexwm": "cli.analyze_dexwm_canonical",
        "curriculum": "cli.analyze_vjepa2_curriculum_pilot",
        "downstream": "cli.analyze_vjepa2_downstream",
        "convergence": "cli.report_convergence",
    },
    "rank": {"windows": "cli.rank_windows"},
    "converge": {
        "train": "convergence.recipes",
        "plan": "convergence.exposure",
        "result": "convergence.write_result",
    },
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wm-candidate-selection", description="Bounded EgoDex benchmark commands"
    )
    parser.add_argument("--version", action="version", version=version("wm-candidate-selection"))
    commands = parser.add_subparsers(dest="command")
    for command, handlers in HANDLERS.items():
        sub = commands.add_parser(
            command, add_help=False, help="Choose one of: " + ", ".join(handlers)
        )
        sub.add_argument("handler", choices=handlers)
    args, remainder = parser.parse_known_args(argv)
    if args.command is None:
        if remainder:
            parser.error("unrecognized arguments: " + " ".join(remainder))
        parser.print_help()
        return 0
    module = importlib.import_module(
        "wm_candidate_selection." + HANDLERS[args.command][args.handler]
    )
    previous = sys.argv
    forwarded = list(remainder)
    if args.command == "freeze":
        # Freeze must generate a complete policy-only pool, with no model selection.
        for option in ("--scorer", "--selection-mode", "--load-candidates-from"):
            if any(value == option or value.startswith(option + "=") for value in forwarded):
                parser.error(f"freeze fixes {option}; use evaluate generic for other modes")
        forwarded += ["--scorer", "none", "--selection-mode", "policy_only"]
    try:
        sys.argv = [f"{parser.prog} {args.command} {args.handler}", *forwarded]
        result = (
            module._main if args.command == "validate" and args.handler == "result" else module.main
        )()
    finally:
        sys.argv = previous
    return result if isinstance(result, int) else 0
