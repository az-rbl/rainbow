#!/usr/bin/env python3
"""Fine-tunea N-step DQN o N-step + Dueling DQN en CartPole-v1."""

import argparse
import csv
import dataclasses
import itertools
import json
import pathlib
import statistics
import typing as tt
from contextlib import redirect_stdout

import torch

from train_base import CartPoleDQN, DuelingCartPoleDQN, Hyperparams, train

TUNING_SEEDS = (7, 17)
N_STEP_VALUES = (2, 3, 5)
LEARNING_RATES = (1e-4, 3e-4)
EPSILON_FRAMES = 3_000
METRIC = "mean reward over the final 100 training episodes"


@dataclasses.dataclass(frozen=True)
class Candidate:
    n_steps: int
    learning_rate: float


TRIAL_FIELDS = (
    "variant",
    "n_steps",
    "learning_rate",
    "epsilon_frames",
    "seed",
    "environment_steps",
    "final_reward_mean_last_100",
    "run_csv",
    "log_file",
)
SUMMARY_FIELDS = (
    "variant",
    "n_steps",
    "learning_rate",
    "epsilon_frames",
    "mean_reward_last_100",
    "std_reward_across_tuning_seeds",
    "tuning_seeds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Busca hiperparámetros para una variante N-step."
    )
    parser.add_argument(
        "--variant",
        choices=("n_step", "n_step_dueling"),
        required=True,
        help="Variante que se ajustará.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(TUNING_SEEDS),
        help="Semillas exclusivas de tuning (default: 7 17).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=Hyperparams.max_steps,
        help="Presupuesto por trial; por defecto 30000.",
    )
    parser.add_argument("--out-dir", type=pathlib.Path)
    parser.add_argument("--dev", default="cpu", help="Dispositivo PyTorch.")
    return parser.parse_args()


def write_rows(
    path: pathlib.Path,
    fieldnames: tt.Sequence[str],
    rows: tt.Iterable[tt.Mapping[str, tt.Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.max_steps <= 0:
        raise ValueError("--max-steps debe ser mayor que cero.")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds debe contener semillas únicas.")
    if {42, 123, 2024}.intersection(args.seeds):
        raise ValueError("No uses las semillas finales 42, 123 y 2024 para tuning.")

    out_dir = args.out_dir or pathlib.Path("results/tuning") / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir, logs_dir = out_dir / "runs", out_dir / "logs"
    runs_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    trial_path = out_dir / "trial_results.csv"
    trial_rows: tt.List[tt.Dict[str, tt.Any]] = []

    candidates = [
        Candidate(n_steps, learning_rate)
        for n_steps, learning_rate in itertools.product(
            N_STEP_VALUES, LEARNING_RATES
        )
    ]
    model_cls = (
        DuelingCartPoleDQN if args.variant == "n_step_dueling" else CartPoleDQN
    )
    for candidate_idx, candidate in enumerate(candidates, start=1):
        for seed in args.seeds:
            stem = (
                f"n-{candidate.n_steps}_lr-{candidate.learning_rate:g}_seed-{seed}"
            )
            run_path, log_path = (
                runs_dir / f"{stem}.csv",
                logs_dir / f"{stem}.log",
            )
            params = Hyperparams(
                max_steps=args.max_steps,
                learning_rate=candidate.learning_rate,
                epsilon_frames=EPSILON_FRAMES,
            )
            print(
                f"{args.variant} trial {candidate_idx}/{len(candidates)} "
                f"seed={seed} n_steps={candidate.n_steps} "
                f"lr={candidate.learning_rate:g}"
            )
            with log_path.open("w", encoding="utf-8") as log_file:
                with redirect_stdout(log_file):
                    _, steps, final_mean = train(
                        params=params,
                        seed=seed,
                        device=torch.device(args.dev),
                        out_path=run_path,
                        stop_on_solve=False,
                        model_cls=model_cls,
                        n_steps=candidate.n_steps,
                    )

            trial_rows.append({
                "variant": args.variant,
                "n_steps": candidate.n_steps,
                "learning_rate": candidate.learning_rate,
                "epsilon_frames": EPSILON_FRAMES,
                "seed": seed,
                "environment_steps": steps,
                "final_reward_mean_last_100": final_mean,
                "run_csv": str(run_path),
                "log_file": str(log_path),
            })
            write_rows(trial_path, TRIAL_FIELDS, trial_rows)
            print(f"  reward_last_100={final_mean:.2f} steps={steps}")

    summaries = []
    for candidate in candidates:
        scores = [
            float(row["final_reward_mean_last_100"])
            for row in trial_rows
            if row["n_steps"] == candidate.n_steps
            and row["learning_rate"] == candidate.learning_rate
        ]
        summaries.append({
            "variant": args.variant,
            "n_steps": candidate.n_steps,
            "learning_rate": candidate.learning_rate,
            "epsilon_frames": EPSILON_FRAMES,
            "mean_reward_last_100": statistics.mean(scores),
            "std_reward_across_tuning_seeds": (
                statistics.stdev(scores) if len(scores) > 1 else 0.0
            ),
            "tuning_seeds": " ".join(map(str, args.seeds)),
        })
    summaries.sort(
        key=lambda row: (
            -float(row["mean_reward_last_100"]),
            float(row["std_reward_across_tuning_seeds"]),
            int(row["n_steps"]),
            float(row["learning_rate"]),
        )
    )
    write_rows(out_dir / "candidate_summary.csv", SUMMARY_FIELDS, summaries)

    best = summaries[0]
    selected = {
        "variant": args.variant,
        "n_steps": int(best["n_steps"]),
        "learning_rate": float(best["learning_rate"]),
        "epsilon_frames": EPSILON_FRAMES,
        "max_steps": args.max_steps,
        "selection_metric": METRIC,
        "mean_reward_last_100": float(best["mean_reward_last_100"]),
        "std_reward_across_tuning_seeds": float(
            best["std_reward_across_tuning_seeds"]
        ),
        "tuning_seeds": args.seeds,
    }
    selected_path = out_dir / "selected_hyperparams.json"
    selected_path.write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Resumen: {out_dir / 'candidate_summary.csv'}")
    print(f"Configuración seleccionada: {selected_path}")
    print(
        f"n_steps={selected['n_steps']}, lr={selected['learning_rate']:g}, "
        f"media últimos 100={selected['mean_reward_last_100']:.2f}"
    )


if __name__ == "__main__":
    main()
