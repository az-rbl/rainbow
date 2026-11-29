#!/usr/bin/env python3
"""Entrena N-step DQN o N-step + Dueling DQN en CartPole-v1."""

import argparse
import json
import math
import pathlib
import typing as tt

import torch

from train_base import CartPoleDQN, DuelingCartPoleDQN, Hyperparams, train

DEFAULT_N_STEPS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="N-step DQN, opcionalmente combinado con Dueling."
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria.")
    parser.add_argument("--max-steps", type=int, default=Hyperparams.max_steps)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--dev", default="cpu", help="Dispositivo PyTorch.")
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        help="JSON de configuración generado por tune_n_step.py.",
    )
    parser.add_argument(
        "--dueling",
        action="store_true",
        help="Usar la red Dueling además de los retornos N-step.",
    )
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epsilon-frames", type=int)
    parser.add_argument(
        "--stop-on-solve",
        action="store_true",
        help="Detenerse al alcanzar un promedio de 475 en 100 episodios.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_steps <= 0:
        raise ValueError("--max-steps debe ser mayor que cero.")

    variant = "n_step_dueling" if args.dueling else "n_step"
    config: tt.Mapping[str, tt.Any] = {}
    if args.config is not None:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"La configuración debe ser un objeto JSON: {args.config}")
        if loaded.get("variant") != variant:
            raise ValueError(
                f"La configuración {args.config} no corresponde a {variant}."
            )
        config = loaded

    n_steps = args.n_steps if args.n_steps is not None else int(
        config.get("n_steps", DEFAULT_N_STEPS)
    )
    learning_rate = args.learning_rate if args.learning_rate is not None else float(
        config.get("learning_rate", Hyperparams.learning_rate)
    )
    epsilon_frames = (
        args.epsilon_frames
        if args.epsilon_frames is not None
        else int(config.get("epsilon_frames", Hyperparams.epsilon_frames))
    )
    if n_steps < 1 or epsilon_frames < 1:
        raise ValueError("n_steps y epsilon_frames deben ser mayores que cero.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate debe ser un número finito mayor que cero.")

    out_path = args.out or pathlib.Path(f"results/{variant}_seed{args.seed}.csv")
    train(
        params=Hyperparams(
            max_steps=args.max_steps,
            learning_rate=learning_rate,
            epsilon_frames=epsilon_frames,
        ),
        seed=args.seed,
        device=torch.device(args.dev),
        out_path=out_path,
        stop_on_solve=args.stop_on_solve,
        model_cls=DuelingCartPoleDQN if args.dueling else CartPoleDQN,
        n_steps=n_steps,
    )


if __name__ == "__main__":
    main()
