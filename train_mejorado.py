#!/usr/bin/env python3
"""Entrena Dueling DQN en CartPole-v1; comparte el bucle con el baseline."""

import argparse
import json
import math
import pathlib
import typing as tt

import torch

from train_base import DuelingCartPoleDQN, Hyperparams, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dueling DQN con ptan para CartPole-v1."
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=Hyperparams.max_steps,
        help="Máximo de interacciones con el entorno.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("rewards_mejorado.csv"),
        help="Ruta del CSV de salida.",
    )
    parser.add_argument(
        "--dev", default="cpu", help="Dispositivo PyTorch (default: cpu)."
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        help="JSON de hiperparámetros generado por tune_mejorado.py.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Sobrescribe la tasa de aprendizaje del JSON o del valor por defecto.",
    )
    parser.add_argument(
        "--epsilon-frames",
        type=int,
        help="Sobrescribe la duración de decaimiento epsilon.",
    )
    parser.add_argument(
        "--stop-on-solve",
        action="store_true",
        help="Detenerse al alcanzar un promedio de 475 en 100 episodios.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.max_steps <= 0:
        raise ValueError("--max-steps debe ser mayor que cero.")
    config: tt.Mapping[str, tt.Any] = {}
    if args.config is not None:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"La configuración debe ser un objeto JSON: {args.config}")
        config = loaded

    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else float(config.get("learning_rate", Hyperparams.learning_rate))
    )
    epsilon_frames = (
        args.epsilon_frames
        if args.epsilon_frames is not None
        else int(config.get("epsilon_frames", Hyperparams.epsilon_frames))
    )
    if not math.isfinite(learning_rate) or learning_rate <= 0 or epsilon_frames <= 0:
        raise ValueError("learning_rate y epsilon_frames deben ser mayores que cero.")

    train(
        params=Hyperparams(
            max_steps=args.max_steps,
            learning_rate=learning_rate,
            epsilon_frames=epsilon_frames,
        ),
        seed=args.seed,
        device=torch.device(args.dev),
        out_path=args.out,
        stop_on_solve=args.stop_on_solve,
        model_cls=DuelingCartPoleDQN,
    )
