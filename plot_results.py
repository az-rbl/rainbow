#!/usr/bin/env python3
"""Resume los experimentos DQN/Dueling y genera la curva comparativa."""

import csv
import pathlib
import typing as tt

import matplotlib.pyplot as plt
import numpy as np

SEEDS = (42, 123, 2024)
VARIANTS = ("base", "mejorado", "n_step", "n_step_dueling")
DISPLAY_NAMES = {
    "base": "DQN base",
    "mejorado": "Dueling DQN",
    "n_step": "N-step DQN",
    "n_step_dueling": "N-step + Dueling",
}
SMOOTHING_WINDOW = 50
FINAL_WINDOW = 100
SOLVE_REWARD = 475.0
RESULTS_DIR = pathlib.Path("results")


def load_run(variant: str, seed: int) -> tt.Dict[str, np.ndarray]:
    path = RESULTS_DIR / f"{variant}_seed{seed}.csv"
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No hay episodios registrados en {path}")
    required = {"episode", "reward", "total_steps"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{path} debe contener las columnas {sorted(required)}")
    return {
        "episode": np.asarray([int(row["episode"]) for row in rows]),
        "reward": np.asarray([float(row["reward"]) for row in rows]),
        "total_steps": np.asarray([int(row["total_steps"]) for row in rows]),
    }


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return np.convolve(values, np.ones(window) / window, mode="valid")


def first_reached_steps(run: tt.Dict[str, np.ndarray], threshold: float) -> tt.Optional[int]:
    reached = np.flatnonzero(run["reward"] >= threshold)
    if reached.size == 0:
        return None
    return int(run["total_steps"][reached[0]])


def first_solved_steps(run: tt.Dict[str, np.ndarray]) -> tt.Optional[int]:
    if run["reward"].size < FINAL_WINDOW:
        return None
    means = rolling_mean(run["reward"], FINAL_WINDOW)
    reached = np.flatnonzero(means >= SOLVE_REWARD)
    if reached.size == 0:
        return None
    return int(run["total_steps"][reached[0] + FINAL_WINDOW - 1])


def mean_std(values: tt.List[float]) -> tt.Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarize(runs: tt.Dict[str, tt.List[tt.Dict[str, np.ndarray]]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, variant_runs in runs.items():
        final_means = [
            float(np.mean(run["reward"][-FINAL_WINDOW:])) for run in variant_runs
        ]
        threshold_steps = [
            step for run in variant_runs
            if (step := first_reached_steps(run, SOLVE_REWARD)) is not None
        ]
        solve_steps = [
            step for run in variant_runs
            if (step := first_solved_steps(run)) is not None
        ]
        final_mean, final_std = mean_std(final_means)
        reached_mean, reached_std = mean_std(threshold_steps)
        solved_mean, solved_std = mean_std(solve_steps)
        rows.append({
            "variant": variant,
            "final_reward_mean_last_100": final_mean,
            "final_reward_std_across_seeds": final_std,
            "steps_to_first_reward_475_mean": reached_mean if threshold_steps else "",
            "steps_to_first_reward_475_std": reached_std if threshold_steps else "",
            "seeds_reaching_reward_475": len(threshold_steps),
            "steps_to_100_episode_mean_475_mean": solved_mean if solve_steps else "",
            "steps_to_100_episode_mean_475_std": solved_std if solve_steps else "",
            "seeds_solving_100_episode_mean": len(solve_steps),
        })

    metrics_path = RESULTS_DIR / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Variante | Reward final medio ± DE (últimos 100 episodios) | "
          "Pasos al primer reward ≥475 (media ± DE; semillas alcanzadas)")
    for row in rows:
        steps = (
            f'{row["steps_to_first_reward_475_mean"]:.0f} ± '
            f'{row["steps_to_first_reward_475_std"]:.0f} '
            f'({row["seeds_reaching_reward_475"]}/{len(SEEDS)})'
            if row["seeds_reaching_reward_475"] else "no alcanzado"
        )
        print(
            f'{DISPLAY_NAMES[row["variant"]]} | '
            f'{row["final_reward_mean_last_100"]:.2f} ± '
            f'{row["final_reward_std_across_seeds"]:.2f} | {steps}'
        )
    print(f"Métricas guardadas en {metrics_path}")


def main() -> None:
    runs = {
        variant: [load_run(variant, seed) for seed in SEEDS]
        for variant in VARIANTS
    }
    common_episodes = min(
        run["reward"].size for variant_runs in runs.values() for run in variant_runs
    )
    if common_episodes < SMOOTHING_WINDOW:
        raise ValueError(
            f"Se requieren al menos {SMOOTHING_WINDOW} episodios por corrida "
            f"para suavizar; se encontraron {common_episodes}."
        )

    figure, axis = plt.subplots(figsize=(10, 6))
    colors = {
        "base": "tab:blue",
        "mejorado": "tab:orange",
        "n_step": "tab:green",
        "n_step_dueling": "tab:red",
    }
    for variant, variant_runs in runs.items():
        curves = np.stack([
            rolling_mean(run["reward"][:common_episodes], SMOOTHING_WINDOW)
            for run in variant_runs
        ])
        average = curves.mean(axis=0)
        deviation = curves.std(axis=0, ddof=1)
        episodes = np.arange(SMOOTHING_WINDOW, common_episodes + 1)
        axis.plot(
            episodes,
            average,
            label=DISPLAY_NAMES[variant],
            color=colors[variant],
        )
        axis.fill_between(
            episodes,
            average - deviation,
            average + deviation,
            color=colors[variant],
            alpha=0.2,
        )

    axis.set(
        title="Comparación de cuatro agentes DQN en CartPole-v1",
        xlabel="Episodio",
        ylabel="Reward (media móvil de 50 episodios)",
    )
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    output = pathlib.Path("figures/comparativa.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"Gráfico guardado en {output}")
    summarize(runs)


if __name__ == "__main__":
    main()
