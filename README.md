# Comparación de agentes DQN en CartPole-v1

Este proyecto compara cuatro variantes: DQN base, Dueling DQN, N-step DQN y N-step + Dueling DQN. La red Dueling separa la estimación del valor del estado `V(s)` y la ventaja de cada acción `A(s,a)`, y las combina como `Q(s,a) = V(s) + A(s,a) - mean_a(A(s,a))`. N-step acumula recompensas a lo largo de varios pasos y descuenta el bootstrap como `gamma ** n_steps`.

Ambas variantes comparten el entrenador de `train_base.py`, la arquitectura de 128 unidades ocultas y los hiperparámetros no ajustados: Adam, batch de 64, `gamma=0.99`, replay de 15,000 transiciones, inicio con 500 transiciones, sincronización del target cada 500 actualizaciones y clipping del gradiente a norma 10. El DQN base conserva su configuración (`learning_rate=5e-4`, `epsilon_frames=3000`); el script de búsqueda ajusta esos dos parámetros para Dueling. Las seis corridas finales usan 30,000 interacciones sin parada anticipada. Las semillas fijan Python, NumPy, PyTorch y los espacios de Gymnasium.

## Fine-tuning y reproducción

Instala las dependencias de `requirements.txt` y ejecuta desde la raíz. Cada búsqueda usa las semillas de tuning 7 y 17 (separadas de las semillas finales 42, 123 y 2024), compara la media de reward en los últimos 100 episodios y guarda los trials y la configuración seleccionada.

```bash
python tune_mejorado.py --seeds 7 17 --max-steps 30000
python tune_n_step.py --variant n_step --seeds 7 17 --max-steps 30000
python tune_n_step.py --variant n_step_dueling --seeds 7 17 --max-steps 30000
for seed in 42 123 2024; do
  python train_base.py --seed "$seed" --max-steps 30000 --no-stop-on-solve --out "results/base_seed${seed}.csv"
  python train_mejorado.py --seed "$seed" --max-steps 30000 --config results/tuning/selected_hyperparams.json --out "results/mejorado_seed${seed}.csv"
  python train_n_step.py --seed "$seed" --max-steps 30000 --config results/tuning/n_step/selected_hyperparams.json --out "results/n_step_seed${seed}.csv"
  python train_n_step.py --dueling --seed "$seed" --max-steps 30000 --config results/tuning/n_step_dueling/selected_hyperparams.json --out "results/n_step_dueling_seed${seed}.csv"
done
python plot_results.py
```

Las corridas finales usan 30,000 interacciones, idéntico para los cuatro modelos, y guardan episodio, recompensa, duración del episodio y pasos acumulados. `plot_results.py` guarda `figures/comparativa.png` con cuatro curvas, suavizado de 50 episodios y bandas de ±1 desviación estándar entre semillas, además de `results/metrics.csv` con métricas por modelo.

Los resultados y configuraciones seleccionadas del Dueling simple quedan en `results/tuning/`; los de N-step y N-step + Dueling quedan respectivamente en `results/tuning/n_step/` y `results/tuning/n_step_dueling/`. Para ambos N-step se probaron `n_steps` ∈ {2, 3, 5} y `learning_rate` ∈ {`1e-4`, `3e-4`}, manteniendo `epsilon_frames=3000`.

## Resultados finales

Las configuraciones N-step seleccionadas fueron: N-step DQN `n_steps=5`, `learning_rate=3e-4`; N-step + Dueling `n_steps=5`, `learning_rate=1e-4`. Los cuatro resultados finales (media ± desviación estándar entre las tres semillas) son:

El N-step se seleccionó con reward `292.48 ± 1.00` en las semillas de tuning 7 y 17; N-step + Dueling, con `288.39 ± 1.77`. Ambos conservaron `epsilon_frames=3000`. Las configuraciones completas están en sus respectivos `selected_hyperparams.json`.

| Modelo | Reward medio, últimos 100 episodios | Semillas con reward episódico ≥475 |
|---|---:|---:|
| DQN base | 191.21 ± 79.94 | 1/3 |
| Dueling DQN | 251.61 ± 35.40 | 2/3 |
| N-step DQN | 287.07 ± 3.85 | 3/3 |
| N-step + Dueling | 289.85 ± 3.79 | 3/3 |

Ninguna variante alcanzó una media móvil de 100 episodios ≥475 dentro del presupuesto de 30,000 pasos.

## Resultados de esta corrida

El fine-tuning seleccionó `learning_rate=1e-4` y `epsilon_frames=3000` (reward medio final de `261.91 ± 4.82` en las semillas de tuning 7 y 17). En la evaluación separada, el reward medio de los últimos 100 episodios fue `191.21 ± 79.94` para DQN base y `251.61 ± 35.40` para Dueling; el reward episódico ≥475 se alcanzó en 1/3 y 2/3 semillas respectivamente. La tabla completa se genera en `results/metrics.csv`.

## Archivos de resultados

- `results/base_seed{42,123,2024}.csv`
- `results/mejorado_seed{42,123,2024}.csv`
- `results/metrics.csv`
- `figures/comparativa.png`
