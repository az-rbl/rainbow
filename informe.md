# Informe — Ablación de DQN en CartPole-v1

## 1. Introducción

Se comparan cuatro agentes basados en DQN: el baseline, Dueling DQN, N-step DQN y la combinación N-step + Dueling. Dueling separa el valor global de un estado de la ventaja relativa de las acciones; N-step propaga recompensas de varios pasos en un solo objetivo de aprendizaje. Se espera que estas modificaciones aceleren la asignación de crédito en CartPole, aunque su beneficio depende de la estabilidad de la actualización y de la semilla.

La comparación final usa tres semillas no utilizadas para ajustar los parámetros (42, 123 y 2024) y un presupuesto común de 30,000 interacciones por ejecución. Los resultados se presentan como evidencia de este presupuesto, no como una garantía de resolución del entorno.

## 2. Implementación

El entrenamiento está implementado en `train_base.py` y reutiliza `ptan.agent.DQNAgent`, `ptan.actions.EpsilonGreedyActionSelector`, `ptan.agent.TargetNet`, `ptan.experience.ExperienceSourceFirstLast` y `ptan.experience.ExperienceReplayBuffer`. CartPole tiene cuatro observaciones y dos acciones, por lo que las redes usan capas totalmente conectadas, sin wrappers de Atari ni CNN.

La red Dueling comparte un extractor de características y tiene streams separados para valor y ventaja. La agregación es:

```text
Q(s,a) = V(s) + A(s,a) - mean_a(A(s,a))
```

En las variantes N-step, `ExperienceSourceFirstLast` produce retornos de cinco pasos. Para transiciones no terminales, el objetivo usa el descuento correspondiente:

```text
R_n = sum(k=0..n-1) gamma^k * r[t+k]
y   = R_n + gamma^n * max_a Q_target(s[t+n], a)
```

En estados terminales no se añade bootstrap. El pseudocódigo común es:

```text
inicializar red online, red target y replay buffer
recolectar transiciones con ExperienceSourceFirstLast(steps_count=n)
repetir hasta MAX_STEPS:
    samplear batch del replay
    calcular el objetivo Bellman (gamma^n para N-step)
    optimizar la red online con MSE y clipping del gradiente
    sincronizar la red target cada 500 actualizaciones
```

Los hiperparámetros compartidos son `gamma=0.99`, batch 64, replay de 15,000 transiciones, warm-up de 500, epsilon de 1.0 a 0.01 en 3,000 actualizaciones y clipping de gradiente a norma 10. Las variantes Dueling y N-step se ajustaron con semillas de tuning 7 y 17, usando como criterio el reward medio de los últimos 100 episodios. Las configuraciones finales fueron:

| Variante | `learning_rate` | `n_steps` | Epsilon decay |
|---|---:|---:|---:|
| DQN base | `5e-4` | 1 | 3,000 |
| Dueling DQN | `1e-4` | 1 | 3,000 |
| N-step DQN | `3e-4` | 5 | 3,000 |
| N-step + Dueling | `1e-4` | 5 | 3,000 |

Los cambios principales están en `train_base.py` (entrenador compartido, red Dueling y retorno N-step), los scripts `train_mejorado.py` y `train_n_step.py` (ejecución de variantes), y `tune_mejorado.py` y `tune_n_step.py` (búsquedas). El baseline conserva sus hiperparámetros previamente ajustados (`learning_rate=5e-4`, `epsilon_frames=3000`). Para Dueling se probaron seis combinaciones de `learning_rate` {`1e-4`, `3e-4`, `5e-4`} y `epsilon_frames` {3,000, 10,000}; para cada variante N-step se probaron seis combinaciones de `n_steps` {2, 3, 5} y `learning_rate` {`1e-4`, `3e-4`}, con epsilon decay fijo en 3,000. `plot_results.py` genera el gráfico y la tabla completa de métricas. Los comandos exactos de ajuste y reproducción están en `README.md`.

## 3. Resultados

La tabla reporta, para cada semilla, el promedio de reward de sus últimos 100 episodios; luego muestra la media y desviación estándar entre las tres semillas. Los pasos corresponden al primer episodio con reward ≥475; entre paréntesis se indica cuántas semillas lo alcanzaron.

| Modelo | Reward final medio ± DE | Pasos al primer reward ≥475 (media ± DE; semillas) |
|---|---:|---:|
| DQN base | 191.21 ± 79.94 | 4,870 ± 0 (1/3) |
| Dueling DQN | 251.61 ± 35.40 | 8,670.5 ± 6,663.1 (2/3) |
| N-step DQN | 287.07 ± 3.85 | 4,368.7 ± 581.6 (3/3) |
| N-step + Dueling | 289.85 ± 3.79 | 6,251.7 ± 726.2 (3/3) |

La figura compara las curvas suavizadas con una ventana de 50 episodios; las bandas muestran ±1 desviación estándar entre semillas.

![Comparación de los cuatro modelos en CartPole-v1](figures/comparativa.png)

## 4. Discusión

Con 30,000 pasos, las dos variantes N-step obtuvieron los mayores rewards finales y menor variabilidad entre semillas que el baseline. N-step superó al baseline en 95.86 puntos de reward medio; la combinación N-step + Dueling lo superó en 98.64 puntos. El reward final de N-step + Dueling fue solo 2.78 puntos mayor que N-step, diferencia pequeña frente a las desviaciones observadas, por lo que este experimento no demuestra un beneficio adicional claro de Dueling al añadirlo sobre N-step.

Dueling por sí solo mejoró el reward medio frente al baseline en esta corrida, pero no alcanzó el reward ≥475 tan pronto como N-step y su variación en pasos al umbral fue alta. N-step alcanzó al menos un episodio con reward ≥475 en las tres semillas. Sin embargo, **ninguno de los cuatro agentes mantuvo un promedio de 475 en 100 episodios** dentro del presupuesto; alcanzar el umbral en un episodio no equivale a resolver CartPole según ese criterio.

Estos resultados son compatibles con que los retornos de varios pasos propaguen más rápidamente la señal de recompensa. La conclusión es limitada por tres semillas de evaluación, dos semillas de tuning por configuración y el presupuesto corto. Con más tiempo, ampliaría el fine-tuning a más semillas y probaría presupuestos de entrenamiento mayores manteniendo el mismo número de pasos para las cuatro variantes. También evaluaría por separado la velocidad para alcanzar el criterio sostenido de resolución, no solo el primer episodio de reward alto.
