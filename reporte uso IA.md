# Declaración de uso de IA generativa



**Estudiante**
- **Nombre y apellidos**: Raúl Badillo Lora
- **Repositorio (URL)**: https://github.com/az-rbl/rainbow
- **Asignatura**: Redes Neuronales Artificiales

## 1. Herramientas utilizadas

| Herramienta | Modalidad | Versión / Modelo | Plan |
|---|---|---|---|
| GitHub Copilot CLI | Agente de programación autónomo dirigido mediante instrucciones iterativas | CLI 1.0.117; modo Auto (selecciona dinámicamente el modelo subyacente) | No confirmado por el estudiante |
| Asistente de IA de otra conversación, usado principalmente para resolver dependencias | Conversación asistida; plataforma no indicada | Según la estimación recibida: ≈20 invocaciones de Gemini 4 Hydrogen y ≈2 de Claude Opus 4.6 | No confirmado por el estudiante |

**Modalidad:** agente autónomo en CLI, con dirección e iteraciones del usuario.

## 2. Propósito del uso

| Fase del proyecto | Propósito |
|---|---|
| Análisis exploratorio del dataset | No aplica como análisis de dataset: el experimento usa el entorno CartPole-v1. Se revisaron las instrucciones de la práctica y ejemplos del capítulo 8. |
| Implementación del forward pass | Implementar y comparar las redes DQN y Dueling; en Dueling, combinar valor y ventaja mediante `Q = V + A - mean(A)`. |
| Implementación del backward pass | Implementar el aprendizaje por diferencia temporal, con objetivo N-step que aplica `gamma ** n_steps` al bootstrap. |
| Diseño del optimizador | Usar Adam y ajustar la tasa de aprendizaje de las variantes solicitadas. |
| Experimentos e hiperparámetros | Ajustar Dueling y las variantes N-step, ejecutar evaluación con semillas separadas y presupuesto igual, y generar CSV y gráfica comparativa. |
| Redacción del reporte | Preparar `informe.md` siguiendo el apartado 5.2 de la práctica y completar esta declaración a partir del historial disponible. |
| Tests | Comprobar sintaxis y CLI, descuento N-step, artefactos de tuning, métricas CSV y gráfica. |
| Otro: documentación y reproducibilidad | Actualizar instrucciones de ejecución y comandos en `README.md`. |
| Otro: dependencias y entorno | En una conversación distinta, resolver dependencias que impedían ejecutar el proyecto. |

## 3. Prompts o instrucciones proporcionadas

Prompts representativos (resumidos, no necesariamente literales):

1. Implementar Dueling DQN siguiendo la práctica y el ejemplo `Chapter08/06_dqn_dueling.py`; evaluar con semillas 42, 123 y 2024, guardar CSV y generar una gráfica.
2. Como el baseline ya tenía fine-tuning, crear un script para ajustar Dueling y repetir la comparación en condiciones equivalentes.
3. Añadir N-step y N-step + Dueling, ajustar ambas variantes y comparar los cuatro modelos en una gráfica.
4. Elaborar `informe.md` conforme al apartado 5.2 de la práctica.
5. En otra conversación, arreglar las dependencias para que el proyecto pueda ejecutarse (paráfrasis; no se dispone del prompt exacto).

## 4. Uso del contenido generado

| Tarea | Herramienta | Output de la IA | Mi intervención |
|---|---|---|---|
| Implementación y experimentos DQN | GitHub Copilot CLI | Cambios al entrenador compartido, redes/variantes, scripts de entrenamiento y tuning, CSV y figura. | Pedí que se ajustara Dueling por separado; después pedí añadir N-step y la combinación, con fine-tuning y evaluación comparable. La conversación registra validaciones de los resultados y del descuento N-step; no permite confirmar qué cambios manuales hice al código. |
| Análisis y documentación | GitHub Copilot CLI | Tabla de métricas y borrador del informe de resultados; comandos de reproducción en README. | Especifiqué que el informe siguiera el punto 5.2 y solicité una comparación justa. Las cifras del informe se contrastaron con `results/metrics.csv` y se verificó la existencia de la gráfica. |
| Reparación de dependencias | Asistente de IA de otra conversación | Ayuda para resolver dependencias necesarias para ejecutar el proyecto. | Según lo indicado, esa conversación se dedicó principalmente a desbloquear la instalación y ejecución. No se proporcionó el detalle de los cambios ni de su revisión manual. |

## 5. Revisión y edición


- Revisé la mayoría y no fue necesario modificarlo.


## 6. Limitaciones y consideraciones éticas

- La IA se utilizó como apoyo para implementación, experimentación y documentación; sus resultados no se tomaron como evidencia sin comprobación.
- Se verificaron los artefactos generados y se mantuvieron separadas las semillas de tuning y evaluación.
- La comparación está limitada por tres semillas finales y un presupuesto fijo de 30,000 interacciones por corrida.


## 7. Costo de IA

### Análisis cuantitativo de la conversación

Los datos siguientes corresponden a otra conversación, usada principalmente para arreglar dependencias y conseguir que el proyecto ejecutara. Son estimaciones aportadas por el estudiante a partir del análisis de esa conversación, no datos de facturación verificados. El análisis contabilizó seis mensajes del usuario y unas 22 invocaciones del modelo.

### Métricas de la conversación

| Métrica | Símbolo | Estimación |
|---|---:|---:|
| Tokens del usuario | `T_usuario` | ≈ 1,200 |
| Tokens de la IA | `T_IA` | ≈ 22,000 |
| Tamaño textual total | `T_text` | ≈ 23,200 |
| Carga computacional estimada | `T_compute` | ≈ 1.74 millones |
| Factor de reprocesamiento | `R` | ≈ 75× |
| Costo monetario estimado | `C_estimado` | ≈ $4.15 USD (rango: $2.50–$8.00) |

### Parámetros de costo asumidos

| Parámetro | Símbolo | Valor asumido |
|---|---:|---:|
| Precio input Gemini 4 Hydrogen | `P_input_G` | $1.25 / millón de tokens |
| Precio output Gemini 4 Hydrogen | `P_output_G` | $10.00 / millón de tokens |
| Tokens input Gemini (≈20 invocaciones) | `T_input_G` | ≈ 1,600,000 |
| Tokens output Gemini | `T_output_G` | ≈ 20,000 |
| Precio input Claude Opus 4.6 | `P_input_C` | $15.00 / millón de tokens |
| Precio output Claude Opus 4.6 | `P_output_C` | $75.00 / millón de tokens |
| Tokens input Claude (≈2 invocaciones) | `T_input_C` | ≈ 120,000 |
| Tokens output Claude | `T_output_C` | ≈ 2,000 |

El desglose estimado es: Gemini input, `1.6M × $1.25/1M = $2.00`; Gemini output, `20K × $10/1M = $0.20`; Claude input, `120K × $15/1M = $1.80`; Claude output, `2K × $75/1M = $0.15`. Total estimado: **$4.15 USD**. Los componentes suman ≈1.742 millones de tokens, por lo que `T_compute` se redondea aquí a 1.74 millones y `R` a 75×; el cálculo recibido inicialmente los redondeó a 1.72 millones y 74×.

**Nota metodológica:** la estimación recibida cuenta como `T_IA` el texto narrativo, archivos/código generados y parámetros de llamadas a herramientas; además, atribuye una parte importante de `T_compute` a resultados de herramientas reprocesados en el contexto. Por tanto, refleja una estimación del consumo de la sesión, pero no sigue estrictamente la instrucción del formato de excluir herramientas y artefactos del tamaño textual. Los precios son referencias aproximadas, no tarifas verificadas del backend; el rango de incertidumbre informado es **$2.50–$8.00 USD**.

**Interpretación:** el estimado de **$4.15 USD** fue mayor de lo que esperaba el estudiante. Aunque la conversación se usó sobre todo para arreglar dependencias y poder ejecutar el proyecto, tanto los precios como el cómputo acumulado son estimaciones, no un cargo real comprobado.

**Comentario del estudiante:** Me sorprendió que el costo estimado fuera más alto de lo que esperaba. La conversación se usó principalmente para arreglar las dependencias y lograr que todo corriera; el rango de $2.50–$8.00 y los precios asumidos hacen que el costo exacto siga siendo incierto.

## 8. Reflexión general



- En otra conversación, la IA ayudó principalmente a resolver las dependencias que impedían ejecutar el proyecto; en esta, apoyó la implementación de cuatro variantes DQN y la preparación de resultados.
- La dirección del trabajo fue iterativa: se pidió primero Dueling, después su ajuste y finalmente las variantes N-step.
- La comparación final mantuvo un presupuesto común y reservó semillas distintas para tuning y evaluación.
- Se contrastaron las métricas con los CSV generados y se comprobó la figura comparativa.
- También se revisó que el objetivo N-step aplicara el descuento correspondiente.

