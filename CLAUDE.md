# CLAUDE.md — Proyecto Integrador DRL (TSIA 7AV2, Unidad III)

## Contexto
Proyecto escolar por equipo: implementar, entrenar, evaluar y demostrar un agente de
**aprendizaje por refuerzo profundo** en un entorno de **Gymnasium** (prohibidos FrozenLake y
CartPole). Entrega: **un solo notebook** `notebooks/proyecto_integrador.ipynb` + pesos en
`models/`. Fecha límite: **lunes 14 de diciembre de 2026, 18:00**. Vale 30 % del curso.

**Cambio (10 dic):** se canceló la defensa presencial; el profesor solo revisará lo subido.
El notebook debe entregarse **ejecutado, con todas sus salidas** (entrenamiento real, evaluación,
gráficas, recuperación de pesos y demo en video/fotogramas) y con explicaciones suficientes para
que se entienda sin exposición. El usuario es nuevo en RL: explicarle siempre cada parte.

- Instrucciones y rúbrica originales: `docs/referencia/TSIA_7AV2_Proyecto_Integrador_Instrucciones_y_Rubrica.docx`
- Análisis del documento, checklist y calendario: `docs/03_documento_y_rubrica.md`
- Propuestas de entorno (recomendada: **LunarLander-v3 + DQN en PyTorch**): `docs/02_propuestas.md`
- Guía de conceptos y preguntas de defensa: `docs/01_que_es_DRL.md`

## Stack y comandos
- Python 3.12 gestionado con **uv** (`pyproject.toml`, `uv.lock`). Gymnasium (con Box2D), PyTorch, NumPy, Matplotlib, Jupyter.
- Instalar/sincronizar: `uv sync`
- Verificar entorno: `uv run python scripts/check_env.py`
- Abrir notebook: `uv run jupyter lab` (kernel del `.venv`)
- Agregar dependencia: `uv add <paquete>` (y reflejarla en la celda 0 del notebook para Colab)

## Reglas del proyecto (derivadas de la rúbrica)
- Todo resultado, gráfica o tabla debe venir de **ejecuciones reales**; nunca inventar números.
- Separar siempre **entrenamiento** (ε > 0, con gradientes) de **evaluación** (ε = 0, `torch.no_grad()`, sin `optimizer.step()`).
- La pérdida no es métrica de éxito; la métrica es el **retorno** de evaluación.
- Objetivo TD: bootstrap con `(1 - terminated)`, **no** con `truncated`.
- Usar red neuronal (C3 exige "actualización neuronal"); no entregar solo Q-table.
- El modo de entrenamiento **breve** guarda en `models/breve/` y nunca sobrescribe el modelo completo (`models/*.pt`).
- Fijar semillas (`random`, `numpy`, `torch`, `env.reset(seed=...)`, `action_space.seed`).
- El notebook está en español; cada integrante debe poder explicar el código → preferir código claro sobre código ingenioso.

## Orquestación con Gemini (`/orchestration`)
En este proyecto se puede usar **`/orchestration`** (skill de Orca) para delegar trabajo a
**Gemini** como agente *worker* de Orca y recibir su resultado de vuelta. Ejemplos de uso:
- "/orchestration pídele a Gemini que revise la sección 2 (PEAS y MDP) contra la documentación de LunarLander y reporte errores"
- "/orchestration que Gemini haga una revisión independiente del código DQN (objetivo TD, red objetivo, evaluación)"
- "/orchestration que Gemini (Antigravity) revise que el notebook se entienda sin explicación oral"

Notas:
- **Usar `--agent antigravity`, no `--agent gemini`.** Desde el 10 dic, Gemini CLI rechaza el login
  con cuenta personal ("This client is no longer supported for Gemini Code Assist for individuals…
  migrate to Antigravity"). Antigravity (`agy`, instalado en `~/.local/bin/agy`) usa modelos
  Gemini y funciona como worker estructurado de Orca. Orca además detecta Gemini CLI 0.54.0
  (demasiado viejo para el modo chat) aunque en la terminal hay 0.73.0.
- La primera vez en una carpeta, el agente puede pedir "trust folder" y autenticación: eso lo
  responde el usuario en la terminal de Orca, no Claude.
- Para revisiones, pedir explícitamente **solo lectura** en el spec (el worker comparte el workspace).
- El worker es una **segunda opinión**; las decisiones finales y los resultados reales se verifican aquí.
