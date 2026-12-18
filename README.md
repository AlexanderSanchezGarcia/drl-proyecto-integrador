# Proyecto Integrador · Aprendizaje por Refuerzo Profundo

TSIA 7AV2 · Unidad III. Agente DRL entrenado, evaluado y demostrado en un entorno de
[Gymnasium](https://gymnasium.farama.org/).

**Propuesta:** `LunarLander-v3` + **DQN** en PyTorch (ver [docs/02_propuestas.md](docs/02_propuestas.md)).

## Estructura

```
.
├── notebooks/
│   └── proyecto_integrador.ipynb   # ENTREGABLE: único notebook (secciones 0–7)
├── models/
│   ├── completo/dqn_mejor.pt       # AGENTE ENTREGADO (mejor modelo según validación)
│   ├── completo/dqn_final.pt       # último modelo del entrenamiento completo
│   ├── semillas/s1..s3/            # entrenamientos extra para medir variabilidad
│   └── breve/                      # entrenamiento breve (no se versiona)
├── results/                        # CSV de entrenamiento/evaluación y gráficas (el video no se versiona)
├── scripts/
│   ├── check_env.py                # verificación del entorno
│   └── empaquetar_entrega.sh       # genera entrega/*.zip para subir a la plataforma
├── docs/
│   ├── 01_que_es_DRL.md            # guía de conceptos + preguntas de defensa
│   ├── 02_propuestas.md            # propuestas de entorno/algoritmo
│   ├── 03_documento_y_rubrica.md   # análisis del documento, checklist, calendario
│   ├── 04_guia_de_lectura.md       # orden sugerido para leer y entender el proyecto
│   ├── 05_trabajo_futuro_QRL.md    # idea pendiente: DQN con circuito cuántico variacional
│   └── referencia/                 # instrucciones y rúbrica originales (.docx)
├── CLAUDE.md                       # contexto para Claude Code (incluye /orchestration con Gemini)
├── pyproject.toml / uv.lock        # dependencias (uv)
└── requirements.txt                # dependencias (pip / Colab)
```

## Instalación

### Opción 1 — local con uv (recomendado)
```bash
# instalar uv: https://docs.astral.sh/uv/  (macOS: brew install uv)
git clone <url-del-repo> && cd <repo>
uv sync                                  # crea .venv con Python 3.12 y todas las dependencias
uv run python scripts/check_env.py       # verifica Gymnasium + Box2D + PyTorch
uv run jupyter lab                       # abrir notebooks/proyecto_integrador.ipynb
```

### Opción 2 — pip
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
> Si `box2d` falla al instalar, instala `swig` primero (`brew install swig` / `pip install swig`).

### Opción 3 — Google Colab
Abrir el notebook en Colab y ejecutar la celda de la sección 0 (instala `swig` y `gymnasium[box2d]`).
Para revisar sin reentrenar, clonar el repo o subir `models/` y `results/` junto a `notebooks/`.

## Uso del notebook
El notebook se entrega **ya ejecutado**, con todas las salidas reales. Para volver a correrlo:

| Opción (sección 1) | Qué hace | Tiempo aprox. (CPU) |
|---|---|---|
| `ENTRENAR_COMPLETO = True` | Entrena el modelo completo (500 000 pasos) y 3 semillas extra; sobrescribe `models/completo/` y `models/semillas/` | ≈ 7 min |
| `ENTRENAR_COMPLETO = False` | **Recuperación/revisión:** carga los pesos y registros guardados, evalúa, grafica y demuestra sin reentrenar | ≈ 1 min |

En ambos casos la sección 6.4 ejecuta un **entrenamiento breve** (30 000 pasos) que guarda en `models/breve/` y comprueba con MD5 que el modelo completo no se modifica.

## Resultado principal
Agente DQN (MLP 8-128-128-4) en 100 episodios de prueba nunca vistos: **retorno medio 267.3 ± 43.5, 97 % de episodios ≥ 200, 96 % de aterrizajes** (criterio de éxito: media ≥ 200). Referencias en los mismos episodios: aleatoria −177.6; heurística de Gymnasium 256.6.
