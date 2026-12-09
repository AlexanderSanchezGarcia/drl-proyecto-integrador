# Proyecto Integrador · Aprendizaje por Refuerzo Profundo

TSIA 7AV2 · Unidad III. Agente DRL entrenado, evaluado y demostrado en un entorno de
[Gymnasium](https://gymnasium.farama.org/).

**Propuesta:** `LunarLander-v3` + **DQN** en PyTorch (ver [docs/02_propuestas.md](docs/02_propuestas.md)).

## Estructura

```
.
├── notebooks/
│   └── proyecto_integrador.ipynb   # ENTREGABLE: único notebook (secciones 0–7)
├── models/                         # pesos entrenados (.pt) — modelo completo
│   └── breve/                      # pesos del entrenamiento breve (no se versiona)
├── results/                        # gráficas / CSV de métricas
├── scripts/
│   └── check_env.py                # verificación del entorno
├── docs/
│   ├── 01_que_es_DRL.md            # guía de conceptos + preguntas de defensa
│   ├── 02_propuestas.md            # propuestas de entorno/algoritmo
│   ├── 03_documento_y_rubrica.md   # análisis del documento, checklist, calendario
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
Subir `models/*.pt` o clonar el repo para usar los pesos entrenados.

## Uso del notebook
En la sección 1 elegir `MODO`:

| MODO | Qué hace |
|---|---|
| `"breve"` | Entrenamiento corto para la demo en vivo; guarda en `models/breve/` |
| `"completo"` | Entrenamiento completo; guarda en `models/` |
| `"recuperacion"` | Carga los pesos de `models/` y demuestra el agente **sin reentrenar** |
