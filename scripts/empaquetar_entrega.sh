#!/usr/bin/env bash
# Genera el .zip de entrega en entrega/ (no se versiona).
# Incluye solo lo que el profesor necesita: notebook ejecutado, pesos, resultados y dependencias.
# Uso: bash scripts/empaquetar_entrega.sh
set -euo pipefail

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
NOMBRE="TSIA_7AV2_Equipo3_Proyecto_Integrador_DRL"
DESTINO="$RAIZ/entrega"
STAGE="$DESTINO/$NOMBRE"

rm -rf "$STAGE" "$DESTINO/$NOMBRE.zip"
mkdir -p "$STAGE"/{notebooks,models,results,scripts}

cp "$RAIZ/notebooks/proyecto_integrador.ipynb" "$STAGE/notebooks/"
cp -R "$RAIZ/models/completo" "$RAIZ/models/semillas" "$STAGE/models/"
cp "$RAIZ"/results/*.csv "$RAIZ"/results/*.png "$STAGE/results/"
if [ -d "$RAIZ/results/videos" ]; then cp -R "$RAIZ/results/videos" "$STAGE/results/"; fi
cp "$RAIZ/scripts/check_env.py" "$STAGE/scripts/"
cp "$RAIZ/pyproject.toml" "$RAIZ/uv.lock" "$RAIZ/requirements.txt" "$STAGE/"

cat > "$STAGE/README.md" <<'EOF'
# Proyecto Integrador · Aprendizaje por Refuerzo Profundo

**TSIA 7AV2 · Unidad III · Equipo 3**
Hernández Anaya Ulises · Miguel Alexander Sanchez Garcia · Méndez Carranza Edmundo Ramón

Agente **DQN** (PyTorch) que aprende a aterrizar en **`LunarLander-v3`** (Gymnasium).

## Contenido

```
notebooks/proyecto_integrador.ipynb   ENTREGABLE: notebook único, ya ejecutado con todas sus salidas
models/completo/dqn_mejor.pt          pesos del agente entregado (mejor modelo según validación)
models/completo/dqn_final.pt          pesos al final del entrenamiento
models/semillas/s1..s3/               entrenamientos con otras semillas (variabilidad)
results/                              CSV de entrenamiento/evaluación, gráficas y video de demostración
requirements.txt / pyproject.toml     dependencias (pip o uv)
scripts/check_env.py                  verificación rápida del entorno
```

## Revisar

El notebook se puede leer directamente: contiene el entrenamiento real, las curvas, la
evaluación, la recuperación de pesos y el video de demostración.

## Volver a ejecutar

```bash
pip install -r requirements.txt        # o: uv sync
jupyter lab notebooks/proyecto_integrador.ipynb
```

En la sección 1 del notebook:

| Opción | Qué hace | Tiempo aprox. (CPU) |
|---|---|---|
| `ENTRENAR_COMPLETO = False` | Carga los pesos guardados y evalúa, grafica y demuestra **sin reentrenar** | ≈ 1 min |
| `ENTRENAR_COMPLETO = True` | Reentrena desde cero (500 000 pasos + 3 semillas extra) | ≈ 7 min |

En Google Colab: subir la carpeta completa (con `models/` y `results/`) y ejecutar la celda de la sección 0.
Si `box2d` falla al instalar, instalar `swig` primero.
EOF

find "$STAGE" -name .DS_Store -delete
(cd "$DESTINO" && zip -rqX "$NOMBRE.zip" "$NOMBRE")
echo "Listo: $DESTINO/$NOMBRE.zip ($(du -h "$DESTINO/$NOMBRE.zip" | cut -f1))"
