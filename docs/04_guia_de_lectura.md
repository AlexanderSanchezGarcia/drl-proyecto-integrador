# Guía de lectura del proyecto (≈ 2 horas)

Objetivo: que entiendas **qué hace el agente, cómo aprende y cómo sabemos que funciona**.
Lee en este orden. Abre el notebook en Jupyter (`uv run jupyter lab`) o en VS Code; **no hace
falta ejecutarlo**, ya tiene todas las salidas guardadas.

---

## Paso 1 · La idea general (20 min) → `docs/01_que_es_DRL.md`

Lee solo la primera mitad (hasta "Ruta de aprendizaje"). Quédate con esto:

- No hay tabla de datos: el agente **genera sus propios datos** jugando en el simulador.
- Ciclo: ve un **estado** → elige una **acción** → recibe una **recompensa** y el siguiente estado.
- Lo que aprende es **Q(s, a)**: "cuántos puntos espero sumar si en el estado s hago la acción a".
  La red neuronal es la que calcula esos Q. Actuar bien = elegir la acción con Q más alto.

## Paso 2 · El problema (20 min) → notebook, celda de título y sección 2

| Qué leer | En qué fijarte |
|---|---|
| Resumen de resultados (arriba) | Es la "respuesta" del proyecto; vuelve a él al final. |
| 2.1–2.2 | Qué es LunarLander y por qué no basta una tabla (el estado es continuo). |
| 2.4 PEAS y 2.5 MDP | Los 8 números que ve el agente, las 4 acciones y de dónde salen los puntos (+100 aterrizar, −100 chocar, gasto de combustible…). |
| 2.6 | El criterio de éxito: **media ≥ 200 en 100 episodios de prueba**. |
| 2.7 (código) | Un episodio con acciones al azar: así se ve `reset()` y `step()`. |

**Compruébalo:** ¿qué diferencia hay entre `terminated` y `truncated`?

## Paso 3 · El algoritmo DQN (40 min) → sección 3 ⭐ la más importante

Lee el texto de cada subsección **antes** de su código. Las piezas:

| Sección | Pieza | La idea en una línea |
|---|---|---|
| 3.1–3.2 | DQN y pseudocódigo | El mapa completo; vuelve a él si te pierdes. |
| 3.3 | Red `QNetwork` | Entra el estado (8 números) → salen 4 valores Q, uno por acción. |
| 3.5 | Replay buffer | Memoria de experiencias; se entrena con lotes **al azar** para no aprender solo de lo último. |
| 3.6 | ε-greedy | Al inicio explora al azar (ε = 1), poco a poco confía en su red (ε = 0.05). |
| 3.7 | **Paso de aprendizaje** | Aquí ocurre el aprendizaje: compara Q(s,a) con el objetivo `r + γ·max Q_objetivo(s')` y ajusta los pesos para acercarlos. |
| 3.8 | Evaluación | Para medir: ε = 0, sin gradientes, sin tocar los pesos. |
| 3.9 | Ciclo completo | Une todo y guarda el **mejor** modelo según la validación. |

Puedes saltarte 3.4 (hiperparámetros) en la primera lectura.

**Compruébalo:** ¿por qué hay dos redes (en línea y objetivo)? ¿Por qué se multiplica por
`(1 − terminated)`?

## Paso 4 · ¿Aprendió? (25 min) → secciones 4 y 5

- **4.3 Curvas:** busca las 3 fases: se estrella, luego aprende a **flotar** (óptimo local) y
  después aprende a **aterrizar**. Observa también que la pérdida **no** indica qué tan bueno es.
- **4.4 Tabla final:** DQN 267.3 (97 % de éxito) frente a 256.6 de la heurística y −177.6 del
  azar. Fíjate por qué el "último" modelo es peor que el "mejor".
- **4.5 Semillas:** se repitió con 4 semillas y las 4 cumplen el criterio. No fue suerte.
- **5.2 Fotogramas** y **5.3 Interpretación:** cómo se ve un episodio típico y uno malo.

**Compruébalo:** ¿por qué la evaluación usa semillas (10000+) que el agente nunca vio?

## Paso 5 · Guardar y recuperar (10 min) → sección 6

- 6.2: se crea una red nueva (aterriza mal, −247.7), se le cargan los pesos y aterriza bien
  **sin reentrenar**. Eso demuestra que los pesos guardados son el agente.
- 6.4: el modo breve entrena 1 minuto en otra carpeta y no toca el modelo entregado (MD5 igual).

## Paso 6 · Cierre (10 min) → sección 7 (Conclusiones)

Vuelve a leer el Resumen del inicio: ahora deberías entender cada número.

---

## Qué NO necesitas leer a fondo

- El código de las gráficas (`plt.subplots…`) y de los videos: es presentación, no RL.
- `docs/02_propuestas.md`: ya se eligió LunarLander + DQN.
- `docs/03_documento_y_rubrica.md`: solo si quieres ver cómo se cubre cada punto de la rúbrica.

## Mapa de archivos

| Archivo | Qué es |
|---|---|
| `notebooks/proyecto_integrador.ipynb` | **La entrega.** Todo está aquí. |
| `models/completo/dqn_mejor.pt` | Los pesos del agente entregado. |
| `models/semillas/` | Agentes de las semillas 1–3 (variabilidad). |
| `results/` | CSV y gráficas que genera el notebook. |
| `docs/` | Guías para ti; no son parte de la entrega. |
