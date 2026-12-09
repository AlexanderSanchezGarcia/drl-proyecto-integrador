# Propuestas de proyecto

Restricción del documento: **cualquier entorno de Gymnasium excepto FrozenLake y CartPole**.
El profesor valora un resultado "limitado, técnicamente correcto y bien analizado" por encima
de algo ambicioso. Con la entrega a más tardar el **lunes 14 de diciembre de 2026, 18:00**,
conviene un entorno que entrene en minutos en una laptop o en Colab.

Todos los entornos de abajo fueron verificados en el entorno de este repo
(`uv run python scripts/check_env.py`).

---

## ⭐ Propuesta A (recomendada): LunarLander-v3 + DQN

**Problema**: aterrizar un módulo lunar suavemente entre dos banderas, usando el motor
principal y los laterales.

| Elemento | Detalle |
|---|---|
| Observación | Vector de 8: posición x,y · velocidad x,y · ángulo · velocidad angular · contacto pierna izq./der. (booleanos) |
| Acciones | Discreto(4): nada, motor izquierdo, motor principal, motor derecho |
| Recompensa | Moldeada: + por acercarse/frenar/estar nivelado, +10 por cada pierna en contacto, −0.3/frame por motor principal, −0.03 por lateral, **+100 aterrizar / −100 chocar** |
| Terminación | Choca, sale de pantalla o queda en reposo |
| Truncamiento | 1000 pasos |
| Criterio de éxito | Retorno medio **≥ 200** en 100 episodios de evaluación (umbral oficial de "resuelto") |
| Referencias | Política aleatoria (medido: −170 ± 37 en 5 ep) y **heurística incluida en Gymnasium** (`gymnasium.envs.box2d.lunar_lander.heuristic`, medido: +264 ± 39 en 20 ep) |
| Costo | ~300k–500k pasos; 15–40 min en CPU |

**Por qué es buena**: estado continuo (justifica claramente DRL vs. Q-table), acciones
discretas (DQN directo, se adapta el código de CartPole de clase cambiando 2 números),
recompensa rica para analizar, criterio de éxito oficial, baseline heurístico gratis para
comparar, y una demo visual muy clara en la defensa.

**Riesgos**: el entrenamiento es algo variable entre semillas; mitigar guardando el mejor
checkpoint según evaluación y reportando la variabilidad (eso suma en C5).

**Extras opcionales (para "mejoras")**: Double DQN, viento (`enable_wind=True`) como prueba de
robustez, comparar 2–3 semillas.

---

## Propuesta B (la más segura): Acrobot-v1 + DQN

**Problema**: un péndulo doble con un solo motor en la articulación central; balancear la
punta por encima de una línea.

| Elemento | Detalle |
|---|---|
| Observación | 6: cos/sen de los dos ángulos + 2 velocidades angulares |
| Acciones | Discreto(3): torque −1, 0, +1 |
| Recompensa | −1 por paso hasta lograrlo (0 al llegar) |
| Terminación / Truncamiento | Punta sobre la línea / 500 pasos |
| Criterio de éxito | Retorno medio ≥ −100 (llega en < 100 pasos) |
| Referencia | Aleatorio ≈ −500 (casi nunca lo logra) |
| Costo | ~50k–100k pasos; 5–10 min en CPU, sin dependencias extra |

**Pros**: entrena rápido y confiable; código casi igual al de CartPole.
**Contras**: muy parecido a CartPole (menos vistoso); recompensa simple, menos que analizar.

---

## Propuesta C (con más riesgo, más interesante): MountainCar-v0 + DQN

**Problema**: un carro sin fuerza suficiente debe balancearse para subir la colina.

| Elemento | Detalle |
|---|---|
| Observación | 2: posición, velocidad |
| Acciones | Discreto(3): empujar izq., nada, der. |
| Recompensa | −1 por paso; **recompensa escasa** (solo se "nota" al llegar) |
| Terminación / Truncamiento | Posición ≥ 0.5 / 200 pasos |
| Criterio de éxito | Tasa de llegada a la meta; "resuelto" oficial = media ≥ −110 |

**Pros**: el problema de exploración da mucho para analizar.
**Contras**: DQN básico con frecuencia **no aprende nada** sin trucos (más pasos, ε lento,
moldear la recompensa). Arriesgado con 5 días.

---

## Propuesta D (método distinto): Pendulum-v1 o LunarLanderContinuous + SAC/TD3

Acciones **continuas** → DQN no aplica; se usaría un actor-crítico (SAC/TD3/PPO), p. ej. con
Stable-Baselines3. El documento lo permite ("si se usa otro método, explicar sus componentes"),
pero hay que explicar actor, crítico, entropía, etc., y usar una librería puede debilitar C3
("el código implementa… la actualización neuronal"). **Solo si el equipo ya domina el tema.**

---

## Descartada: Taxi-v4 / Blackjack con Q-table

El documento menciona Q-table, pero la rúbrica **C3** exige "actualización neuronal" y
"aprendizaje neuronal técnicamente válido". Una Q-table pura arriesga 0 en C3 y además la
materia es *aprendizaje por refuerzo profundo*. Si se usa Taxi, tendría que ser con una red
(estado one-hot → MLP), lo cual es difícil de justificar frente a la tabla.

---

## Recomendación

**LunarLander-v3 + DQN en PyTorch**, con Acrobot-v1 como plan B si el entrenamiento da
problemas (el mismo código sirve para ambos cambiando `ENV_ID` y el criterio de éxito).
