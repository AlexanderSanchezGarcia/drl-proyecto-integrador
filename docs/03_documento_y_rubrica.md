# Análisis del documento del profesor

Fuente: `docs/referencia/TSIA_7AV2_Proyecto_Integrador_Instrucciones_y_Rubrica.docx`
(Unidad III · Aprendizaje por refuerzo profundo).

> **Actualización 10 dic:** se canceló la evaluación presencial. El profesor revisará solo lo
> entregado. Consecuencia: el notebook se entrega **ejecutado con todas sus salidas** y la
> "demostración" (entrenamiento breve + carga de pesos + agente en acción) debe quedar
> visible dentro del propio notebook (salidas, gráficas, fotogramas y video).

## Resumen en 10 líneas

1. **Qué**: implementar, entrenar, evaluar y demostrar un agente DRL en un entorno de Gymnasium.
2. **Restricción**: no se permiten FrozenLake ni CartPole.
3. **Se permite**: reutilizar el código de clase. No se exige TensorFlow (PyTorch está bien),
   ni entorno propio, ni implementar desde cero.
4. **Entregable**: **UN** notebook `.ipynb` por equipo (Colab o Jupyter) + pesos entrenados
   accesibles. Sin reporte aparte, sin PPT, sin video.
5. **Fecha**: a más tardar **lunes 14 de diciembre, 18:00** (medio y calendario de defensas pendientes).
6. **Peso**: 30 % del curso.
7. **Defensa presencial**: mostrar un tramo breve de entrenamiento real, cargar los pesos y
   demostrar el agente **sin reentrenar**, y responder preguntas **individuales**.
8. **No** hay exposición formal: el notebook es la documentación.
9. Resultados **reales**; prohibido inventar. Si algo falla, documentarlo honestamente.
10. Un resultado modesto pero correcto y bien analizado puede sacar buena nota.

## Estructura obligatoria del notebook → criterio que evalúa

| Sección | Contenido mínimo | Criterio |
|---|---|---|
| 0. Instalación | Bibliotecas y pasos (celda `pip install`) | C6 |
| 1. Importaciones y configuración | Entorno, hiperparámetros, **semillas**, modos: **breve / completo / recuperación** | C2, C6 |
| 2. Problema y modelado | Problema, objetivo, por qué DRL, agente, **PEAS**, **MDP** completo (S, A, R, P, ρ₀, γ, terminación, truncamiento), observabilidad, **criterio de éxito** | **C1 (20)** |
| 3. Metodología e implementación | Algoritmo, arquitectura y dimensiones, hiperparámetros justificados. Para DQN: red online y objetivo, ε-greedy, replay buffer, objetivo TD, pérdida, optimizador, actualización, ciclo | C2 (10), **C3 (20)** |
| 4. Entrenamiento y evaluación | Config registrada, retornos, curvas, **evaluación separada sin actualizar parámetros**, métricas, baseline, retorno vs pérdida | C4 (15) |
| 5. Resultados e interpretación | Gráficas/tablas reales, comportamiento, logro del objetivo, limitaciones | C5 (15) |
| 6. Persistencia y demostración | Guardar pesos → reconstruir modelo → cargar → ejecutar sin reentrenar. Entrenamiento breve que **no sobrescriba** el modelo completo | **C6 (20)** |
| 7. Conclusiones | Síntesis, dificultades, limitaciones, mejoras | C5 |

## Inconsistencias en la rúbrica (conviene preguntarle al profesor)

| Criterio | Dice | Problema |
|---|---|---|
| C1 (20 pts) | Satisfactorio = **25** | Mayor que Excelente (20). Probablemente es **15** (75 %). |
| C5 (15 pts) | Excelente = **10**, Satisfactorio 7.5, Parcial 5 | No coincide con 15 pts. |
| C6 (20 pts) | Excelente = **10**, Satisfactorio 7.5, Parcial 5 | No coincide con 20 pts. |
| C7 | "Cada integrante obtiene su propio C7" | No está definido ni su puntaje; casi seguro son las **preguntas individuales** de la defensa. |
| Q-table | La sección 3 explica cómo documentar una Q-table | Pero C3 exige "actualización neuronal" → **usar red neuronal** para no arriesgar C3. |

Suma nominal C1–C6 = 20 + 10 + 20 + 15 + 15 + 20 = **100**. Lo que más pesa: **modelado (C1),
implementación (C3) y reproducibilidad/demostración (C6)**.

## Lo que hay que hacer (checklist accionable)

### Notebook
- [ ] Sección 0: celda de instalación que funcione en Colab y local.
- [ ] Sección 1: semillas fijas, `MODO = "breve" | "completo" | "recuperacion"`, rutas de pesos distintas por modo.
- [ ] Sección 2: PEAS en tabla + MDP en tabla, sacados de la documentación oficial del entorno.
- [ ] Sección 2: criterio de éxito explícito (p. ej. LunarLander: media ≥ 200 en 100 episodios).
- [ ] Sección 3: diagrama/tabla de la red (entradas, capas, salidas), tabla de hiperparámetros **con justificación**.
- [ ] Sección 3: código de DQN con red online + objetivo, buffer, ε-greedy, objetivo TD, Huber, Adam.
- [ ] Sección 4: registrar retorno por episodio, pérdida, ε; curva con media móvil.
- [ ] Sección 4: función `evaluar(politica, n_episodios, semillas)` con `torch.no_grad()` y ε = 0.
- [ ] Sección 4: baseline aleatorio (y heurístico si existe) evaluado con el mismo protocolo.
- [ ] Sección 5: tabla comparativa (agente vs aleatorio vs heurística): media ± std, mín, máx, tasa de éxito.
- [ ] Sección 5: interpretar variabilidad y límites; **no** usar la pérdida como prueba de éxito.
- [ ] Sección 6: `torch.save(state_dict)` + config; reconstruir red y `load_state_dict`; evaluar y renderizar sin entrenar.
- [ ] Sección 6: entrenamiento breve (p. ej. 20–50 episodios) que guarde en **otra** ruta y muestre la pérdida/pesos cambiando.
- [ ] Sección 7: conclusiones conectadas a los números reales.

### Entrega (sin defensa presencial)
- [ ] Pesos en `models/` del repo (son pequeños, < 1 MB) y/o en Drive con enlace público.
- [ ] Probar el notebook de cero en **Colab** (o en un entorno limpio) antes de entregar.
- [ ] Dejar en el notebook la evidencia del entrenamiento breve, la carga de pesos y la demo (fotogramas + video).
- [ ] Entregar el notebook **ejecutado** (con salidas) y revisar que se lea bien sin explicación oral.
- [ ] Preguntar al profesor por las inconsistencias de la rúbrica y el medio de entrega.

## Calendario sugerido (hoy: miércoles 9 de diciembre)

| Día | Meta |
|---|---|
| Mié 9 | Entender DRL, elegir entorno, entorno de desarrollo y repo listos ✅ |
| Jue 10 | DQN implementado; entrenamiento breve funcionando; secciones 0–2 redactadas |
| Vie 11 | Entrenamiento completo + evaluación + baselines; guardar pesos |
| Sáb 12 | Gráficas, tabla de resultados, secciones 3–5 redactadas |
| Dom 13 | Sección 6 (recuperación) probada en Colab limpio; conclusiones; revisión final del notebook ejecutado |
| Lun 14 | Margen; entrega antes de las 18:00 |
