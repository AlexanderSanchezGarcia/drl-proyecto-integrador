# ¿Qué es el Aprendizaje Profundo por Refuerzo (DRL)?

Guía corta, orientada a lo que necesitas para **este proyecto** y para la **defensa oral**.

---

## 1. La idea en una frase

Un **agente** aprende a tomar **decisiones** probando cosas en un **entorno**, recibiendo
**recompensas** (premios o castigos), y ajustando su comportamiento para **maximizar la
recompensa acumulada a largo plazo**. Nadie le dice "la respuesta correcta"; solo le dicen
"qué tan bien te fue".

- **Aprendizaje por refuerzo (RL)**: el marco de agente + entorno + recompensa.
- **Profundo (Deep)**: usamos una **red neuronal** para representar lo que el agente sabe
  (por ejemplo, cuánto vale cada acción en cada situación), porque hay demasiados estados
  posibles para guardarlos en una tabla.

Comparación rápida:

| Tipo de aprendizaje | ¿Qué recibe? | Ejemplo |
|---|---|---|
| Supervisado | Ejemplos con la respuesta correcta | Foto → "gato" |
| No supervisado | Datos sin etiquetas | Agrupar clientes |
| **Por refuerzo** | Una recompensa después de actuar | Aterrizar una nave: +100 si aterriza, −100 si choca |

---

## 2. El ciclo agente–entorno

```
        acción a_t
  ┌────────────────────►┐
  │                     │
AGENTE               ENTORNO  (Gymnasium)
  │                     │
  └◄────────────────────┘
   observación s_{t+1}, recompensa r_{t+1}, terminated, truncated
```

En código (Gymnasium) se ve exactamente así:

```python
obs, info = env.reset(seed=42)
done = False
while not done:
    action = agente.elegir_accion(obs)              # política
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

- **terminated**: el episodio terminó por la lógica del problema (aterrizó, chocó, llegó a la meta).
- **truncated**: se cortó por límite de tiempo (p. ej. 1000 pasos). **No es un final "real"**,
  y esto importa al calcular el objetivo TD (ver §6). Es una pregunta típica de defensa.

---

## 3. Vocabulario que DEBES dominar

| Concepto | Qué es | Notación |
|---|---|---|
| Estado / observación | Lo que el agente "ve" del mundo | `s` |
| Acción | Lo que el agente puede hacer | `a` |
| Recompensa | Señal numérica inmediata | `r` |
| Política | Regla para elegir acciones: estado → acción | `π(a|s)` |
| Retorno | Suma de recompensas futuras descontadas | `G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + …` |
| Factor de descuento | Qué tanto importa el futuro (0 = solo lo inmediato, ~1 = largo plazo) | `γ` (típico 0.99) |
| Función de valor | Retorno esperado desde un estado | `V(s)` |
| Función Q (acción-valor) | Retorno esperado si en `s` haces `a` y luego sigues la política | `Q(s,a)` |
| Episodio | Una "partida" de reset a fin | — |
| Exploración vs explotación | Probar cosas nuevas vs usar lo que ya sabes | ε-greedy |

### MDP (Proceso de Decisión de Markov)
El modelo matemático del problema. El documento pide formularlo explícitamente:

- **S**: espacio de estados/observaciones
- **A**: espacio de acciones
- **P(s'|s,a)**: dinámica de transición (en Gymnasium normalmente no la conoces: descríbela
  cualitativamente, p. ej. "física de Box2D con gravedad y viento opcional")
- **R(s,a,s')**: función de recompensa
- **ρ₀**: distribución del estado inicial
- **γ**: descuento
- Condiciones de **terminación** y **truncamiento**

**Propiedad de Markov**: el futuro depende solo del estado actual, no del historial. Si la
observación no contiene todo el estado (p. ej. no ves la velocidad), el problema es
*parcialmente observable* — el documento pide reconocerlo si ocurre.

### PEAS (de la materia de agentes inteligentes)
- **P**erformance (medida de desempeño): retorno por episodio, tasa de éxito…
- **E**nvironment (entorno): el simulador de Gymnasium
- **A**ctuators (actuadores): las acciones discretas/continuas
- **S**ensors (sensores): el vector de observación

---

## 4. De Q-learning (tabla) a DQN (red neuronal)

### Q-learning con tabla
Guardas un número `Q[s, a]` por cada par estado-acción y lo actualizas así (ecuación de Bellman):

```
Q(s,a) ← Q(s,a) + α · [ r + γ · max_a' Q(s',a')  −  Q(s,a) ]
                        └──── objetivo TD ────┘
                        └────────── error TD ──────────────┘
```

Funciona con pocos estados discretos (FrozenLake: 16 estados). **No funciona** si el estado
es continuo (posición 0.1342, velocidad −0.53…): habría infinitas filas.

### DQN (Deep Q-Network)
Reemplazas la tabla por una red neuronal `Q_θ(s)` que recibe el estado y devuelve **un valor Q
por cada acción**:

```
estado (8 números) ──► [Lineal 8→128] ─ReLU─ [128→128] ─ReLU─ [128→4] ──► Q(s, a₀..a₃)
```

Los 5 componentes que el documento pide explicar (y que te van a preguntar):

1. **Red online `Q_θ`**: la que se entrena y se usa para actuar.
2. **Red objetivo `Q_θ⁻`**: copia "congelada" que se actualiza cada N pasos (o suavemente con
   τ). Estabiliza el objetivo; sin ella el objetivo se mueve en cada paso y el aprendizaje
   diverge.
3. **Selección de acciones ε-greedy**: con probabilidad ε, acción aleatoria (explorar); si no,
   `argmax_a Q_θ(s,a)` (explotar). ε decae, p. ej. de 1.0 a 0.05.
4. **Replay buffer**: memoria de transiciones `(s, a, r, s', done)`. Se entrena con mini-batches
   **aleatorios** del buffer → rompe la correlación entre pasos consecutivos y reutiliza datos.
5. **Objetivo TD y pérdida**:
   ```
   y = r + γ · (1 − terminated) · max_a' Q_θ⁻(s', a')
   pérdida = Huber( Q_θ(s,a) , y )        # o MSE
   ```
   Se minimiza con **Adam** (`optimizer.zero_grad(); loss.backward(); optimizer.step()`).

Nota: se multiplica por `(1 − terminated)`, **no** por `(1 − truncated)`. Si se truncó por
tiempo, el estado siguiente sí tiene futuro, así que se debe seguir haciendo bootstrap.

### Ciclo de entrenamiento de DQN (pseudocódigo)
```
inicializar Q_θ, Q_θ⁻ ← Q_θ, buffer vacío
para cada episodio:
    s ← env.reset()
    repetir hasta terminated o truncated:
        a ← ε-greedy(Q_θ, s)
        s', r, term, trunc ← env.step(a)
        buffer.guardar(s, a, r, s', term)
        si buffer tiene suficientes datos:
            batch ← buffer.muestrear(64)
            y ← r + γ(1−term) max Q_θ⁻(s')
            pérdida ← Huber(Q_θ(s,a), y)
            paso de gradiente sobre θ
        cada C pasos: θ⁻ ← θ
        s ← s'
    decaer ε
```

---

## 5. Entrenamiento ≠ Evaluación (crítico para la rúbrica C4)

- **Entrenamiento**: ε > 0, la red se actualiza, las recompensas son ruidosas.
- **Evaluación**: `ε = 0` (política greedy), **sin** `loss.backward()`, con `torch.no_grad()`,
  N episodios (p. ej. 100) con semillas distintas. Reportas media ± desviación estándar,
  tasa de éxito, mín/máx.
- **La pérdida NO es la métrica de éxito.** En RL la pérdida puede subir mientras el agente
  mejora (porque los valores Q crecen y el objetivo cambia). La métrica real es el **retorno**.
  El documento lo dice explícitamente: "no asumir que una pérdida menor garantiza mejor desempeño".
- **Referencia (baseline)**: comparar contra una política aleatoria (y, si existe, una
  heurística). Si tu agente no supera al aleatorio, no aprendió.

---

## 6. ¿Qué necesitas aprender? (ruta en orden)

Prioridad alta = imprescindible para entregar y defender.

| # | Tema | Prioridad | Tiempo aprox. |
|---|---|---|---|
| 1 | Ciclo agente-entorno y API de Gymnasium (`reset`, `step`, `terminated/truncated`, espacios) | Alta | 1 h |
| 2 | MDP, retorno, γ, política, V y Q, ecuación de Bellman | Alta | 2 h |
| 3 | Q-learning tabular (para entender de dónde viene DQN) | Alta | 1 h |
| 4 | PyTorch básico: tensores, `nn.Module`, `nn.Linear`, optimizador, `loss.backward()` | Alta | 2 h |
| 5 | DQN: replay buffer, red objetivo, ε-greedy, objetivo TD, Huber | Alta | 3 h |
| 6 | Protocolo de evaluación, curvas de aprendizaje con media móvil, semillas | Alta | 1 h |
| 7 | Guardar/cargar pesos (`torch.save(state_dict)`, `load_state_dict`) | Alta | 30 min |
| 8 | Double DQN (mejora pequeña de 1 línea, buena para "mejoras posibles") | Media | 1 h |
| 9 | Métodos de política (REINFORCE, PPO) y continuos (SAC) — solo como contexto | Baja | — |

### Recursos recomendados
- **Gymnasium – Basic Usage**: https://gymnasium.farama.org/introduction/basic_usage/
- **Página del entorno elegido** (p. ej. LunarLander): https://gymnasium.farama.org/environments/box2d/lunar_lander/
  — de aquí sale casi todo tu MDP (observaciones, acciones, recompensa, finales).
- **Tutorial oficial de DQN en PyTorch**: https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
- **CleanRL `dqn.py`** (DQN en un solo archivo, muy legible): https://github.com/vwxyzjn/cleanrl
- **OpenAI Spinning Up – Intro to RL** (teoría clara): https://spinningup.openai.com/en/latest/spinningup/rl_intro.html
- **Sutton & Barto, *Reinforcement Learning: An Introduction*** (cap. 3 MDP, cap. 6 TD/Q-learning) — libro de referencia, gratis en línea.
- Paper original: Mnih et al. (2015), *Human-level control through deep reinforcement learning*, Nature.

---

## 7. Preguntas probables en la defensa individual (C7)

Practícalas en voz alta; cada integrante debe poder responderlas.

1. ¿Por qué usar DRL y no una Q-table en este entorno?
2. ¿Qué representa cada número de la observación? ¿Qué hace cada acción?
3. ¿Cómo está definida la recompensa? ¿Cuándo termina y cuándo se trunca un episodio?
4. ¿Para qué sirve la red objetivo? ¿Qué pasaría sin ella?
5. ¿Para qué sirve el replay buffer?
6. ¿Cómo decae ε y por qué? ¿Qué ε usan en evaluación?
7. Escribe el objetivo TD. ¿Por qué se multiplica por `(1 − terminated)`?
8. ¿Por qué la pérdida no indica directamente si el agente es bueno?
9. ¿Qué significa γ = 0.99? ¿Qué pasaría con γ = 0.5?
10. ¿Cuántas entradas y salidas tiene la red y por qué?
11. ¿Qué tan variable fue el desempeño? ¿Qué limitaciones tiene su agente?
12. ¿Qué cambiarían para mejorarlo? (Double DQN, más pasos, ajuste de lr, Dueling, PER…)
13. Señala en el código dónde se actualizan los parámetros de la red.
