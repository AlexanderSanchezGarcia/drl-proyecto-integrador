# Trabajo futuro: aprendizaje por refuerzo cuántico (QRL)

> **Estado:** idea pendiente, anotada el 9 dic 2026 y archivada el 18 dic 2026, al cerrar el proyecto.
> No forma parte de la entrega de la materia. Este documento existe para poder retomarla.

## La pregunta de investigación

Une los dos proyectos cuánticos anteriores (TT 2026-B039 y QVKE) con el DQN de este repo:

> ¿Un agente DQN cuyo "cerebro" es un **circuito cuántico variacional** (VQC), entrenado con
> **enjambre (PSO)**, alcanza el desempeño del mismo agente entrenado con **parameter-shift**,
> usando menos evaluaciones de circuito? ¿Y la **concentración** limita al agente igual que
> limitó al kernel cuántico en el TT?

## Por qué tiene sentido (conexión con lo ya hecho)

| Hallazgo previo | Qué anticipa en un DQN cuántico |
|---|---|
| **TT:** el kernel cuántico se concentra (mediana ≈ 0.003 frente a 0.61 del RBF). | **Barren plateaus:** los gradientes y valores del VQC se concentran y el agente deja de aprender. Es el principal riesgo. |
| **TT:** la pérdida está en la lectura ⟨Zᵢ⟩, no en la codificación. | Los Q-values se leen como ⟨Z⟩ ∈ [−1, 1], pero los retornos llegan a cientos. Hace falta escalar la salida (pesos de escala entrenables o una capa clásica). |
| **TT:** el techo fue el costo del gradiente (parameter-shift), no los qubits. | Un DQN hace cientos de miles de actualizaciones: parameter-shift (2 circuitos por parámetro por paso) es aún más caro que en supervisado. |
| **QVKE:** PSO llegó al objetivo con 1.9–5.2× menos evaluaciones de circuito que parameter-shift (Iris). | Entrenar sin gradientes es una línea real (Evolution Strategies en RL clásico; métodos evolutivos para VQC). |
| **TT:** ventaja solo con etiquetas construidas. | Igual que en QRL: la ventaja demostrada es en entornos construidos a propósito, no en entornos "naturales". |

## Experimento mínimo propuesto

- **Entorno:** `Acrobot-v1` (6 observaciones, 3 acciones → pocos qubits). LunarLander (8 obs, 4 acciones) como segunda etapa.
- **Tres agentes, mismo ciclo DQN** (replay buffer, red objetivo, objetivo TD con `(1 − terminated)`, evaluación separada con semillas nunca vistas), reutilizando el código de `notebooks/proyecto_integrador.ipynb`:
  1. DQN clásico (MLP), referencia;
  2. VQC-DQN entrenado con parameter-shift;
  3. VQC-DQN entrenado con PSO.
- **Métricas:** retorno de evaluación (media ± std, tasa de éxito), **evaluaciones de circuito** hasta alcanzar un umbral, número de parámetros, y concentración/varianza del gradiente a lo largo del entrenamiento.
- **Herramientas:** el simulador en C de QVKE (`~/Projects/QVKE`) o Qiskit + `TorchConnector` de Qiskit Machine Learning (convierte una QNN en módulo de PyTorch).
- **Arquitectura del circuito:** codificación por ángulos con *data re-uploading*, capas variacionales, una medición ⟨Z⟩ por acción con pesos de escala a la salida.

## Riesgos conocidos

- Simulado es **mucho más lento** que una MLP; empezar con pocos pasos y pocos qubits.
- El objetivo TD se mueve (depende de la propia red): más inestable que el supervisado del TT.
- No esperar ventaja cuántica en Acrobot; el valor está en la comparación de **costo de entrenamiento** y en medir la concentración.

## Referencias de partida

- Skolik, Jerbi & Dunjko (2022). *Quantum agents in the Gym: a variational quantum algorithm for deep Q-learning*. Quantum.
- Jerbi et al. (2021). *Parametrized quantum policies for reinforcement learning*. NeurIPS.
- Chen et al. (2020). *Variational quantum circuits for deep reinforcement learning*. IEEE Access.
- Salimans et al. (2017). *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*. OpenAI.
- Dunjko, Taylor & Briegel (2016). *Quantum-enhanced machine learning*. Physical Review Letters.
