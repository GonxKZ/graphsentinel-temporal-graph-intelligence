# GraphSentinel

[![CI](https://github.com/GonxKZ/graphsentinel-temporal-graph-intelligence/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GonxKZ/graphsentinel-temporal-graph-intelligence/actions/workflows/ci.yml)

GraphSentinel puntúa operaciones entre cuentas según van llegando. De cada una dice qué probabilidad tiene de ser blanqueo de dinero, qué operaciones anteriores pesaron en esa cifra y qué riesgo arrastran las dos cuentas. La decisión es de una persona: el programa no bloquea nada ni acusa a nadie.

Un detector de fraude puede parecer muy bueno porque mira, sin que nadie se dé cuenta, lo que pasó después. Aquí cada operación se puntúa solo con sus propios datos y con lo que ocurrió en minutos estrictamente anteriores. Las pruebas cambian todo lo posterior y exigen que la puntuación no se mueva.

## Qué funciona hoy y qué falta

El proyecto está empezando. Funciona el recorrido completo con datos sintéticos, es decir, inventados por el propio programa: aprende, calibra, publica un modelo, lo abre, puntúa, explica una alerta y calcula el riesgo de las cuentas. **Todavía no hay ningún resultado con datos públicos**, y nada de lo que enseña la demostración dice cómo funcionaría en un banco.

| Pieza | Hoy | Falta |
|---|---|---|
| Datos | Operaciones y transacciones sintéticas | [Elliptic](https://arxiv.org/abs/1908.02591) e [IBM AMLworld](https://arxiv.org/abs/2306.16424) |
| Modelos | Árboles de decisión con XGBoost, para los dos tipos de datos | Otros modelos sencillos, redes de grafos y redes con memoria |
| Evaluación | Experimentos escritos en archivos, con sus métricas, costes, intervalos y comparaciones entre modelos | Hacerlos con datos públicos |
| Explicaciones | Quitar cada operación anterior y volver a puntuar | Comprobar cuánto se puede fiar uno de ellas |
| Riesgo | De una cuenta, de una pareja y de un grupo | Ajustarlo con datos públicos |
| Uso | Órdenes de terminal | Servicio HTTP que guarda el historial, páginas de revisión y vigilancia de los cambios |

## Probarlo

Hace falta un equipo de 64 bits con procesador Intel o AMD. Con Docker y su Compose no hay que instalar nada más:

```bash
git clone https://github.com/GonxKZ/graphsentinel-temporal-graph-intelligence.git
cd graphsentinel-temporal-graph-intelligence
docker compose run --rm demo
```

Sin Docker hacen falta Linux, `make` y [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12.16 o posterior, que descarga por su cuenta Python 3.12 y las bibliotecas. En total ocupan unos 2 GB. En otros sistemas no se ha probado.

```bash
make setup
make demo
```

La demostración no usa la red ni la tarjeta gráfica, y escribe esto:

```text
20,310 synthetic operations of 2,000 accounts, from 2023-11-14 00:00 to 2023-11-23 23:59 UTC.
Learnt from those until 2023-11-20, once with each of 3 seeds.
Released as synthetic-1 and opened again: its 6 files match.
Scored the other 6,153 with what each one could see on arrival: 133 alerts.

The strongest alert
  2023-11-22 19:08  account 1576 pays 517.18 USD to account 1931  (operation 17946)
  probability 0.788, between 0.683 and 0.830 depending on the seed
  0.012 without the history of its accounts
  0.091 is enough for an alert

The earlier operations that weighed most, out of 10, and what each one adds
  +0.762  2023-11-22 16:40  account 1576 pays 0.02 USD to account 469  (operation 17716)
  +0.136  2023-11-22 16:23  account 1427 pays 181.16 USD to account 1576  (operation 17682)
  +0.032  2023-11-22 17:56  account 59 pays 129.72 USD to account 1931  (operation 17840)
  Without operation 17716 there would be no alert.

The columns that weighed most, as the model reads them, and what each one adds to the logit
  +3.245  payer_sent_last_usd = 0.0198
  +0.898  payer_sent_minutes_since_last = 148
  +0.373  payee_sent_usd_10080m = 0

Risk of its accounts  before it                 after it                  scored operations
  account 1576        0.010 (0.000 to 0.364)    0.108 (0.004 to 0.453)    3
  account 1931        0.008 (0.000 to 0.404)    0.119 (0.004 to 0.496)    2
  both together       0.017                     0.214                     earlier payments between them: 0
  its group           risky operations: 1, accounts: 2, moved: 517.18 USD, expected laundering: 0.8

The data are synthetic, so the truth is known: this operation was laundering.
53 of the 133 alerts were, and 93 of the 6,153 operations.
```

De arriba abajo:

- **La probabilidad** sale de promediar tres modelos iguales que aprendieron con distinto azar, y el intervalo va del que menos dice al que más. Se corrige con lo que un modelo anterior dijo de un día que no había visto, para que se acerque a la proporción real; aquí esa corrección es tosca, porque [sale de muy pocos casos](docs/datos/sinteticos.md#cuánto-cambian-los-números-con-la-semilla).
- **El umbral**, 0,091, sale de suponer que dejar escapar un blanqueo cuesta lo mismo que diez revisiones inútiles.
- **Las operaciones que más pesaron** se encuentran quitándolas de una en una y volviendo a puntuar. Si basta con quitar unas pocas para que no haya alerta, también lo dice.
- **Las columnas** resumen el pasado de cada cuenta: cuánto envió, a cuántas otras, cuánto hace de la última vez. Lo que aporta cada una es su valor de Shapley, un reparto que, sumado a un punto de partida, da exactamente la puntuación del modelo antes de corregirla.
- **El riesgo de cada cuenta** promedia el de sus operaciones anteriores y da más peso a las recientes. Con dos o tres operaciones se sabe poco, y por eso el intervalo es tan ancho.

La operación que más pesa es un pago de 0,02 dólares. Lo pusimos ahí a propósito: es una [trampa](docs/datos/sinteticos.md#la-trampa) para descubrir a los modelos que miran al futuro. Esta ya había ocurrido, y por eso se puede usar.

## Comparar modelos

Un experimento es un archivo TOML que dice qué modelos se entrenan y qué se pregunta de ellos. En el repositorio hay dos pequeños, en [`experiments/smoke/`](experiments/smoke), que usan datos sintéticos y tardan menos de un minuto:

```bash
make experiments
```

El programa entrena cada modelo varias veces con distinto azar, lo prueba en una época posterior a la de su entrenamiento y responde a cada pregunta con sí, no o «no se distinguen», según una regla que está escrita [antes de mirar](docs/matematicas/evaluacion.md#cuándo-se-dice-que-uno-gana). Cada entrenamiento se guarda: si algo se corta, al repetir la orden sigue donde estaba.

Para hacer otro, copia uno de esos archivos en `experiments/<tema>/<nombre>.toml`, cámbialo y ejecuta `uv run --no-sync graphsentinel experiments run` con su ruta. La respuesta queda en `results/<tema>/<nombre>.json`, y `graphsentinel report` la lleva a los documentos.

## Otras órdenes

```bash
uv run --no-sync graphsentinel doctor  # qué hay instalado, qué equipo es este y qué falta
make check                             # formato, tipos, pruebas y tablas de los documentos
make security                          # secretos, código peligroso, avisos y licencias; necesita Docker
make integration                       # las pruebas de la imagen; necesita Docker
```

`uv run --no-sync graphsentinel demo --release CARPETA` guarda además el modelo publicado, y `make help` enumera el resto.

Los entrenamientos de los experimentos se guardan en la carpeta `data/`, donde irán también los datos, o en la que diga la variable `GRAPHSENTINEL_DATA`. Git ignora la primera.

## Cómo está hecho

![Módulos de GraphSentinel y qué módulo usa a cuál](docs/diagramas/modulos.svg)

El dibujo enseña el camino que recorre la demostración. Las flechas van del que usa al usado, y las discontinuas son módulos que se buscan por su nombre cuando alguien los pide: por eso servir un modelo de árboles no carga PyTorch, y añadir un modelo es añadir un archivo.

- `contracts/` tiene los tipos y los protocolos que comparten todos.
- `graph/` decide qué pasado ve cada operación. Tiene una versión corta que sirve de referencia y otra rápida, y las pruebas exigen que den lo mismo.
- `detectors/` aprende y puntúa. Todos los modelos pasan las mismas pruebas, también los que se añadan.
- `releases.py` publica un modelo con la huella de cada archivo, un número que cambia si cambia un solo byte, y se niega a abrirlo si alguna no coincide.
- `explain/` y `signals/` explican una puntuación y calculan los riesgos.
- `evaluation/` ejecuta los experimentos: entrena lo que falta, mide lo que ya está guardado y contesta.

Las decisiones están contadas en [docs/](docs/README.md).

## Límites

- Los datos sintéticos sirven para comprobar el programa, no para saber si detecta blanqueo de verdad.
- Las dos cuentas de una operación pueden no tener pasado. Entonces hay muy poco en que basarse, y la respuesta lo avisa.
- Una explicación cuenta qué movió la puntuación del modelo. No demuestra que esa operación tenga nada malo.
- La huella de un modelo publicado dice que nadie lo ha cambiado por el camino, no quién lo hizo. Abre solo los que vengan de alguien de confianza.
- Ni el programa ni sus bibliotecas informan de su uso. Lo comprobamos siguiendo sus llamadas al sistema: `demo` y `doctor` no abren ninguna conexión, y la imagen se prueba sin red.

## Licencia

El código es [MIT](LICENSE). Los conjuntos de datos públicos tienen sus propias condiciones, y ninguno está en este repositorio.
