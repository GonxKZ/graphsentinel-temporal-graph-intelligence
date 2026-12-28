# Datos sintéticos

Ficha de los dos conjuntos que genera `src/graphsentinel/data/synthetic.py`: operaciones entre cuentas (`synthetic_events`) y transacciones que gastan de otras (`synthetic_transactions`). Los usan las pruebas, el CI y `graphsentinel demo`. No se descarga nada: se crean en memoria y salen siempre iguales, porque la semilla (el número del que parte el generador de azar) está fijada en el código.

## Para qué sirven y para qué no

Sirven para comprobar que el programa hace lo que dice: que ninguna puntuación mira al futuro, que un modelo publicado puntúa igual que el que se entrenó y que una alerta se puede explicar entera.

No sirven para saber si un modelo detecta blanqueo de dinero. Las cuentas, los importes y las horas salen de distribuciones inventadas que nadie ha ajustado a un banco, así que una cifra obtenida aquí no se puede comparar con la de ningún otro trabajo.

## Operaciones entre cuentas

Dos mil cuentas operan durante diez días.

| Qué | Cuánto |
|---|---|
| Operaciones | 20.310 |
| De blanqueo | 155, en 32 esquemas |
| Pagos trampa | 155 |
| Con clase conocida | 13.451 (66,2 %) |
| De blanqueo, entre las conocidas | 114 |
| Comparten minuto con otra | 15.491 |
| De una cuenta consigo misma | 2.035 |

- **Lo corriente.** Son 20.000 operaciones repartidas al azar por los diez días. La cuarta parte más activa de las cuentas hace algo más de la mitad, y una de cada cinco aparece ya empezado el periodo. La mitad de los importes no pasa de 146 dólares y el mayor supera los 40.000. Hay tres monedas con cambio fijo y cuatro formas de pago.
- **El blanqueo.** Cada esquema tiene de cuatro a seis cuentas que no participan en ningún otro. Se pagan unas a otras, con entre 1 y 199 minutos de un pago al siguiente, de seis formas: una cuenta reparte a cinco (`fan_out`), cinco pagan a una (`fan_in`), el dinero da la vuelta (`cycle`), se junta y se reparte (`gather_scatter`), se reparte y se junta (`scatter_gather`) o pasa de mano en mano (`chain`). Se intentan 42 esquemas y se descartan los que no caben en los diez días.
- **Las clases.** De tres de cada diez cuentas no se sabe si lo que pagan es blanqueo. Esas operaciones quedan como desconocidas, nunca como lícitas.
- **El orden.** Dentro de un minuto es al azar, para que la posición de una operación no diga nada de ella.

### La trampa

Entre 1 y 30 minutos después de cada operación de blanqueo, la cuenta que ha cobrado paga a otra la unidad más pequeña de su moneda, entre 0,01 y 0,04 dólares. Un modelo que mire al futuro encuentra ese pago y acierta casi siempre. Uno que solo vea lo anterior no puede usarlo: cuando llega la operación, el pago todavía no existe.

La precisión media (AP) mide si el blanqueo queda arriba al ordenar las operaciones por su puntuación. Vale 1 si queda todo arriba y, si se ordena al azar, más o menos la proporción de blanqueo. `tests/integration/test_walkthrough.py` exige que, puntuando a la llegada, la AP pase del triple de esa proporción y no llegue a 0,7, y que un modelo al que se deja mirar una hora hacia delante pase de 0,9.

El pago trampa de un paso anterior del mismo esquema sí se ve, porque ya ha ocurrido, y el modelo lo aprovecha. Por eso es la razón que más pesa en la alerta de la demostración.

### Cuánto cambian los números con la semilla

La demostración aprende de 46 operaciones de blanqueo conocidas y se calibra con 16. Son muy pocas, y con otra semilla sale otra cosa:

| Semilla | AP a la llegada | AP mirando una hora hacia delante | Suma de las probabilidades | Blanqueo que hubo |
|---|---|---|---|---|
| **9, la del proyecto** | 0,544 | 0,986 | 99 | 93 |
| 1 | 0,317 | 0,975 | 17 | 111 |
| 2 | 0,506 | 0,993 | 139 | 87 |
| 3 | 0,313 | 0,923 | 72 | 121 |
| 4 | 0,204 | 0,931 | 70 | 77 |
| 5 | 0,555 | 0,976 | 125 | 98 |
| 6 | 0,273 | 0,958 | 165 | 93 |

Entre el 1,3 y el 2,2 % de las operaciones puntuadas con clase conocida son de blanqueo, según la semilla. Si las probabilidades fueran exactas, las dos últimas columnas se parecerían; con la semilla 9 se parecen, y con la 1 no. La 9 no se eligió por eso: es la primera que deja al menos diez operaciones de blanqueo conocidas en cada ventana.

La tabla se midió el 28 de diciembre de 2026 con la versión 0.1.0. Salvo la tercera columna, que sale del modelo que mira hacia delante de `tests/integration/test_walkthrough.py`, se repite así:

```python
import numpy as np
from sklearn.metrics import average_precision_score

from graphsentinel.data.synthetic import synthetic_events
from graphsentinel.walkthrough import PERIOD, learn, score

for seed in (9, 1, 2, 3, 4, 5, 6):
    data = synthetic_events(seed)
    lesson, days = learn(data.log), data.log.between(PERIOD.score_start, PERIOD.score_end)
    known, illicit = data.log.labels.select(days)
    precision = average_precision_score(illicit, lesson.logits(data.log, known))
    laundering = np.isin(days, data.truth.attempts.event).sum()
    print(seed, precision, score(lesson, data.log).probability.sum(), laundering)
```

### Ventanas

El primer día solo aporta historia. Las dos últimas columnas cuentan las operaciones de blanqueo conocidas.

| Ventana | Aprende de los días | Puntúa los días | Blanqueo al aprender | Blanqueo al puntuar |
|---|---|---|---|---|
| Validación 1 | 2 a 5 | 6 | 19 | 11 |
| Validación 2 | 2 a 6 | 7 | 30 | 16 |
| Prueba | 2 a 7 | 8 a 10 | 46 | 68 |

La demostración calibra con lo que el modelo de «Validación 2» dijo del día 7, que no había visto, y puntúa los días de «Prueba».

## Transacciones que gastan de otras

Son doce pasos de 150 transacciones. Los pasos no se tocan entre sí.

| Qué | Cuánto |
|---|---|
| Transacciones | 1.800 |
| Aristas | 2.637 |
| Con clase conocida entre ellas | 712 (39,6 %) |
| Ilícitas, entre las conocidas | 124 |

Cada transacción gasta de hasta tres anteriores de su paso. Una de cada veinte nace ilícita, y la que gasta de una ilícita lo es también con probabilidad 0,6: así el grafo cuenta algo que las columnas no dicen. De las ocho columnas, la primera sube 1,5 en las ilícitas y las otras siete son ruido.

## Licencia

MIT, como el resto del repositorio. No contienen datos de nadie, así que se pueden publicar sus filas y los modelos que aprenden de ellas.
