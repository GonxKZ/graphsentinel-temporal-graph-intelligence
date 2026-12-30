# 0007. Historia de uno y siete días, calculada una sola vez

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/graph/columns.py`, `history.py` y `cache.py`, `src/graphsentinel/detectors/_tabular.py`

## Contexto

Lo que delata una operación de blanqueo casi nunca está en ella, sino en lo que venían haciendo sus dos cuentas. Los modelos de tabla lo leen en columnas: cuántas operaciones, cuánto dinero y con cuántas cuentas distintas, en cada sentido y en una ventana de tiempo.

Quedaban tres cosas por decidir: qué ventanas, qué operaciones se usan para aprender y cómo no repetir un cálculo que, con millones de operaciones, cuesta minutos y lo piden todos los modelos, con todas las semillas.

Las ventanas se eligieron con medidas hechas al planificar, el 28 de diciembre, sobre los días 2 a 8 de IBM HI-Small: aprender de los días 2 a 6, puntuar el 7 y el 8, cinco semillas. La AP es la precisión media: vale 1 si todo el blanqueo queda arriba, y lo mismo que la proporción de blanqueo, 0,0011, si se ordena al azar.

| Qué ve XGBoost | Columnas | AP |
|---|---|---|
| **Ventanas de 1 y 7 días** | 39 | 0,537 ± 0,010 |
| Ventanas de 1 hora, 1 y 7 días | 52 | 0,541 ± 0,010 |
| Ventanas de 1 y 3 días | 39 | 0,505 ± 0,009 |
| Ventana de 1 día | 26 | 0,412 ± 0,013 |
| Contadores desde el primer día y ventana de 24 horas | 38 | 0,522 ± 0,041 |
| Solo la operación | 5 | 0,061 ± 0,000 |

Las dos últimas filas salen de otra tanda, con otros guiones, así que solo se comparan con las demás a grandes rasgos. Ninguno de esos guiones está en este repositorio: sirvieron para decidir, y no son resultados del proyecto.

## Decisión

1. **Ventanas de uno y siete días.** Son el valor por defecto de `windows`, y un experimento puede pedir otras.
2. **Ni la fecha, ni el día de la semana, ni la hora.** En otra tanda, con la mitad de filas para aprender, añadir la hora no mejoró la AP (0,486 ± 0,065 frente a 0,509 ± 0,042), y añadir además el día de la semana la bajó a 0,341 ± 0,037: los dos días que se puntuaban no habían salido al aprender. A la fecha le pasa siempre.
3. **Se sortea antes de calcular.** Se aprende con todo el blanqueo conocido y con una parte de lo demás, `licit_fraction`, y el logit se corrige. El sorteo es siempre el mismo.
4. **Cada tabla se guarda en disco con el nombre de su huella** (`cached_history`). La huella resume los sucesos, las operaciones pedidas, las ventanas, los cortes y el código que calcula las columnas. Las clases no entran, porque no cambian ningún número.

Con eso, todos los modelos, todas las semillas y todos los retrasos de las clases leen la misma tabla. La corrección del logit y lo que el sorteo no mide están en [la nota sobre lo que cada decisión puede ver](../matematicas/grafo-temporal.md#aprender-con-una-parte-de-lo-que-no-es-blanqueo).

## Consecuencias

- **La ventana de siete días nunca se ve llena al aprender.** Con diez días de datos no hay forma de evitarlo: los primeros días tienen menos historia que los que se puntúan.
- La dispersión entre semillas no incluye la del sorteo.
- Las operaciones de blanqueo que quedan fuera del sorteo forman una segunda tabla, pequeña, que sí cambia cuando cambia lo que se conocía.
- Cambiar `columns.py` o `history.py` deja sin uso todas las tablas anteriores, también si solo cambia un comentario. Se prefiere calcular de más a leer una tabla vieja.
- `$GRAPHSENTINEL_DATA/cache/` crece y nadie la limpia: cada millón de filas con las 39 columnas ocupa 156 MB. Se puede borrar entera en cualquier momento.
- Un registro con menos de 200.000 sucesos no se guarda: calcularlo cuesta menos que buscarlo.

## Descartado

- **Contadores desde el primer día.** Aciertan parecido, pero crecen cada día y se alejan de lo que el modelo vio al aprender.
- **Añadir la ventana de una hora.** Son 13 columnas más por una diferencia que no se distingue del ruido.
- **Un sorteo distinto para cada semilla.** Mediría también esa fuente de dispersión, a cambio de una tabla de minutos por cada semilla.
- **Calcular la tabla de todas las operaciones y sortear después.** Da los mismos números, y con un sorteo del 10 % obliga a calcular y guardar diez veces más filas.
