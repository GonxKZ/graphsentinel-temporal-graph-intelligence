# 0009. Un SQLite que solo crece

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/store/`, `src/graphsentinel/service/analysis.py`

## Contexto

Quien revisa un caso lo abre horas o meses después de que se puntuara, y para juzgarlo necesita ver lo mismo que vio el modelo. Mientras tanto llegan operaciones nuevas, y algunas con retraso: habían ocurrido antes que el caso y nadie lo sabía. Además, quien envía repite cuando no le llega la respuesta, y el proceso puede morir a media escritura.

Un solo proceso recibe, puntúa y guarda. Todo lo que el modelo pregunta al historial es sobre una cuenta o una pareja: sus últimas operaciones, y cuántas fueron y cuánto movieron en unos días.

## Decisión

Todo vive en un fichero SQLite que solo crece. Nadie modifica ni borra una operación, un análisis o una decisión: corregir es añadir otra fila.

- **Dos números dicen qué vio cada análisis.** `cut` es el minuto hasta el que miró, y `graph_seq`, la última operación que había llegado. El pasado visible es siempre `minute < cut AND seq <= graph_seq`, sin la propia operación. Con ellos se vuelve a leer lo mismo cuando haga falta, sin guardar copias.
- **Cada operación entra en una sola transacción**, con su análisis y su caso. Si el modelo falla, la operación se queda sin análisis y la respuesta es 503. Al reenviarla se puntúa con lo que se veía cuando llegó, y sale lo que habría salido entonces.
- **El primer análisis es siempre el de la llegada**, porque es el que cuenta en el riesgo de sus cuentas. Si alguien pide otro de una operación que no tiene ninguno, los dos se hacen en la misma transacción.
- **Dos disparadores por tabla**, que son reglas que la base ejecuta sola, rechazan `UPDATE` y `DELETE`. `REPLACE` borra sin avisarlos [salvo que la conexión tenga encendido `recursive_triggers`](https://www.sqlite.org/lang_conflict.html). Por eso, al abrir cada conexión se leen de vuelta sus ajustes, y si SQLite ha ignorado alguno el servicio no arranca.
- **Una conexión escribe y otras cuatro solo leen.** En modo WAL los cambios van primero a un diario aparte, y quien lee no espera a quien escribe.
- **Los importes son números enteros**, en la unidad más pequeña de su moneda. El fichero guarda al crearse los cambios con los que los pasa a centavos de dólar, y no se abre con un modelo que aprendió con otros.
- **Un historial solo entra en un fichero vacío**, y en el orden de su conjunto de datos. Ese orden decide qué va antes dentro de un minuto, y tiene que ser el mismo con el que se entrenó.
- **Cada decisión sella la anterior** con una huella SHA-256 de su contenido y de la huella previa. Cambiar una rompe la cadena desde ahí, y `graphsentinel store verify` lo ve.
- **No toca un fichero de otro programa.** Firma los suyos al crearlos con el número que SQLite reserva para eso (`application_id`), y lo mira antes de escribir nada.
- **No arranca con un SQLite que pueda estropear el fichero.** De la versión 3.7.0 a la 3.51.2 hay un [fallo raro del modo WAL](https://www.sqlite.org/wal.html#walresetbug) que puede corromperlo, con arreglo en la 3.51.3, la 3.50.7 y la 3.44.6. Debian 13 trae la 3.46.1, así que la imagen usa el Python de `uv`.

## Consecuencias

- Una operación equivocada no se puede anular, y los datos de una persona no se pueden borrar. El [manual](../operacion/servicio.md#lo-que-no-hace) cuenta la salida que vemos para cada caso; ninguna está hecha.
- El servicio es un solo proceso, en el equipo que tiene el disco: el modo WAL necesita memoria compartida y [no funciona sobre una unidad de red](https://www.sqlite.org/wal.html). No lo hemos probado con dos procesos sobre el mismo fichero.
- Mientras se puntúa una operación nadie más escribe, así que un modelo lento frena la entrada de todas.
- Los disparadores protegen de un error al programar, no de quien pueda abrir el fichero, que puede quitarlos. La cadena solo cubre las decisiones: `verify` no notaría un importe cambiado. Está en el [modelo de amenazas](../operacion/modelo-de-amenazas.md).
- El minuto es una columna corriente con una comprobación, y no una calculada por SQLite. Con una calculada, los dos índices no bastaban para responder y había que ir a la tabla por cada fila.

## Descartado

- **PostgreSQL.** Es otro proceso que instalar, copiar y actualizar para un solo escritor. Hará falta el día que haya más de una instancia, y entonces habrá que repetir las pruebas de concurrencia y de cortes.
- **Una base de grafos.** Todas las preguntas son sobre la vecindad inmediata de una cuenta, y las responden dos índices.
- **Guardar con cada análisis una copia de lo que vio.** Repite el historial muchas veces y no sirve para saber qué ha llegado después.
- **Tener el grafo en memoria.** Habría dos versiones de la verdad, y cada arranque tendría que reconstruir una a partir de la otra.
