# 0008. Entrenar una vez y juzgar lo guardado

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/runs.py`, `src/graphsentinel/evaluation/`, `experiments/`, `results/`

## Contexto

Habrá unos veinte experimentos y varios comparten modelos: la tabla de las redes, la de los retrasos y la de la calibración parten del mismo entrenamiento. Repetirlo cuesta horas y, peor, da pie a comparar dos cosas que no son la misma. Las métricas, en cambio, cambian a menudo mientras se piensa, y cambiar una no debería obligar a entrenar.

Además, es fácil engañarse sin querer. Basta con mirar la prueba dos veces, con elegir la métrica después de ver el resultado o con llamar mejora a lo que es ruido.

## Decisión

![De una pregunta escrita a una tabla](../diagramas/experimentos.svg)

**Un experimento es un archivo TOML.** Dice qué variantes se prueban, una a una, y qué se pregunta de ellas, con su métrica y su sentido. El programa se niega a empezar si algo no puede hacerse: una espera que alcanza el momento en que se sabe la clase, un control que no vale para esos datos, dos ventanas de la prueba promediadas.

**Se trabaja en dos pasos.** El primero entrena, puntúa y guarda el detector y sus puntuaciones en `data/runs/<huella>/`, fuera de Git. El segundo juzga lo guardado y no entrena nada.

**La huella de una ejecución sale de lo que decide su resultado**: el detector con todos sus parámetros, los datos tal como se leen, la ventana, el retraso, la semilla y el código que aprende y puntúa, sin comentarios. No incluye el nombre del experimento, y por eso dos que piden lo mismo comparten la ejecución y uno cortado sigue donde estaba. Lo que hay guardado detrás de una clase desconocida tampoco entra: no puede decidir nada.

**La prueba se abre una vez.** `graphsentinel experiments lock` apunta en `experiments/lock.json` la huella de cada archivo de `experiments/final/`. El ejecutor no arranca si la huella no está, si el archivo o el candado tienen cambios sin guardar en Git o si ese archivo ya tiene respuesta. Si se compara con una variante de otro archivo, ese otro también tiene que estar en el candado. Si aparece un error después de abrirla, se añade otro archivo con el motivo y se publican los dos resultados.

**Las respuestas no las escribe nadie.** Las calcula una sola regla, que está en la [nota matemática](../matematicas/evaluacion.md). Las tablas de los documentos salen de `results/` con `graphsentinel report`, y el CI falla si alguna no coincide.

## Lo que cambió al programarlo

- **Los intervalos de IBM se calculan quitando cuentas por grupos**, 50 en total, y no con 2.000 remuestreos. Pide cuarenta veces menos medidas, y en la simulación acierta [lo que promete](../matematicas/evaluacion.md#cuánto-puede-variar-un-número).
- **La historia que falta es la misma con todas las semillas.** Si cada una perdiera operaciones distintas, no habría objetivos comunes que comparar.
- **Un corte usa las clases que se saben hoy**, no las que se sabían al puntuar. Sirve para ver dónde falla un modelo, y ninguno puede leerlo.
- **Los cortes se dan de la media de las semillas**, que es lo que se publica, y no de cada una. Con las dos cosas, los resultados no cabrían en Git.

## Consecuencias

- Cambiar una métrica o añadir una pregunta es volver a juzgar, sin entrenar nada.
- Cambiar una línea del código que aprende obliga a entrenar otra vez, aunque el resultado vaya a ser el mismo. Un módulo que se importa cuenta entero.
- Las versiones de las bibliotecas no están en la huella: al actualizar una no se repite todo. Cada registro lleva las suyas, y el resultado avisa si se mezclan.
- El candado evita descuidos, no trampas: quien borre un resultado puede abrir la prueba otra vez. Por eso los resultados van a Git, donde se ve.
- `data/runs/` crece y nadie lo limpia. Se puede borrar: lo que falte se vuelve a hacer.
- Otro equipo no puede volver a juzgar sin entrenar antes, porque las puntuaciones se quedan donde se hicieron. Hay datos que no se pueden repartir, y una puntuación por transacción es un dato más.

## Descartado

- **Una herramienta de seguimiento, como MLflow.** Guarda lo que se le dice, no lo que decide el resultado, y las tablas seguirían copiándose a mano.
- **Escribir los experimentos como programas.** Un programa puede probar cien cosas y contar una. En un archivo se ve todo lo que se pidió.
- **Rejillas de parámetros en el TOML.** Esconden cuántas pruebas se han hecho, y eso hay que saberlo para corregir las comparaciones.
