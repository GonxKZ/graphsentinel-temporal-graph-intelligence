# 0006. El muestreador de vecinos es propio

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/graph/trees.py`, `tests/unit/graph/test_trees.py`, `tests/unit/graph/test_trees_pyg.py`

## Contexto

Una red que puntúa una operación lee unas pocas de las anteriores de sus dos cuentas, y de las cuentas con las que estas trataron. Hay que elegirlas porque una cuenta puede tener decenas de miles.

Quién entra en esa elección decide si el modelo hace trampa y si se puede servir:

- Una operación no puede ver las de su mismo minuto: los datos no dicen cuál fue antes.
- Todos los saltos miran hasta el instante de la operación que se puntúa, no hasta el de cada vecino.
- El servicio lee los vecinos de su base de datos. Tienen que ser los mismos que vio el modelo al aprender, también cuando el tope corta en mitad de un minuto.

PyTorch Geometric (PyG) trae un muestreador por tiempo, que por dentro usa `pyg-lib`.

## Decisión

`TemporalIndex` ordena los sucesos por cuenta y minuto y elige con búsquedas binarias, solo con operaciones de PyTorch. Puede tomar los últimos, que es lo que se sirve, o una muestra al azar en la que cada suceso visible sale con la misma probabilidad. Las fórmulas y la demostración están en [la nota sobre lo que cada decisión puede ver](../matematicas/grafo-temporal.md#vecinos-de-una-cuenta).

`tree_from_view` construye el mismo árbol suceso a suceso desde `HistoryView`, la puerta por la que el servicio leerá su historial. Es también la referencia corta contra la que se prueba el rápido.

`pyg-lib` se queda en el grupo de desarrollo. Una prueba exige que los subgrafos coincidan con los suyos cuando no hay dos sucesos a la vez, que es donde las dos reglas dicen lo mismo.

## Consecuencias

- Ni entrenar ni servir necesitan una biblioteca compilada aparte. El código solo usa operaciones de PyTorch y da los mismos árboles en la GPU. Eso se comprueba a mano, con `pytest -m gpu`: el CI no tiene tarjeta.
- La exactitud es cosa nuestra. La vigilan los grafos pequeños que inventa Hypothesis, la comparación con `pyg-lib` y la selección a mano donde hay empates.
- El índice entero vive en la memoria del dispositivo: cinco valores por cada extremo de una operación y tres más por operación.
- Solo sabe de un tipo de nodo, las cuentas. Un grafo con varios tipos necesitaría otra cosa.

## Descartado

- **El muestreador de PyG.** Admite vecinos con la misma hora: «*earlier or equal timestamp*», dice [su documentación](https://github.com/pyg-team/pytorch_geometric/blob/2.8.1/torch_geometric/loader/neighbor_loader.py). Se evita pidiéndole el minuto anterior, pero el desempate dentro de un minuto seguiría siendo el suyo y no el de nuestra base de datos. Además, `pyg-lib` no está en PyPI, y con varios tipos de arista y varios hilos [su muestra al azar se inclina hacia los sucesos más recientes](https://github.com/pyg-team/pyg-lib/issues/749), un fallo que el 30 de diciembre seguía abierto.
- **Quedarse con todos los vecinos.** Las cuentas grandes no caben, y puntuar una sola operación suya costaría decenas de miles de lecturas.
- **Un sorteo independiente por vecino.** Obliga a sacar un número al azar por cada suceso visible. El muestreo sistemático saca uno por cuenta y da la misma probabilidad a cada suceso.
