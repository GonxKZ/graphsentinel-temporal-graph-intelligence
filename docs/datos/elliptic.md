# Elliptic

Ficha del conjunto `elliptic`: 203.769 transacciones de Bitcoin de 49 momentos distintos. De una parte se sabe si son ilícitas. Lo publicó la empresa Elliptic en 2019, con [el artículo de Weber et al.](https://arxiv.org/abs/1908.02591)

## Para qué sirve y para qué no

Sirve para comparar modelos que juzgan una transacción por lo que dice de sí misma y por aquellas de las que gasta. Son las mismas transacciones que usan otros trabajos desde 2019.

No sirve para probar un servicio que puntúa lo que va llegando. Los 49 momentos están separados unas dos semanas y dentro de cada uno no hay hora: solo se sabe que todo pasó en menos de tres horas. Tampoco sirve para saber cuánto delito se escapa, porque de tres de cada cuatro transacciones no se conoce la clase.

## De dónde sale

De [su página en Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), versión 1, del 31 de julio de 2019. No ha habido otra.

```sh
uv run graphsentinel data prepare elliptic
```

La orden busca los tres ficheros en `$GRAPHSENTINEL_DATA/downloads/elliptic` y descarga los que falten (153 MB entre todos). Comprueba su tamaño y su SHA-256: si uno no es el esperado, lo borra y termina con un error, sin convertir nada. Convertirlos ocupa 1,6 GB de memoria. Las direcciones y las huellas están en [elliptic.toml](../../src/graphsentinel/data/catalogue/elliptic.toml), y el camino entero, en [este dibujo](../diagramas/flujo-de-datos.svg).

Si Kaggle no responde, los mismos tres ficheros están en `https://data.pyg.org/datasets/elliptic/`, con el nombre que les da el catálogo. Basta con dejarlos en esa carpeta: la orden los comprueba igual.

Quedan tres tablas en `$GRAPHSENTINEL_DATA/tables/elliptic`:

| Tabla | Qué guarda |
|---|---|
| `transactions` | Identificador original, paso, clase (vacía si no se sabe) y las 57 columnas que se conocían cuando llegó la transacción |
| `retrospective` | Las 108 columnas que se calcularon más tarde. Van aparte para que nadie las abra sin querer |
| `edges` | Qué transacción gasta de cuál |

Dentro de un paso, las transacciones se ordenan por una huella de su identificador, no como venían en el fichero ([ADR 0004](../adr/0004-orden-canonico-e-importes-enteros.md)). `graphsentinel data verify` vuelve a calcular las huellas de los ficheros y de las tablas, y borra lo que haya cambiado.

## Qué trae

| Qué | Cuánto |
|---|---|
| Transacciones | 203.769 |
| Aristas | 234.355 |
| Pasos | 49, de 1.089 a 7.880 transacciones |
| Ilícitas | 4.545 |
| Lícitas | 42.019 |
| Sin clase | 157.205 (77,1 %) |
| No gastan de ninguna otra del conjunto | 55.322 (27,1 %) |
| Aristas entre dos con clase | 36.624 (15,6 %) |
| Aristas entre pasos distintos | 0 |

Cada paso es un grafo de una sola pieza y sin ciclos. La clase habla de quien firma la transacción: es ilícita si la entidad que controla sus entradas se dedica a algo ilícito, como estafas, programas maliciosos o secuestro de datos.

Una transacción sin clase sigue en el grafo y nunca cuenta como lícita.

## Qué columnas se conocían a tiempo

El 9 de diciembre de 2026, Elliptic avisó en la página del conjunto de que dos grupos de columnas se calcularon con cosas que pasaron después de la transacción que describen. f23–f94 resumen la vida entera de sus direcciones hasta 2019, unos 600 días después del último paso, y f131–f166 hablan de las transacciones que gastaron de ella más tarde. Elliptic pide que un resultado con todas las columnas se lea como un límite superior.

| Columnas | Qué dicen | Cuándo se conocen | Se dan |
|---|---|---|---|
| f1 | El paso | Al llegar | No: solo parte los datos |
| f2–f22 | La propia transacción: importes, comisión, entradas, salidas y direcciones | Al llegar | Sí |
| f23–f94 | La vida entera de sus direcciones | Después | Con `retrospective=True` |
| f95–f100 y f107–f130 | Las transacciones de las que gasta | Al llegar | Sí |
| f101–f106 | El bloque de las transacciones de las que gasta | Al llegar | Si se piden por su nombre |
| f131–f166 | Las transacciones que gastan de ella | Después | Con `retrospective=True` |

Quedan 51 columnas por defecto. f101–f106 no miran al futuro, pero tres de ellas son una fecha: en un paso posterior toman valores que el modelo no ha visto nunca.

La división del artículo en 94 columnas locales y 72 agregadas no sirve para apartar las malas: 72 de las 94 locales son f23–f94.

```python
from pathlib import Path

from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.data import elliptic

tables = Path("data/tables")
elliptic.load(LoadOptions(tables))  # las 51
elliptic.load(LoadOptions(tables), ["f2", "f101"])  # f101 hay que nombrarla
elliptic.load(LoadOptions(tables, retrospective=True))  # las 165
elliptic.load(LoadOptions(tables), ["f2", "f23"])  # un error que nombra f23
```

Elliptic no explica qué es cada columna. Lo que dice el catálogo viene de [Šafář, Pluskal, Veselý y Ryšavý](https://github.com/nesfit/DeanonymizedEllipticBitcoinDataset), que encontraron las transacciones en la cadena de bloques y volvieron a hacer las cuentas. De las 51, nueve siguen sin identificar: f4, f8, f16 y f113–f118.

Todas vienen normalizadas con la media y la desviación de los 49 pasos juntos. De doce se conocen esas dos cifras, así que se puede volver a los bitcoins o al recuento con `Scale.value`. Salen de comparar el conjunto con [Elliptic++](https://github.com/git-disl/EllipticPlusPlus), que trae las mismas transacciones con sus importes.

## Ventanas

Cada ventana aprende desde el paso 1 y puntúa los que siguen. Las cuatro últimas columnas cuentan las transacciones con clase.

| Ventana | Aprende de los pasos | Puntúa los pasos | Ilícitas al aprender | Lícitas al aprender | Ilícitas al puntuar | Lícitas al puntuar |
|---|---|---|---|---|---|---|
| Validación 1 | 1 a 14 | 15 a 19 | 1.005 | 13.891 | 506 | 2.587 |
| Validación 2 | 1 a 19 | 20 a 24 | 1.511 | 16.478 | 708 | 4.909 |
| Validación 3 | 1 a 24 | 25 a 29 | 2.219 | 21.387 | 652 | 2.123 |
| Validación 4 | 1 a 29 | 30 a 34 | 2.871 | 23.510 | 591 | 2.922 |
| Prueba 1 | 1 a 34 | 35 a 42 | 3.462 | 26.432 | 914 | 9.069 |
| Prueba 2 | 1 a 34 | 43 a 49 | 3.462 | 26.432 | 169 | 6.518 |

Hay dos ventanas de prueba porque en el paso 43 cerró un mercado clandestino y, según el artículo, todos los modelos empiezan ahí a fallar. Las de prueba no sirven para elegir nada: se miran una vez, al final.

Una clase no se sabe el mismo día. Quien aprende descuenta un paso, así que «Validación 1» usa las clases de los pasos 1 a 13.

## Cómo se comprueba

Las tablas de esta ficha se cuentan otra vez con:

```sh
uv run pytest -m slow -s tests/integration/test_prepared_datasets.py
```

La misma prueba entrena XGBoost sin el grafo (`transaction_boosting` con `hops=0`, un hilo y lo demás por defecto) en las cuatro ventanas de validación. Esta es su precisión media:

| Columnas | Cuándo se sabe una clase | Validación 1 | Validación 2 | Validación 3 | Validación 4 | Media |
|---|---|---|---|---|---|---|
| Las 51 | Enseguida | 0,922 | 0,796 | 0,805 | 0,746 | 0,817 |
| Las 51 | Un paso después | 0,912 | 0,774 | 0,766 | 0,523 | 0,744 |
| Las 165 | Un paso después | 0,990 | 0,863 | 0,979 | 0,976 | 0,952 |

No es un resultado del proyecto. Sirve para saber que los datos se leen bien: si la primera media sale de 0,78–0,85, hay que buscar un error, y por encima de 0,9 se ha colado una columna que mira al futuro, como en la última fila. El retraso se paga sobre todo en la última ventana. El paso 29, el último antes de puntuar, trae 329 ilícitas, y son el 11 % de las que se conocen hasta entonces. Se midió el 30 de diciembre de 2026.

## Licencia y cita

[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). No permite usos comerciales, y entrenar con estos datos para un producto sería uno. De aquí solo salen métricas agregadas: ni tablas, ni modelos, ni la puntuación de una transacción. Creative Commons recomienda no entrenar con obras «sin derivadas» a quien no quiera correr ningún riesgo. El [ADR 0005](../adr/0005-licencias-y-que-se-publica.md) cuenta por qué aquí sí se entrena.

Elliptic pide que se cite [su web](https://www.elliptic.co) y el artículo: M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson y C. E. Leiserson, «Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics», KDD ’19 Workshop on Anomaly Detection in Finance, 2019.

El significado de las columnas es de M. Šafář, J. Pluskal, V. Veselý y O. Ryšavý, [«The enemy of reproducibility is opacity: What's inside the Elliptic bitcoin dataset (and why it is wrong)»](https://doi.org/10.1016/j.fsidi.2026.302124), Forensic Science International: Digital Investigation 57, 2026.
