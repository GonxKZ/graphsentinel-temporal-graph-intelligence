# IBM AMLworld

Ficha de `ibm_hi_small` e `ibm_li_small`: operaciones entre cuentas de bancos que no existen. Las inventó un simulador de IBM, y por eso se sabe con certeza cuáles son de blanqueo. [Altman et al. (2023)](https://arxiv.org/abs/2306.16424) explican cómo funciona. HI es la variante con más blanqueo y LI la que tiene menos.

## Para qué sirve y para qué no

Sirve para estudiar cuentas que operan una y otra vez, minuto a minuto, y para todo lo que haya que poder enseñar: su licencia deja publicar filas y modelos.

No sirve para saber cuánto blanqueo encontraría un modelo en un banco. El simulador se ajustó para parecerse a operaciones reales, pero deja rastros que un banco no tiene. Están [más abajo](#lo-que-delata-el-blanqueo-sin-ser-blanqueo).

## De dónde sale

De [su página en Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), versión 8, del 8 de julio de 2025.

```sh
uv run graphsentinel data prepare ibm_hi_small ibm_li_small
```

La orden busca los tres ficheros de cada variante en `$GRAPHSENTINEL_DATA/downloads/ibm-aml` y descarga los que falten: 510 MB la primera y 698 MB la segunda. Comprueba su tamaño y su SHA-256: si uno no es el esperado, lo borra y termina con un error, sin convertir nada. Convertir HI-Small ocupa 2,1 GB de memoria, y LI-Small, 2,8. Las direcciones y las huellas están en [ibm-aml.toml](../../src/graphsentinel/data/catalogue/ibm-aml.toml).

![Los ficheros se comprueban, se convierten en tablas y de ellas salen los datos de los modelos](../diagramas/flujo-de-datos.svg)

En `$GRAPHSENTINEL_DATA/tables/ibm_hi_small` quedan tres tablas, y otras tres en la carpeta de LI-Small:

| Tabla | Qué guarda |
|---|---|
| `operations` | Minuto, cuenta que paga, cuenta que cobra, lo que sale y lo que llega con sus monedas, formato de pago y clase |
| `accounts` | Banco, número y titular de cada cuenta que opera |
| `attempts` | Qué operaciones forman cada intento de blanqueo y con qué forma. Dice también lo que todavía no ha pasado, así que solo lo lee la evaluación |

También se aceptan `ibm_hi_medium` e `ibm_hi_large`, pero **nadie los ha probado aquí**. Solo se conoce el tamaño de sus ficheros (3 y 17 GB los de operaciones), así que es lo único que se comprueba. La orden avisa de la memoria que pueden pedir, unos 14 y 77 GB, y no hay ventanas para ellos.

## Qué trae

| Qué | HI-Small | LI-Small |
|---|---|---|
| Operaciones en el fichero | 5.078.345 | 6.924.049 |
| Apartadas, del día 11 en adelante | 1.108 | 223 |
| Operaciones en las tablas | 5.077.237 | 6.923.826 |
| De blanqueo | 4.522, 1 de cada 1.123 | 3.431, 1 de cada 2.018 |
| De una cuenta consigo misma | 590.819 (11,6 %) | 804.402 (11,6 %) |
| Iguales a otra | 18 | 16 |
| Cuentas que operan | 515.078 | 705.905 |
| Números de cuenta que se repiten en otro banco | 8 | 4 |
| Titulares | 166.207 | 224.931 |
| Operaciones de la cuenta más activa | 169.756 | 223.590 |
| Intentos de blanqueo | 363 | 116 |
| Intentos apartados, porque empiezan después | 7 | 1 |
| Blanqueo que es de algún intento | 2.554 (56,5 %) | 889 (25,9 %) |

Los importes son enteros de la unidad más pequeña de su moneda: centavos, o millonésimas de bitcoin. Se pasan a dólares con un cambio fijo por moneda, que sale de los cuatro primeros días de HI-Small. En los cuatro siguientes, el peor es el del bitcoin: se equivoca en un 0,006 % en HI-Small y en un 0,002 % en LI-Small ([ADR 0004](../adr/0004-orden-canonico-e-importes-enteros.md)).

Una cuenta es un banco y un número, porque unos pocos números se repiten en dos bancos.

## Lo que delata el blanqueo sin ser blanqueo

Un modelo puede acertar por razones que solo existen en el simulador. Estas son las que se conocen:

- **El orden del fichero.** Las operaciones de cada intento están escritas seguidas. Las tablas rompen ese orden ([ADR 0004](../adr/0004-orden-canonico-e-importes-enteros.md)).
- **Las operaciones del final.** El periodo va del 1 al 10 de septiembre de 2022. Del 11 en adelante casi no hay operaciones normales, y en los ficheros originales más de la mitad es blanqueo: el 59,1 % en HI-Small y el 60,1 % en LI-Small. Por eso se apartan.
- **ACH**, la transferencia por lotes entre bancos de Estados Unidos. Reúne la mayor parte del blanqueo con poco más de una de cada diez operaciones. Conviene mirar cada resultado también dentro de ACH.
- **Wire, Reinvestment y el cambio de moneda.** No hay ni una operación de blanqueo entre las que se pagan de una de esas dos formas, ni entre las que cambian de moneda.
- **El fin de semana.** Los días 3 y 4 hay menos de la mitad de operaciones que del 5 al 8, y el blanqueo baja mucho menos.

| Qué | HI-Small | LI-Small |
|---|---|---|
| Operaciones por ACH | 599.689 (11,8 %) | 796.358 (11,5 %) |
| Blanqueo por ACH | 3.828 (84,7 %) | 2.477 (72,2 %) |
| Blanqueo por Wire o Reinvestment | 0 | 0 |
| Operaciones que cambian de moneda | 71.779 (1,4 %) | 98.801 (1,4 %) |
| Blanqueo que cambia de moneda | 0 | 0 |
| De blanqueo los días 3 y 4, sábado y domingo | 0,19 % | 0,10 % |
| De blanqueo los días 5 a 8, de lunes a jueves | 0,11 % | 0,06 % |

## Ventanas

El día 1 solo da historia: sus cuentas no tienen pasado, así que nadie aprende de sus clases. Las cuatro últimas columnas cuentan operaciones.

| Ventana | Aprende de los días | Puntúa los días | Blanqueo al aprender | Lícitas al aprender | Blanqueo al puntuar | Lícitas al puntuar |
|---|---|---|---|---|---|---|
| HI-Small, validación 1 | 2 a 4 | 5 a 6 | 1.206 | 1.168.055 | 1.002 | 963.737 |
| HI-Small, validación 2 | 2 a 6 | 7 a 8 | 2.208 | 2.131.792 | 1.036 | 964.488 |
| HI-Small, prueba | 2 a 8 | 9 a 10 | 3.244 | 3.096.280 | 956 | 861.836 |
| LI-Small, calibración | 2 a 6 | 7 a 8 | 1.683 | 2.906.444 | 770 | 1.315.672 |
| LI-Small, prueba | 2 a 8 | 9 a 10 | 2.453 | 4.222.116 | 668 | 1.173.782 |

Todo se elige en HI-Small. La ventana de LI-Small que no es de prueba solo está para calibrar la suya: para convertir puntuaciones en probabilidades hace falta lo que el modelo dijo de unos días que no había visto. Las de prueba se miran una vez, al final.

Una clase no se sabe el mismo día. Quien aprende descuenta uno, así que «HI-Small, validación 1» usa las clases de los días 2 y 3.

## Cómo se comprueba

Las tablas de esta ficha se cuentan otra vez con:

```sh
uv run pytest -m slow -s tests/integration/test_prepared_datasets.py
```

La misma prueba baraja los dos ficheros enteros y exige las mismas tablas, cambia todo lo que pasa después de un corte y exige las mismas columnas de historia, y comprueba que el sitio de una operación dentro de su minuto no dice nada de su clase.

También entrena XGBoost (`event_boosting` con 600 árboles, un ritmo de 0,03, una de cada diez operaciones lícitas y un hilo) en «HI-Small, validación 2», sin las clases del día 6, que aún no se sabrían. La precisión media es de 0,558, y de 0,066 si solo ve lo que la operación dice de sí misma. No es un resultado del proyecto. Sirve para saber que los datos se leen bien: con historia tiene que quedar entre 0,48 y 0,62, y sin ella, por debajo de 0,08. Se midió el 30 de diciembre de 2026.

## Licencia y cita

[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Se pueden publicar filas, con esa misma licencia y un aviso de lo que se haya cambiado, y también modelos ([ADR 0005](../adr/0005-licencias-y-que-se-publica.md)).

IBM pide que se citen dos artículos: E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel y K. Atasu, [«Realistic Synthetic Financial Transactions for Anti-Money Laundering Models»](https://arxiv.org/abs/2306.16424), 2023; y B. Egressy, L. von Niederhäusern, J. Blanuša, E. Altman, R. Wattenhofer y K. Atasu, [«Provably Powerful Graph Neural Networks for Directed Multigraphs»](https://arxiv.org/abs/2306.11586), 2023.
