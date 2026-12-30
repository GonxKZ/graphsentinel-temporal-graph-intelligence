# Lo que cada decisión puede ver

Un modelo que decide en el minuto *t* solo puede usar lo que ya había pasado. Esta nota dice qué es eso en cada caso, qué función lo calcula y qué prueba lo comprueba. El código está en `src/graphsentinel/graph/` y en `detectors/_tabular.py`; las pruebas, en `tests/unit/graph/` y `tests/unit/detectors/`.

![Qué puede ver cada decisión, según cuándo se toma](../diagramas/corte-temporal.svg)

## El corte

Cada decisión sobre una operación tiene un corte *c* y ve los sucesos con hora **menor** que *c*. Lo calcula un solo sitio, `Timing.cuts`:

```
c = ⌊t / w⌋ · w + d
```

| Cuándo se decide | w | d | Qué se ve |
|---|---|---|---|
| Al llegar | 1 | 0 | Lo anterior a su minuto |
| Con instantáneas | 60 o 1.440 | 0 | Hasta la última hora, o el último día, que ya terminó |
| Al cierre | 1 | los minutos que se espera | También lo que pasa mientras se espera |

- **Dos operaciones del mismo minuto no se ven.** Los datos no dicen cuál fue antes, y su orden en el registro no significa nada.
- **Al cierre, la propia operación ya es pasado.** Está en el historial de sus dos cuentas. Las columnas la descuentan; el árbol no, así que solo sirve para decidir al llegar o con instantáneas.
- **Una instantánea es el mismo modelo con el corte retrasado.** El árbol y las columnas usan el mismo corte: si solo lo usara el árbol, los contadores seguirían viendo el tramo abierto. Lo comprueban `test_a_daily_snapshot_knows_nothing_of_the_open_day` y `test_a_daily_snapshot_holds_nothing_of_the_open_day`.

Las transacciones no tienen minuto, sino paso, y cada paso es un grafo aparte. La arista `u → v` dice que *v* gasta una salida de *u*. Cuando *v* llega se sabe de quién gasta; quién gastará de *v* solo se sabe al cierre. Una espera o una instantánea no harían nada aquí, y los detectores de tabla las rechazan: si las admitieran sin usarlas, un experimento concluiría que dan igual.

## Columnas de historia

Para una cuenta *a*, un sentido (envía o recibe) y una ventana de *W* minutos:

```
E(a, W)      = { e : a está en e en ese sentido, e no es la operación puntuada, c − W ≤ t_e < c }

sucesos      = |E(a, W)|
importe      = ln( 1 + Σ usd_e )                               los importes sin cambio conocido no suman
contrapartes = | { la otra cuenta de e : e ∈ E(a, W) } |
desde        = c − max{ t_e : t_e < c }                        nulo si no hay nada antes
último       = ln( 1 + usd ) del suceso que da ese máximo
pareja       = | { e : paga i, cobra j, c − W ≤ t_e < c } |     i y j son las cuentas de la operación
```

`HistoryColumns.row` las lee una a una por `HistoryView`: es la definición corta, y la que usa el servicio. `history_table` calcula las de muchas operaciones a la vez. `test_history.py` exige que den lo mismo, también en registros pequeños que inventa Hypothesis, con horas repetidas, cuentas sin historia y operaciones de una cuenta consigo misma.

### Contar contrapartes distintas sin recorrer la ventana

Una contraparte cuenta a través de su suceso más reciente. Sea `sig(e)` la hora del siguiente suceso de la misma cuenta con la misma contraparte:

```
contrapartes = | { e : t_e < c ≤ min( sig(e), t_e + W ) } |
```

Cada contraparte con algo dentro de la ventana tiene un último suceso *e* antes de *c*. Ese cumple las dos partes: el siguiente ya no es anterior a *c*, y *e* no ha salido de la ventana. Ningún otro suyo las cumple, porque tiene detrás otro anterior a *c*. Así que el conjunto tiene un suceso por contraparte.

Como `min( sig(e), t_e + W )` nunca es menor que *t_e*, el recuento es una resta de dos números que salen cada uno de una búsqueda binaria:

```
contrapartes = | { e : t_e < c } | − | { e : min( sig(e), t_e + W ) < c } |
```

Para buscar en muchas cuentas a la vez, un instante de una cuenta se escribe como un solo número, `cuenta · T + minuto`. *T* es mayor que cualquier minuto más la ventana más larga, así que dos cuentas nunca se mezclan. Con *N* sucesos y *M* operaciones cuesta `O((N + M) · log N)`. Los importes se suman en céntimos, con enteros, y el logaritmo se aplica al final: el orden de la suma no cambia el resultado.

Con cuatro millones de sucesos, las 39 columnas de 1,2 millones de operaciones caben en 1,1 GB. Se repite con `uv run pytest -m slow tests/unit/graph/test_history_size.py`.

## Vecinos de una cuenta

`TemporalIndex` ordena los sucesos por esa misma clave, con los dos extremos de cada operación seguidos. Una búsqueda binaria dice cuántos hay antes del corte, *n*. Si son más que el tope *k*, se eligen *k* de dos maneras. Contando hacia atrás desde el último:

```
los últimos           0, 1, …, k − 1
una muestra al azar   ⌊ (j + u) · n / k ⌋     j = 0, …, k − 1     con un solo u uniforme en [0, 1)
```

La segunda es un muestreo sistemático: un único número al azar y saltos iguales.

- **Cada suceso sale con probabilidad *k/n*.** El que ocupa el puesto *i* sale si algún `j + u` cae entre `i·k/n` y `(i + 1)·k/n`. Ese intervalo mide `k/n`, que es menor que 1, así que contiene como mucho uno, y lo contiene con probabilidad igual a su longitud.
- **Ninguno se repite**: dos puntos seguidos distan `n/k`, más de 1.
- **En promedio, la media de los elegidos es la de todos.** Su varianza no es la de un sorteo independiente: a partir de `n = 2k`, dos sucesos seguidos nunca salen juntos.
- *u* va en doble precisión, y el puesto no pasa de `n − 1`. Sin ese límite, el redondeo podría alcanzar un suceso posterior al corte (`test_the_largest_draw_never_reaches_what_is_not_visible`).

El árbol de una operación empieza en sus dos cuentas y sigue a las contrapartes de los sucesos elegidos. **Todos los saltos usan el corte de la raíz**, y dos operaciones no comparten vecinos aunque se puntúen juntas. Con topes de 20 y 10 llega como mucho a `2 · (20 + 20 · 10) = 440` sucesos.

Las operaciones de una cuenta consigo misma cuentan en su historia, pero no llevan a ningún vecino, y se quitan antes de aplicar el tope. Los empates dentro de un minuto se rompen hacia atrás por posición, igual que en la consulta del servicio: si no, el tope podría elegir un suceso al entrenar y otro al servir.

`test_trees.py` compara el árbol con el que se lee suceso a suceso por `HistoryView`, y `test_trees_pyg.py` con los subgrafos de `pyg-lib` en registros sin empates.

## Medias de vecinas de una transacción

```
N(v) = { u : u → v }                          al llegar: de quién gasta
N(v) = { u : u → v } ∪ { w : v → w }          al cierre: y quién gasta de ella

m¹_v = media de x_u  sobre los u de N(v) en los que se conoce
m²_v = media de m¹_u sobre los u de N(v) en los que se conoce
```

A las columnas de la transacción se añaden cuántas vecinas tiene y esas medias. Sin nadie a esa distancia la media es nula, no cero: un cero querría decir «como la media de todas». Gastar dos salidas de la misma transacción no da dos vecinas. Al cierre, una transacción es vecina de sus vecinas, así que sus propias columnas entran en `m²`; ya se conocían al puntuarla. Lo calcula `neighbour_means`, y `test_neighbours.py` lo compara con un bucle.

## Aprender con una parte de lo que no es blanqueo

El blanqueo es tan raro que casi todas las filas de entrenamiento sobran, y calcular sus columnas es lo que tarda. Se aprende con todo el blanqueo conocido y una parte *β* de lo demás. Por la regla de Bayes, en lo elegido la razón entre las dos clases crece `1/β`, y se deshace sumando un número al logit:

```
P(ilícita | x, elegida)       1     P(ilícita | x)
───────────────────────   =  ─── · ────────────────          logit p(x) = logit p_elegida(x) + ln β
P(lícita  | x, elegida)       β     P(lícita  | x)
```

Es la corrección a priori de [King y Zeng][raros] para un muestreo que solo descarta ceros.

`test_tabular_event_draw.py` la mide con la regresión, el bosque y XGBoost: oculta al azar la mitad de las clases, deja aprender de una de cada diez operaciones lícitas y pregunta por las ocultas. Sin corregir, la media de las probabilidades es más del triple de la proporción real; corregida, se queda a menos de un 30 % de ella.

La corrección no sustituye a calibrar. Con hojas de pocas operaciones, XGBoost se queda corto aunque no se sortee nada: se aprende de memoria las pocas ilícitas que ve y da muy poco a las que no ha visto.

**El sorteo no depende de la semilla, ni de las clases, ni del retraso con que se conocen** (`sample`). Así, todos los modelos, todas las semillas y todos los retrasos piden la misma tabla de historia, y `cached_history` la calcula una vez. Las operaciones de blanqueo que no salen en el sorteo se piden aparte (`known_rows`). Tiene un precio: la dispersión entre semillas no incluye la que añadiría sortear otras filas.

Las descartadas siguen contando en la historia de las demás.

## Lo que vale la hoja de un bosque

El bosque aleatorio y el de aislamiento se guardan como matrices y los recorre el mismo código, `_Forest.mean`. Solo cambia lo que vale cada hoja.

```
aleatorio        v = π + Σ_árboles (parte ilícita de la hoja)     logit = ln( v / (T + 1 − v) ) + ln β
de aislamiento   h = media_árboles (cortes hasta quedarse solo)   logit = − ln( 2^( h / c(ψ) ) − 1 )
```

Con *T* árboles unánimes el logit sería infinito. Por eso vota uno más, que solo sabe qué parte *π* de lo aprendido es ilícito. Así la media de las probabilidades no se mueve: si la de los *T* árboles es *π*, la de los `T + 1` también. Sumar medio voto a cada lado, que es lo habitual, empujaría hacia un medio, y con cien árboles unánimes ninguna operación bajaría del 0,5 %.

En el de aislamiento, *ψ* son las filas que ve cada árbol y `c(ψ) = 2·H(ψ − 1) − 2·(ψ − 1)/ψ` los cortes que harían falta de media, con *H* el número armónico. Es el logit de la puntuación `s = 2^(−h/c)` del [artículo original][aislamiento], y vale 0 para una fila como cualquier otra. No lee ninguna clase: su logit dice lo rara que es una operación, no lo probable que es que sea blanqueo.

`test_tabular_event_forest.py` y `test_tabular_event_isolation.py` comparan los dos, después de guardarlos y abrirlos, con scikit-learn.

## La forma del grafo en cada tramo

`graphsentinel graph describe` mide un paso, un día o una hora. Los nodos son las transacciones, o las cuentas que operan en ese tramo; las aristas unen dos distintos.

| Medida | Qué es |
|---|---|
| Densidad | Parejas de nodos unidas, entre las `n·(n − 1)` posibles |
| Grado | Aristas que tocan un nodo, en los dos sentidos |
| Cuentas nuevas | Las que no habían aparecido nunca, entre las del tramo |
| Parejas repetidas | Aristas cuya pareja ya se había unido antes en ese sentido, también en otros tramos |
| Reciprocidad | Parejas unidas que también lo están en el otro sentido |
| Mayor componente | Nodos del grupo conectado más grande, sin mirar el sentido, entre todos |
| Cadena más larga | En transacciones, el camino más largo. En operaciones, cada una tiene que gastar lo que cobró otra de un minuto anterior |
| Grupos ilícitos | Los que forman las ilícitas unidas solo entre sí: por una arista, o por una cuenta común |

Lo que un tramo no permite medir vale nulo, no cero.

**Homofilia.** Es la tendencia de los vecinos a ser de la misma clase. En bruto engaña: si casi todo es lícito, casi todos los vecinos coinciden aunque se unan al azar. Se descuenta ese azar con la [homofilia ajustada][homofilia], que en el análisis de redes se llama coeficiente de asortatividad:

```
h_aj = ( h − Σ_k p_k² ) / ( 1 − Σ_k p_k² )
```

*h* es la parte de las aristas con los dos extremos de la misma clase, entre las que tienen los dos conocidos, y *p_k* la parte de los extremos que son de la clase *k*. Vale 1 si solo se unen iguales y 0 si se unen al azar.

En las operaciones la clase es de la operación, no de la cuenta. Ahí se pregunta, para cada operación y cada una de sus cuentas, qué parte de las otras operaciones de esa cuenta es de su misma clase, y *h* es la media. Contar parejas daría a una cuenta con mil operaciones el peso de casi medio millón de cuentas con dos.

**Distancia al entrenamiento.** Es la de Kolmogórov y Smirnov: la mayor diferencia entre la parte de nodos con grado *x* o menos en el tramo y en los tramos con los que aprende el modelo que lo puntúa. Va de 0 a 1.

```
D = max_x | F_tramo(x) − F_entrenamiento(x) |
```

## Referencias

Abiertas el 30 de diciembre de 2026.

- G. King y L. Zeng. [Logistic Regression in Rare Events Data][raros], 2001. La corrección es su ecuación 7.
- F. T. Liu, K. M. Ting y Z.-H. Zhou. [Isolation Forest][aislamiento], 2008. La puntuación es su ecuación 2.
- O. Platonov, D. Kuznedelev, A. Babenko y L. Prokhorenkova. [Characterizing Graph Datasets for Node Classification: Homophily-Heterophily Dichotomy and Beyond][homofilia], 2022. La homofilia ajustada es su ecuación 2.

[raros]: https://gking.harvard.edu/files/0s.pdf
[aislamiento]: https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf
[homofilia]: https://arxiv.org/abs/2209.06177
