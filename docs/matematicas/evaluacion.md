# Cómo se juzga un detector

Aquí está cada número que publica el proyecto: qué mide, con qué fórmula y cuánto se puede fiar uno de él. Entre paréntesis va el nombre que tiene en los archivos de `results/` o la función que lo calcula, dentro de `src/graphsentinel/evaluation/`. Por qué se trabaja en dos pasos y cómo se cierra la prueba está en el [ADR 0008](../adr/0008-entrenar-una-vez-y-juzgar-lo-guardado.md).

Un *caso* es lo que se puntúa: una operación entre cuentas o una transacción de Bitcoin. El modelo da a cada caso $i$ un número $s_i$, su logit, más alto cuanto más sospechoso. Su clase es $y_i$, que vale 1 si es ilícito, y puede que nadie la sepa. **Un caso sin clase no cuenta como lícito.** Queda fuera de todos los números menos de los de la cola, que dicen cuántos hay. Las pruebas cambian lo que se guarda detrás de una clase desconocida y exigen que nada se mueva.

Llamamos $\pi$ a la proporción de ilícitos entre los que tienen clase (`share_illicit`).

## De qué se aprende y qué se puntúa

En una *ventana* se aprende de lo ocurrido antes de un instante $T$ y se puntúan los casos entre $T_1$ y $T_2$, con $T \le T_1$. La clase de un caso tarda $\Delta$ en saberse, así que solo se aprende con las de los casos anteriores a $T - \Delta$ (`training.py`).

Un modelo puede decidir al llegar el caso, en $t_i$, o esperar un tiempo $\delta$ para ver qué pasa después. Entonces:

- Se exige $\delta < \Delta$. Si no, la clase ya se sabría y no habría nada que predecir.
- Solo se puntúan los casos con $t_i + \delta < T_2$, y lo que hay después de $T_2$ ni se le enseña.
- Uno que espera y otro que no se comparan solo en los casos que puntuaron los dos.

## Quién queda arriba

**Precisión media** (`average_precision`, AP). Se ordenan los casos del más al menos sospechoso y se baja por la lista. Tras mirar $n$ se han encontrado $T_n$ ilícitos de los $T$ que hay. La precisión es $T_n/n$ y la exhaustividad, $T_n/T$:

```math
\mathrm{AP} = \sum_n \frac{T_n - T_{n-1}}{T} \cdot \frac{T_n}{n}
```

Los casos con la misma puntuación entran juntos, porque el modelo no los distingue. Una lista al azar saca más o menos $\pi$, y una perfecta, 1.

Es la que decide, porque aquí una persona revisa las primeras de la lista. No es mejor que las demás en general: [McDermott et al.](https://arxiv.org/abs/2401.06091) explican que favorece las mejoras donde hay más ilícitos. Por eso se publican siempre las otras.

**AP normalizada** (`normalized_average_precision`). $(\mathrm{AP} - \pi)/(1 - \pi)$ vale 0 para una lista al azar y 1 para una perfecta. Sin ella no se pueden comparar dos épocas con distinta proporción de ilícitos ([Uddin, 2026](https://arxiv.org/abs/2611.29744)).

**ROC-AUC** (`roc_auc`). Probabilidad de que un ilícito quede por encima de un lícito, con los empates a medias.

**F1 y macro-F1** (`f1`, `macro_f1`). Necesitan un umbral, y se fija antes de mirar: el que habría dado el mejor F1 en la ventana anterior (`costs.f1_threshold`). La primera, que no tiene anterior, avisa desde $s_i = 0$.

## La cola de revisión

Cada paso o cada día se revisan los $K$ primeros, con $K$ de 50, 100 y 1.000. Entre ellos hay $T$ ilícitos, $L$ con clase y $U$ sin ella. Nadie sabe la precisión de verdad, pero sí entre qué valores está. Si de los $U$ hubiera $x$ ilícitos, sería $(T + x)/(L + U)$, y como $0 \le x \le U$:

```math
\frac{T}{L+U} \;\le\; \text{precisión} \;\le\; \frac{T+U}{L+U}
```

Se dan las dos cotas (`precision_at_50_low` y `precision_at_50_high`), la precisión entre los que tienen clase, $T/L$ (`precision_at_50`), qué parte la tiene (`coverage_at_50`) y qué parte de los ilícitos entró en la cola (`recall_at_50`). Una prueba tapa clases al azar y comprueba que la verdad cae siempre entre las cotas.

## Probabilidades

Un logit ordena, pero no dice cuántas veces acierta. Para eso se *calibra* con lo que el modelo dijo de la ventana **anterior**, y solo con las clases que ya se sabían al empezar la que se puntúa. La primera ventana no tiene anterior, así que no tiene probabilidades ni los números que las usan.

Estos son los calibradores de `calibration.py`, con $\sigma(x) = 1/(1 + e^{-x})$:

| Nombre | Fórmula | Fuente |
|---|---|---|
| `platt`, el que se usa si no se dice otro | $p = \sigma(a s + b)$, con $a \ge 0$ | [Lin et al.](https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf) |
| `beta` | $p = \sigma(a \ln q - b \ln(1-q) + c)$, con $q = \sigma(s)$ y $a, b \ge 0$ | [Kull et al., 2017](http://proceedings.mlr.press/v54/kull17a/kull17a.pdf) |
| `isotonic` | La función que nunca baja más cercana a lo que pasó | |
| `temperature`, como referencia | $p = \sigma(a s)$, con $a \ge 0$ | [Guo et al., 2017](https://arxiv.org/abs/1706.04599) |
| `none`, para comparar | $p = \sigma(s)$ | |

Ninguno cambia el orden de dos casos. En los tres que ajustan una curva, las clases se suavizan como propuso Platt: con $n_1$ ilícitos y $n_0$ lícitos, un ilícito cuenta como $(n_1+1)/(n_1+2)$ y un lícito, como $1/(n_0+2)$. Sin eso, unos pocos casos bien separados pedirían una pendiente infinita.

**Brier** (`brier`). Media de $(p_i - y_i)^2$. Decir siempre $\pi$ saca $\pi(1-\pi)$, y la mejora (`brier_skill`) es la parte de eso que se ahorra.

**ECE** (`ece`). Los casos se reparten por su probabilidad en 15 grupos $b$ iguales, y en cada uno se compara la probabilidad media $\bar p_b$ con la proporción de ilícitos $\bar y_b$. Un grupo pequeño se desvía por azar aunque todo esté bien, así que se resta lo que explica el azar ([Kumar et al., 2019](https://arxiv.org/abs/1909.10155), definición 5.2):

```math
\mathrm{ECE}^2 = \sum_b \frac{n_b}{n} \left[ (\bar p_b - \bar y_b)^2 - \frac{\bar y_b (1 - \bar y_b)}{n_b - 1} \right]
```

Si sale negativo, se toma 0.

**La probabilidad describe a los casos con clase.** Donde solo se conoce la de unos pocos, elegidos por alguien, no vale para uno cualquiera.

## Lo que cuesta equivocarse

Dejar escapar un ilícito cuesta lo mismo que $r$ revisiones inútiles, con $r$ de 5, 10 y 50. Revisar compensa cuando $1-p \le r p$, o sea, desde

```math
p^* = \frac{1}{1 + r}
```

que es la ecuación 2 de [Elkan (2001)](https://cseweb.ucsd.edu/~elkan/rescale.pdf) cuando acertar no cuesta nada (`costs.cost_threshold`). Se da el coste por cada mil casos (`cost_per_thousand_10`) y el relativo (`relative_cost_10`), que lo divide por el de la mejor de las dos políticas que no piensan: revisarlo todo o no revisar nada. Por encima de 1, el modelo estorba. Si no hay gente para tantos avisos, el umbral sube hasta que caben en el peor día (`costs.capacity_threshold`).

## Si cambia la proporción

El calibrador aprendió con una proporción $\pi$. Sin mirar ninguna clase se puede estimar la de ahora, buscando la que hace más verosímiles las probabilidades que se ven (`shift.expected_share`; [Saerens et al., 2002](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)):

```math
\pi' = \arg\max_{q} \sum_i \ln\left( q\,\frac{p_i}{\pi} + (1-q)\,\frac{1-p_i}{1-\pi} \right)
```

Si pasa del doble de $\pi$ o no llega a la mitad, el resultado lo avisa. No corrige nada: el método supone que los ilícitos siguen teniendo el mismo aspecto, y necesita que el modelo esté [bien calibrado](https://arxiv.org/abs/1901.06852).

## Con el paso del tiempo

La AP y el F1 se miden también en cada paso o cada día con diez ilícitos o más. Con esos puntos $f_1, \dots, f_N$ se calcula el área bajo la curva, la AUT de [TESSERACT](https://arxiv.org/abs/1807.07838) (`average_precision_over_time`, `f1_over_time`):

```math
\mathrm{AUT} = \frac{1}{N-1} \sum_{k=1}^{N-1} \frac{f_k + f_{k+1}}{2}
```

Un paso con menos ilícitos se salta, y la curva une sus vecinos.

## Cuánto puede variar un número

Otro día, con otras cuentas o entrenando otra vez, saldría otra cosa. El intervalo junta las dos dudas (`intervals.estimate`). Sea $d_{ws}$ el número en la ventana $w$ con la semilla $s$, con $W$ ventanas y $n$ semillas:

```math
\begin{aligned}
V_b &= \frac{1}{W^2} \sum_w \frac{g_w - 1}{g_w} \sum_{j=1}^{g_w} \left( d_{w(j)} - \bar d_{w(\cdot)} \right)^2 & \nu_b &= \sum_w (g_w - 1) \\
V_s &= \frac{1}{W^2} \sum_w \frac{\operatorname{var}_s(d_{ws})}{n} & \nu_s &= W(n-1)
\end{aligned}
```

$V_b$ es un *jackknife*: se quita un bloque de los $g_w$ que tiene la ventana, se mide otra vez con la media de las semillas, que es $d_{w(j)}$, y se mira cuánto cambia. Un **bloque** es lo que va junto: el paso entero en las transacciones; en las operaciones, el esquema de blanqueo y, si no hay, la cuenta que paga. Con más de 50 bloques, se reparten al azar en 50 grupos, siempre los mismos, y se quita un grupo cada vez. El intervalo del 95 % es

```math
\bar d \pm t_{0{,}975;\,\nu} \sqrt{V_b + V_s}, \qquad \nu = \frac{(V_b + V_s)^2}{V_b^2/\nu_b + V_s^2/\nu_s}
```

donde $t$ es el cuantil de la distribución de Student. Con muy pocos bloques puede salirse de lo posible y dar, por ejemplo, una AP menor que 0. Entonces lo que dice es que no hay datos para afinar más.

¿Acierta el 95 % de las veces? `tests/unit/evaluation/test_intervals.py` lo comprueba en 500 mundos inventados, con pasos, cuentas y semillas que varían como en los datos públicos. La verdad es la media de los 500. La prueba falla si el intervalo acierta menos del 92 % o más del 97 %, y también si cambian estos porcentajes:

| Intervalo | Veinte pasos en cuatro ventanas | Cuatrocientas cuentas en una |
|---|---:|---:|
| El que se usa | 96,4 % | 94,6 % |
| Sin contar las semillas | 91,6 % | 88,4 % |
| Como si cada fila fuera independiente | 84,4 % | 88,8 % |

## Cuándo se dice que uno gana

Dos modelos se comparan emparejados: la misma ventana, la misma semilla, los mismos bloques y solo los casos que puntuaron los dos. $d_{ws}$ es entonces la diferencia. La pregunta se escribe antes en el TOML, con lo que se espera y, si hace falta, un margen $m$. Con una métrica que es mejor cuanto más alta:

| `expects` | La respuesta es sí cuando |
|---|---|
| `better` | $\bar d > m$ |
| `not_worse` | $\bar d > -m$ |
| `worse` | $\bar d < -m$ |

La regla está en `comparison.answers` y es la misma para todos:

1. Se calcula con esa $t$ el valor p: cuántas veces daría el azar una diferencia tan alejada del margen, por arriba o por abajo, si la de verdad fuera justo el margen.
2. Las preguntas que comparten `family` se corrigen juntas con el método de Holm: el menor de sus $k$ valores se multiplica por $k$, el siguiente por $k-1$, y así, sin que ninguno quede por debajo del anterior.
3. La respuesta es sí o no cuando el valor p corregido no llega a 0,05 **y además** tres de cada cuatro ventanas están de acuerdo. Si solo hay una ventana, votan sus pasos o sus días. Contra un número no vota nadie: decide el intervalo.
4. En otro caso, **no se distinguen**. No quiere decir que sean iguales, y por eso se da la diferencia más pequeña que se habría visto ocho de cada diez veces con ese ruido: $(t_{0{,}975;\,\nu} + t_{0{,}8;\,\nu}) \sqrt{V_b + V_s}$.

Con cinco variantes que no mejoran nada, la regla da por buena alguna menos del 5 % de las veces. Lo exige una prueba con 300 mundos.

## Un ejemplo con datos inventados

Este experimento pasa por casi todo lo anterior con transacciones sintéticas. **No dice nada de las de verdad**: sirve para ver qué aspecto tiene un resultado. Sus preguntas están en [`experiments/smoke/transactions.toml`](../../experiments/smoke/transactions.toml), y las tablas y la gráfica las escribe `graphsentinel report`.

<!-- report: summary smoke/transactions metrics=average_precision,roc_auc,ece,relative_cost_10 -->

| Variante | Puntúa | AP ↑ | ROC-AUC ↑ | ECE ↓ | Coste relativo, 10 a 1 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| `neighbours` | pasos 5–6 y 7–8 | 0,604 [0,346; 0,862] | 0,870 | 0,275 (1 ventana de 2) | 0,746 (1 ventana de 2) |
| `neighbours-on-arrival` | pasos 5–6 y 7–8 | 0,630 [0,182; 1,078] | 0,873 | 0,261 (1 ventana de 2) | 0,638 (1 ventana de 2) |
| `alone` | pasos 5–6 y 7–8 | 0,527 [0,144; 0,910] | 0,849 | 0,286 (1 ventana de 2) | 0,878 (1 ventana de 2) |
| `shuffled-edges` | pasos 5–6 y 7–8 | 0,537 [0,224; 0,850] | 0,817 | 0,316 (1 ventana de 2) | 0,842 (1 ventana de 2) |
| `shuffled-labels` | pasos 5–6 y 7–8 | 0,305 [0,045; 0,565] | 0,625 | 0,314 (1 ventana de 2) | 1,000 (1 ventana de 2) |
| `unknown-as-licit` | pasos 5–6 y 7–8 | 0,582 [0,259; 0,905] | 0,850 | 0,286 (1 ventana de 2) | 0,771 (1 ventana de 2) |

<!-- /report -->

<!-- report: comparisons smoke/transactions -->

| Pregunta | Se espera | Respuesta | Métrica | Diferencia e intervalo del 95 % | p corregida | Se cumple en | Se habría visto desde |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| ¿Ayuda mirar a las vecinas? | `neighbours` gana a `alone` | No se distinguen | AP ↑ | +0,077 [−0,110; +0,265] | 0,240 | 2 de 2 | 0,238 |
| ¿Importa cuáles son, y no solo cuántas? | `neighbours` gana a `shuffled-edges` | No se distinguen | AP ↑ | +0,067 [−0,001; +0,136] | 0,106 | 2 de 2 | 0,094 |
| Con las clases barajadas, ¿se queda en lo que saca el azar? | `shuffled-labels` no llega a 0,100 | No se distinguen | AP normalizada ↑ | +0,052 [−0,143; +0,246] | 0,836 | 0 de 2 | 0,264 |
| ¿Hace daño contar las desconocidas como lícitas? | `unknown-as-licit` pierde con `neighbours` | No se distinguen | AP ↑ | −0,022 [−0,085; +0,041] | 0,836 | 1 de 2 | 0,086 |

<!-- /report -->

Con cuatro pasos y tres semillas no se distingue nada, y el resultado lo dice en lugar de dar un ganador. En la gráfica, un punto hueco es una pregunta sin responder.

<!-- report: differences smoke/transactions family=graph file=../../results/smoke/transactions.svg -->

![Diferencia de AP, con su intervalo del 95 %](../../results/smoke/transactions.svg)

<!-- /report -->
