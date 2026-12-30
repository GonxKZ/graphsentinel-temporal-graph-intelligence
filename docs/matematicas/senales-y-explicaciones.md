# Señales de riesgo, explicaciones y vigilancia

Qué se calcula a partir de las puntuaciones de un modelo, qué función lo hace y qué prueba lo comprueba. El código está en `src/graphsentinel/signals/`, `explain/` y `monitoring/`, y las pruebas, en las carpetas del mismo nombre de `tests/unit/`. Nada de esto abre una base de datos ni sabe de HTTP: recibe números o contratos y devuelve números.

## Riesgo de una cuenta

Una cuenta no tiene clase propia. Su riesgo es la media del de sus operaciones: las recientes pesan más, y una creencia inicial vale por unas cuantas operaciones medias mientras la cuenta tenga pocas.

```
ω_e = 2^( −(t − t_e) / H )              cuánto pesa la operación e, ocurrida en t_e < t
A = m·π₀ + Σ ω_e·p_e                    lo que habla de blanqueo
B = m·(1 − π₀) + Σ ω_e·(1 − p_e)        lo que no
riesgo = A / (A + B)
intervalo = [ F⁻¹_Beta(A, B+1)(0,05) ,  F⁻¹_Beta(A+1, B)(0,95) ]
```

*H* es la vida media, *m* las operaciones que vale la creencia inicial y π₀ el riesgo medio. `F⁻¹` es el cuantil de la distribución beta. Los cuantiles de Beta(A, B) sin más dejarían a menudo el propio riesgo fuera del intervalo, porque con riesgos tan bajos *A* es menor que 1. Con una operación más en cada extremo no pasa nunca, y `test_risk.py` lo busca con casos al azar.

Solo cuentan las operaciones anteriores a *t*, con la probabilidad que tuvieron a su llegada, y como mucho las 500 últimas. `account_risk` responde por una cuenta y `account_risks` por todas en una sola pasada. `test_accounts.py` exige que las dos digan lo mismo.

## Riesgo de una pareja y de un grupo

La mayoría de las parejas que blanquean no habían operado antes entre sí, así que el riesgo de una pareja sale de sus dos extremos (`relation_risk`):

```
r_ij = 1 − (1 − r_i)(1 − r_j)
```

`fit_relation` ajusta además una regresión logística con los dos riesgos y lo que ya se han enviado. Solo merece usarse donde gane a la fórmula.

Un grupo son las operaciones de los últimos siete días con `p ≥ θ` unidas por cuentas comunes (`groups_at`). De cada uno se da el número esperado de ilícitas, `Σp`, y la densidad, `Σp / n`. `test_groups.py` compara los grupos con una búsqueda escrita como un bucle.

## Contra qué se comprueban

`outcome` dice quién participó en blanqueo durante el día siguiente. `compare` enfrenta el riesgo derivado a tres reglas que no cuestan nada: el riesgo máximo de la cuenta, el de su última operación y haber caído antes. Usa la precisión media (AP), que vale 1 si los culpables quedan todos arriba, y un intervalo que sale de repetir la cuenta sorteando esquemas enteros, porque las cuentas de un mismo esquema no son casos independientes. `by_holder` repite la comparación por titular, con todas sus cuentas sumadas.

`group_scores` juzga los grupos con los esquemas a medio ver, que es como los encontraría quien revisa: qué parte de lo que ya se veía de un esquema está en su grupo, y qué parte del grupo es de ese esquema. `choose_threshold` se queda con el θ que mejor equilibra las dos.

`choose_settings` prueba tres vidas medias y tres pesos de la creencia inicial. La mejor de nueve siempre parece buena, así que solo se acepta si gana a la de partida, 3 días y 5 operaciones, por más de lo que la mejor de nueve le gana por suerte en 95 de cada 100 sorteos. Si no, se queda la de partida, y `told_apart` lo dice. `unseen` rechaza las puntuaciones de días con los que el modelo aprendió: ya llevan dentro la respuesta.

Solo IBM y los datos sintéticos traen con qué comparar estas señales, y los dos son simulados. Quien las enseñe tiene que decirlo.

## Explicar una puntuación

Un caso (`HistoryCase`) es una operación con las 20 últimas de cada una de sus dos cuentas, que son las candidatas. Con *G* todas las candidatas y *f* la probabilidad:

```
efecto de e           = f(G) − f(G ∖ {e})
efecto del historial  = f(G) − f(sin ninguna historia)
```

Quitar una operación es rehacer la historia sin ella, no taparla. `EditedPast` corrige en memoria las respuestas del historial. Para lo que envió o recibió una cuenta en una ventana, con *Q* las operaciones quitadas que caen dentro:

```
operaciones     n' = n − |Q|
importe         s' = s − Σ_{e ∈ Q} max(centavos_e, 0)
contrapartes    c' = c − nº de contrapartes de Q con las que no queda ninguna operación en la ventana
```

`test_past.py` compara todas las respuestas con las de una historia en la que esas operaciones no ocurrieron, y cuenta las preguntas: ninguna llega dos veces al historial.

El contrafactual responde a «¿qué habría que quitar para que no hubiera alerta?». Se quitan de mayor a menor efecto las operaciones que subían la probabilidad, hasta bajar del umbral, y luego se vuelven a poner las que no hacían falta. Cada una de las que quedan sí la hace: si vuelve, vuelve la alerta.

Algo **cuenta** si al quitarlo la probabilidad cambia 0,05 o más. Si cambia menos, cuenta también, aunque menos, cuando pasa al otro lado del umbral: cerca de él, una diferencia mínima decide la alerta.

Una explicación lleva notas cuando la lista sola engañaría. Con la primera, la orden `explain` ni siquiera la enseña:

| Nota | Cuándo |
|---|---|
| `history_hardly_counts` | No cuenta nada del historial, ni por partes ni entero, y no hay contrafactual. No se calcula ni la fidelidad ni la estabilidad |
| `events_count_only_together` | Todas las candidatas juntas cuentan, y ninguna cuenta tanto por sí sola en ese sentido |
| `other_history_counts` | Cuenta lo que queda del historial sin las candidatas: operaciones más antiguas o de una cuenta consigo misma |

`test_explanation.py` comprueba con casos al azar que, cuando sale la primera nota, la alerta es la misma con historial y sin él.

## Medir una explicación

*S* son las *k* candidatas que un método señala, cinco si no se pide otra cosa.

```
necesidad     = | f(G) − f(G ∖ S) |                              alta si S importa
suficiencia   = | f(G) − f(S) |                                  baja si S basta
combinada     = 1 / ( 0,5/necesidad + 0,5/(1 − suficiencia) )
promediadas   = | f(G) − media de 50 f(G sin un 10 % al azar de S) |      y lo mismo con G ∖ S
estabilidad   = | S₁ ∩ S₂ | / | S₁ ∪ S₂ |
```

- **La combinada** es la `characterization score` de [GraphFramEx][framex], la media armónica de la necesidad y de lo que le falta a la suficiencia para llegar a 1.
- **Las promediadas** son la fidelidad robusta de [Zheng et al.][robust]. Quitan cada operación de *S* con probabilidad 0,1, sin mirar a las demás, y dejan al modelo cerca de lo que ha visto. El artículo las define con signo y para la probabilidad de la clase correcta. Aquí van en valor absoluto, como las otras dos: al promediar casos, una operación que sube la probabilidad y otra que la baja se anularían.
- **La estabilidad** se mide de dos formas. Con ruido, se mueven los importes y las esperas 0,05 desviaciones típicas de su logaritmo, un 7,5 % y un 6,5 % en los datos sintéticos, y se repite cinco veces; no cuentan las copias en las que la probabilidad cambia 0,05 o más, porque ahí la explicación tiene que ser otra. Entre semillas, solo en los métodos que usan el azar.
- **Con la verdad**, `right` es la parte de *S* que pertenece al mismo esquema y `found` la parte del esquema que hay en *S*.

Un *S* más grande suele puntuar mejor, y con pocas candidatas cualquier método parece perfecto. Por eso `averages` se niega a mezclar tamaños y separa los casos por número de candidatas: hasta *k*, donde se señala todo; hasta 2*k*; hasta 4*k*, y más. Los empates se rompen por sorteo, el mismo para todos los métodos: cualquier otra regla favorece a alguno. Estas medidas [no se sustituyen unas a otras][faith], así que se dan todas.

### Los métodos sobre los datos sintéticos

La versión que publica la demostración da 133 alertas. En 53, la operación es de un esquema de blanqueo del que ya se veía algo: 1,5 operaciones de media, y nunca más de cuatro. Por eso nadie puede acertar con las cinco señaladas. En las 52 alertas con más de cinco candidatas, lo máximo es el 30 %.

| Candidatas | Alertas | Método | Aciertos (`right`) | Encontrado (`found`) | Necesidad | Suficiencia | Estabilidad con ruido |
|---|---|---|---|---|---|---|---|
| 11 a 20 | 26 | Oclusión | 0,231 | 0,865 | 0,399 | 0,097 | 0,888 |
| | | Las últimas | 0,269 | 0,968 | 0,430 | 0,173 | 0,972 |
| | | Las mayores | 0,131 | 0,462 | 0,134 | 0,430 | 0,978 |
| | | Azar | 0,094 | 0,326 | 0,156 | 0,353 | |
| Más de 20 | 22 | Oclusión | 0,173 | 0,542 | 0,310 | 0,105 | 0,822 |
| | | Las últimas | 0,282 | 0,917 | 0,328 | 0,170 | 0,957 |
| | | Las mayores | 0,127 | 0,413 | 0,079 | 0,345 | 0,958 |
| | | Azar | 0,071 | 0,200 | 0,105 | 0,289 | |

De 6 a 10 candidatas solo hay cuatro alertas, y con cinco o menos hay una, donde todos señalan lo mismo.

**Señalar las cinco últimas encuentra más del esquema que la oclusión.** Aquí los esquemas van deprisa, con minutos entre un pago y el siguiente, así que lo último que ha pasado suele ser suyo. Quien solo quiera reconstruir un esquema como estos no necesita la oclusión.

La oclusión contesta a otra pregunta, qué usó el modelo, y lo que más usó casi nunca es del esquema. En 42 de las 52 alertas la primera de su lista es un [pago trampa](../datos/sinteticos.md#la-trampa) de un paso anterior: la cuenta que cobra paga unos céntimos al poco rato, y el modelo lo ha aprendido. Solo con las cinco que señala la oclusión, la probabilidad se queda más cerca de la original que solo con las cinco últimas: su suficiencia es menor en los dos tramos. En necesidad ganan por poco las últimas. La oclusión mide de una en una, no ve lo que varias hacen juntas y mezcla en la lista las que suben la probabilidad con las que la bajan.

Se midió el 30 de diciembre de 2026 con la versión 0.1.0. El código de abajo lo repite. Puntúa unas 11.000 veces, de una en una, y conviene ejecutarlo con `OMP_NUM_THREADS=1`: sin eso, cada puntuación [ocupa todos los núcleos](https://github.com/GonxKZ/graphsentinel-temporal-graph-intelligence/issues/12) y tarda mucho más.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import synthetic_events
from graphsentinel.explain.cases import HistoryCase
from graphsentinel.explain.comparison import averages, measure, same_attempt
from graphsentinel.explain.rankers import RANKERS
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.releases import ReleasedModel
from graphsentinel.walkthrough import learn, release, score

data = synthetic_events(SEED)
log, index, lesson = data.log, AccountIndex.build(data.log), learn(data.log)
with TemporaryDirectory() as folder:
    release(Path(folder) / "model", lesson, log)
    model = ReleasedModel.open(Path(folder) / "model")
scored, methods = score(lesson, log), {name: RANKERS.load(name) for name in RANKERS.names()}
measured = []
for seed, event in enumerate(scored.event[scored.probability >= model.manifest.policy.threshold].tolist()):
    case = HistoryCase.of(model, log.operation(event), index.view(int(log.time[event])), 20)
    truth = same_attempt(data.truth.attempts, event, case.events)
    if truth.any():
        measured += measure(case, methods, seed=seed, truth=truth)
for one in averages(measured):
    print(one.method, one.fewest, one.most, one.cases, one.right, one.found, one.fidelity, one.under_noise)
```

## Deriva

La referencia sale de días que el modelo puntuó sin haber aprendido de ellos. `reference` guarda entre qué valores se movieron, en tramos de seis horas, la media de la probabilidad, la parte que pasa del umbral y la parte de operaciones desconocidas o tardías. Mira todos los tramos, empiecen en el minuto que empiecen: así una ventana de esos mismos días no puede salirse.

La de otro día sí puede, aunque nada haya cambiado, y tanto menos cuantos más días tenga la referencia. Con mil operaciones al día, `test_drift.py` da un aviso en falso el 30 % de las veces con un día de referencia, el 12 % con dos, el 5 % con cuatro y el 2,5 % con ocho.

`compare` avisa cuando una ventana nueva se sale. La ventana tiene que durar lo mismo que los tramos, porque una más corta se mueve más por azar: de las sacadas de los propios días de la referencia de `test_drift.py` se salen el 19,3 % si son de una hora, el 5,7 % si son de tres y ninguna si son de seis. Las operaciones no dicen cuánto dura la ventana, que puede empezar o acabar sin ninguna. Lo dice quien la recorta, y `compare` rechaza cualquier otra duración.

De las operaciones desconocidas y tardías avisa solo si aumentan, y nunca por debajo del 1 %: una referencia hecha con un archivo no trae ninguna, y con un límite de cero avisaría la primera.

Las columnas no avisan. Para cada una se compara el reparto de la ventana, *q*, con el de la referencia, *p*, en diez tramos con el mismo número de casos (o uno por valor si hay veinte valores o menos), más uno para los que faltan:

```
PSI = Σ_j (q_j − p_j) · ln( q_j / p_j )        con medio caso más en cada tramo, a los dos lados
```

Los límites habituales de este índice, 0,10 y 0,25, no tienen en cuenta [cuántos datos hay][psi]. Aquí cada columna se compara consigo misma: `worst` es la mayor distancia entre un tramo de la referencia y los demás, y las columnas se enseñan ordenadas por cuánto lo superan. Si nada cambia, PSI / (1/N + 1/M) sigue una ji cuadrado con un grado menos que tramos, con *N* y *M* los tamaños de las dos muestras; `test_drift.py` lo comprueba con 400 simulaciones.

Que avise la puntuación y no las columnas tiene un apoyo en [Rabanser et al.][shift]: lo que mejor detecta los cambios es comparar las muestras después de pasarlas por un clasificador ya entrenado. Aun así, ninguna alarma sin etiquetas ve si ha cambiado lo que es blanqueo. Eso solo lo ve la auditoría.

## Auditoría

De las *R* operaciones que quedan por debajo del umbral se revisa una parte al azar, *m*. Con *h* ilícitas entre ellas y *D* confirmadas por encima, la sensibilidad (qué parte del blanqueo da alerta) está en:

```
p_inf = F⁻¹_Beta(h, m−h+1)(0,025)      p_sup = F⁻¹_Beta(h+1, m−h)(0,975)      (0 si h = 0; 1 si h = m)
sensibilidad ∈ [ D / (D + R·p_sup) ,  D / (D + R·p_inf) ]
```

Son los límites exactos de [Clopper y Pearson][exact] para *h*, llevados a la sensibilidad. Prometen contener la verdad 95 de cada 100 veces. El intervalo habitual, la estimación más y menos 1,96 errores típicos, promete lo mismo y no lo cumple, porque en una auditoría aparecen muy pocas ilícitas:

| Por debajo del umbral | Ilícitas entre ellas | Revisadas | Sensibilidad real | Acierta el exacto | Acierta el habitual | Intervalo exacto con el resultado mediano |
|---|---|---|---|---|---|---|
| 3.900 | 32 | 100 | 0,60 | 99,2 % | 56,6 % | de 0,18 a 0,98 |
| 3.900 | 32 | 400 | 0,60 | 98,7 % | 85,4 % | de 0,36 a 0,89 |
| 39.000 | 560 | 1.000 | 0,30 | 97,0 % | 94,1 % | de 0,21 a 0,45 |
| 478.000 | 192 | 1.000 | 0,60 | 99,2 % | 33,1 % | de 0,14 a 1,00 |
| 478.000 | 192 | 20.000 | 0,60 | 97,2 % | 90,0 % | de 0,43 a 0,78 |

`test_audit.py` saca la tabla sumando la probabilidad de cada resultado posible, sin sorteos. Las dos primeras filas tienen un tamaño parecido al de un paso de Elliptic, y las dos últimas, al de un día laborable de IBM. Con pocas revisiones el intervalo es cierto, pero no dice casi nada.

Un caso abierto o un «no lo sé» no es lícito ni ilícito. `audited_sensitivity` da dos cifras, una contándolos todos como lícitos y otra como ilícitos, y además `bounds`, que supone lo peor de cada lado: los dudosos de las alertas y los de la auditoría pueden caer en sentidos contrarios, y entonces la verdad se sale de las dos cifras. Con `bounds` no se sale, sea cual sea el veredicto que falta. `enough_for` compara su límite inferior con lo que se quiere asegurar.

Todas las operaciones por debajo del umbral tienen que haber tenido la misma probabilidad de ser auditadas. Si esa probabilidad cambia, se calcula cada periodo aparte. Y todo se mide contra lo que decidió quien revisa: si se equivoca, el intervalo no lo ve.

## Referencias

- K. Amara, R. Ying, Z. Zhang, Z. Han, Y. Shan, U. Brandes, S. Schemm y C. Zhang. [GraphFramEx: Towards Systematic Evaluation of Explainability Methods for Graph Neural Networks][framex], 2022.
- X. Zheng, F. Shirani, T. Wang, W. Cheng, Z. Chen, H. Chen, H. Wei y D. Luo. [Towards Robust Fidelity for Evaluating Explainability of Graph Neural Networks][robust], 2023.
- S. Azzolin, A. Longa, S. Teso y A. Passerini. [Reconsidering Faithfulness in Regular, Self-Explainable and Domain Invariant GNNs][faith], 2024.
- N. Potgieter, C. van Zyl, W. D. Schutte y F. Lombard. [The Population Resemblance Statistic: A Chi-Square Measure of Fit for Banking][psi], 2023.
- S. Rabanser, S. Günnemann y Z. C. Lipton. [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift][shift], 2019.
- C. J. Clopper y E. S. Pearson. [The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial][exact], 1934.

[framex]: https://arxiv.org/abs/2206.09677
[robust]: https://arxiv.org/abs/2310.01820
[faith]: https://arxiv.org/abs/2406.15156
[psi]: https://arxiv.org/abs/2307.11878
[shift]: https://arxiv.org/abs/1810.11953
[exact]: https://doi.org/10.1093/biomet/26.4.404
