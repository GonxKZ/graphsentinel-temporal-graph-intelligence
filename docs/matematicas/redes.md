# Redes de transacciones

Qué calcula cada red de `src/graphsentinel/nn/`, qué función lo hace y qué prueba lo comprueba. Las pruebas están en `tests/unit/nn/`. Por qué todas comparten receta se cuenta en el [ADR 0010](../adr/0010-una-receta-para-todas-las-redes.md).

## El grafo

Cada paso de tiempo es un grafo aparte: ninguna arista une dos pasos. La arista `u → v` dice que `v` gasta una salida de `u`. En el código, `u` es `spent` y `v` es `spender`.

```
N⁻(v) = { u : u → v }     de quién gasta v     se sabe cuando v llega
N⁺(v) = { w : v → w }     quién gasta de v     se sabe después
```

A la llegada los mensajes solo siguen al dinero, de `u` a `v`: tras varias capas, `v` ha leído a sus antepasados y a nadie más. Al cierre van en los dos sentidos.

Las columnas entran normalizadas con las transacciones del entrenamiento (`Scaling`):

```
z = (x − μ) / σ          x' = signo(z) · ln(1 + |z|)
```

El logaritmo encoge las colas. Un nulo se queda en 0, que es la media, y la columna que tuvo alguno en el entrenamiento trae otra al lado que dice dónde estaban.

## El bloque común

```
h⁰_v    = ReLU( W x'_v + b )
hˡ_v    = hˡ⁻¹_v + Dropout( ReLU( LayerNorm( entraₗ(hˡ⁻¹)_v + saleₗ(hˡ⁻¹)_v ) ) )
logit_v = aᵀ hᴸ_v + c
```

`entra` lee a N⁻(v) y `sale` a N⁺(v), cada una con sus pesos, como en [Dir-GNN][dirgnn]. A la llegada no hay `sale`. El *logit* es la puntuación antes de pasarla a probabilidad, y el *dropout* borra números al azar, solo mientras aprende. Lo programan `TransactionEncoder` y `TransactionClassifier`, en `encoder.py`.

`LayerNorm` normaliza cada vector consigo mismo. Una normalización por lotes usaría la media de todas las transacciones presentes, también las de pasos posteriores, y aprender del paso 5 dependería de si el 6 está cargado. `test_layers.py` compara el gradiente con el grafo hasta un paso y con otros detrás: difieren en menos de 10⁻¹², y la prueba cae si se mete a propósito una normalización por lotes.

## Qué calcula cada capa

`N(v)` es N⁻(v) o N⁺(v), según el sentido, y `g_v` cuántas hay. Las mayúsculas son matrices que se aprenden, y `MLP` son dos de ellas con una ReLU en medio.

```
none          W h_v + b

gcn           Σ_{u ∈ N(v) ∪ {v}}  W h_u / √( (1 + g_u)(1 + g_v) )  +  b

sage          W₁ h_v  +  W₂ · media_{u ∈ N(v)} h_u  +  b

gin           MLP( (1 + ε) h_v  +  Σ_{u ∈ N(v)} h_u )

gatv2         Σ_{u ∈ N(v) ∪ {v}}  α_vu W₁ h_u  +  b
              α_vu = softmax_u( aᵀ LeakyReLU( W₁ h_u + W₂ h_v ) )

transformer   β r_v + (1 − β) m_v         r_v = R h_v       m_v = Σ_{u ∈ N(v)}  α_vu V h_u
              α_vu = softmax_u( (Q h_v)ᵀ (K h_u) / √d )     β = σ( wᵀ [ m_v ‖ r_v ‖ m_v − r_v ] )
```

| Capa | En qué se distingue |
|---|---|
| `none` | No mira a nadie. Es el mismo bloque sin aristas, y las demás tienen que ganarle |
| `gcn` ([Kipf y Welling][gcn]) | Usa la misma matriz para la transacción y para sus vecinas: después de sumar ya no las distingue |
| `sage` ([Hamilton et al.][sage]) | Separa lo propio de lo ajeno. La media no sabe cuántas vecinas hay |
| `gin` ([Xu et al.][gin]) | La suma sí las cuenta. Sus autores muestran estructuras sencillas que las dos anteriores confunden |
| `gatv2` ([Brody et al.][gatv2]) | Lo que pesa cada vecina depende de ella y de `v`. En la GAT original, el orden de las vecinas es el mismo para cualquier `v` |
| `transformer` ([Shi et al.][unimp]) | Atención con preguntas y claves. β decide cuánto se queda de sí misma |

Las dos últimas reparten el vector entre cuatro cabezas de tamaño *d*, cada una con sus pesos, y juntan los resultados. `test_formulas.py` escribe estas fórmulas con matrices enteras y las compara con cada capa.

## Aprender con una parte del grafo

La pérdida solo lee el logit de las transacciones con clase. Tras *L* capas, ese logit depende de quienes están a *L* saltos o menos:

```
V_L = las que tienen clase
V_{l−1} = V_l ∪ { u : u → v, v ∈ V_l }          al cierre, también { w : v → w, v ∈ V_l }
```

`trim` se queda con V₀ y con las aristas que llevan un mensaje a alguien de V₁. Lo demás no aparece en ningún logit que se use, así que el gradiente es el mismo. La GCN es un caso aparte: divide por *g*, que cuenta todas las aristas. Por eso `trim` apunta cuántas le quita a cada transacción y la capa las suma. `test_trimming.py` lo comprueba con las seis capas, con una, dos y tres, y en los dos momentos.

## Pérdidas

*K* son las transacciones cuya clase se sabía a tiempo, `y = 1` si es ilícita y `p = σ(logit)`. Las demás siguen en el grafo, pero su clase no se lee nunca.

```
entropía cruzada    − media_{v ∈ K} [ w · y_v ln p_v + (1 − y_v) ln(1 − p_v) ]
focal               − media_{v ∈ K} a_v (1 − q_v)^γ ln q_v
```

En la focal ([Lin et al.][focal]), `q` es lo que la red da a la clase verdadera, `a` vale α en las ilícitas y 1 − α en las demás, con γ = 2 y α = 0,25.

**El peso se puede deshacer.** Por defecto `w = 1`. Con `weighted` es el número de lícitas por cada ilícita, y con `root_weighted`, su raíz. En un grupo de transacciones iguales, con una proporción *p* de ilícitas, la pérdida es mínima en el valor *q* que cumple:

```
w p / q = (1 − p) / (1 − q)     ⟹     q / (1 − q) = w · p / (1 − p)     ⟹     logit p = logit q − ln w
```

Es un cambio de proporción entre clases, como los que estudia [Elkan][elkan]. El detector suma `−ln w` (`correction`) y las probabilidades vuelven a su sitio. `test_losses.py` parte de tres grupos con su proporción conocida y recupera sus logits. En la focal, el factor (1 − q)^γ cambia con *q*, y ninguna constante lo deshace: hay que calibrar después.

**Una tarea más.** `L = L_clase + λ · L_tarea`. Con λ = 0 la segunda ni se calcula ni sortea nada, y los pesos salen iguales bit a bit que sin ella.

## Qué pasa al apilar capas

Se mide dentro de cada paso y se hace la media de los pasos, porque no se tocan. Cada entrenamiento guarda estas medidas en `FitReport.diagnostics`, y las calcula `depth.py`.

**Los vectores de las vecinas se igualan** (sobresuavizado):

```
E(H) = Σ_{u → v} ‖ h_u / √(1 + d_u) − h_v / √(1 + d_v) ‖²  /  Σ_v ‖ h_v ‖²      d: vecinas, en los dos sentidos
R(H) = exp( − Σ_k q_k ln q_k )        q_k = s_k / Σ s                           s: valores singulares de H centrada
```

- `E` es la energía de Dirichlet, que [Rusch et al.][rusch] prefieren a la distancia media de cosenos. Cerca de 0, las vecinas son iguales. Va dividida por el tamaño de los vectores: si no, encogerlos todos parecería igualarlos ([Arnaiz-Rodriguez y Errica][arnaiz]).
- `R` es el rango efectivo ([Roy y Vetterli][roy]): en cuántas direcciones varían de verdad los vectores. Vale 1 si todos caen en una recta.

Un ejemplo a mano. La transacción 2 gasta de 0 y de 1, y la 3 de la 2. Tienen 1, 1, 3 y 1 vecinas:

```
H = (1, 0)  (0, 1)  (1, 1)  (0, 0)          divididos por √(1 + d):  (1/√2, 0)  (0, 1/√2)  (½, ½)  (0, 0)
E = [ (1 − 1/√2) + (1 − 1/√2) + ½ ] / (1 + 1 + 2 + 0) = 0,271

H = (2, 0)  (−2, 0)  (0, 1)  (0, −1)        valores singulares 2√2 y √2:  q = ⅔, ⅓
R = exp( −⅔ ln ⅔ − ⅓ ln ⅓ ) = 3 / 2^(2/3) = 1,89
```

`test_depth.py` comprueba estos dos y otros.

**Lo lejano no llega** (cuello de botella): lo que viene de muchas transacciones tiene que caber en un vector de tamaño fijo ([Alon y Yahav][alon]). Se mide con el jacobiano, como [Topping et al.][topping] y [Di Giovanni et al.][digiovanni]: cuánto se mueve la salida al mover las columnas de quien está a *k* saltos.

```
J_k = media ‖ ∂ logit_v / ∂ x'_u ‖        sobre las parejas con u a k saltos de v,  k = 0, 1, 2, 3
```

`influence` elige cuatro transacciones con vecinas en cada paso. Como los pasos no se tocan, un solo recorrido hacia atrás sirve para una de cada paso. Con dos capas, `J₃` es exactamente 0.

## Aprender las aristas

El autocodificador de grafos ([Kipf y Welling][vgae]) aprende sin clases: da a cada transacción un vector *z* y con él distingue las aristas de las demás parejas. El original usa `z_uᵀ z_v`, que vale lo mismo para `u → v` que para `v → u`. Aquí hay una matriz en medio (`EdgeDecoder`):

```
P(u → v) = σ( z_uᵀ W z_v )
L = entropía cruzada entre las aristas y otras tantas parejas sorteadas
```

Por cada arista se sortea una pareja de su mismo paso, y se tira si resulta ser otra arista (`unrelated`). En la versión variacional, *z* no es fijo: se sortea de una normal con media μ y desviación σ, que salen de `h_v`, y se paga lo que esa normal se aparta de N(0, 1):

```
KL_v = ½ Σ_i ( μ_i² + σ_i² − 1 − ln σ_i² )
```

En un paso de *n* transacciones hay n² parejas, y la cota que maximiza el autocodificador variacional es `Σ_parejas ln P − Σ_v KL_v`. Repartida entre las n² parejas queda el error medio de una pareja más `media(KL) / n`, y ese es el peso que lleva. El error medio se estima con la muestra de antes, en la que hay tantas aristas como parejas sueltas.

**Las respuestas se tapan.** En Elliptic, las columnas f95 a f130 resumen las transacciones de las que se gasta. Si solo es una, algunas son una copia exacta de las suyas, y para acertar la arista bastaría con comparar números. `without_answers` las pone a cero en estas tareas. Cuáles son lo dice el parámetro `about_spent`.

**Lo que no sabe reconstruir.** `graph_autoencoder` puntúa cada transacción con lo que le cuesta:

```
r_v = media_{aristas de v} ( − ln P )  +  media_{o ∈ O} ( − ln(1 − P(o → v)) )
```

Aquí el autocodificador original no sirve tal cual. Si `h_v` ya ha leído la arista `u → v`, reconstruirla es fácil, por rara que sea: con un pago fuera de sitio de cada ocho, sus puntuaciones apenas lo distinguían del azar. Dos cambios lo arreglan:

- **En cada época se esconde la mitad de las aristas**, y solo se le pregunta por esas (`masked`). Es la idea de [MaskGAE][maskgae]. Con `masked = 0` queda el original.
- **Al puntuar no lee ninguna.** La pregunta pasa a ser si una transacción como `v` gastaría de una como `u`, a la vista de sus columnas.

`test_graph_autoencoder.py` siembra pagos que van a un grupo equivocado y comprueba que suben al principio de la lista.

*O* son 256 transacciones del entrenamiento, siempre las mismas. Son de otros pasos, así que ninguna de esas parejas es una arista. Compararla con las de su propio paso no vale a la llegada, porque aún no se sabe cuáles habrá. A la llegada solo cuentan las aristas de N⁻(v); al cierre, todas, y las parejas se miran en los dos sentidos.

Para saber si ha aprendido algo se aparta una de cada diez aristas antes de empezar. `held_out_ranking` dice cada cuánto una de ellas saca más que una pareja sorteada: 0,5 es el azar. Es el área bajo la curva ROC. Un error alto señala lo raro, y lo raro no tiene por qué ser ilícito.

## El transformer de antepasados

`ancestor_transformer` no pasa mensajes. Convierte cada transacción en una secuencia: ella misma, hasta 32 antepasados del más cercano al más lejano y, al cierre, hasta 32 descendientes. [Luo et al.][luo] limitan así la atención en un grafo sin ciclos, de cada nodo a los que alcanza y a los que lo alcanzan. Aquí hay además un tope, para que la secuencia tenga una longitud fija.

```
e_i = W x'_i + b + p[ saltos, sentido ]
e  ← e + Dropout( Atención( LayerNorm(e) ) )
e  ← e + Dropout( MLP( LayerNorm(e) ) )                      las dos líneas, una vez por capa
logit_v = aᵀ LayerNorm(e_v) + c
```

`p` es un vector aprendido para cada distancia y sentido; desde 15 saltos comparten el mismo. La atención no sabe en qué orden va la secuencia, solo conoce `p`: dos antepasados a la misma distancia se pueden intercambiar. Si no caben todos los de una misma distancia, entran los primeros según el orden de los datos.

`relatives` busca las secuencias de todas las transacciones a la vez, un salto en cada vuelta. `test_ancestor_transformer.py` la compara con un recorrido escrito paso a paso.

## Repetir un entrenamiento

`seeded` fija la semilla y activa `torch.use_deterministic_algorithms(True)`, con el que PyTorch se niega a usar una operación que no dé siempre lo mismo. CUDA necesita además `CUBLAS_WORKSPACE_CONFIG=:4096:8`. En el mismo equipo, la misma semilla da los mismos pesos, bit a bit. La CPU y la GPU no aprenden los mismos, porque cada una sortea el dropout a su manera; con unos pesos ya aprendidos, sus puntuaciones se distinguen en menos de una diezmilésima. Lo comprueba `test_on_the_gpu.py`, que solo se ejecuta donde hay una tarjeta.

[dirgnn]: https://arxiv.org/abs/2305.10498
[gcn]: https://arxiv.org/abs/1609.02907
[sage]: https://arxiv.org/abs/1706.02216
[gin]: https://arxiv.org/abs/1810.00826
[gatv2]: https://arxiv.org/abs/2105.14491
[unimp]: https://arxiv.org/abs/2009.03509
[focal]: https://arxiv.org/abs/1708.02002
[elkan]: https://cseweb.ucsd.edu/~elkan/rescale.pdf
[rusch]: https://arxiv.org/abs/2303.10993
[arnaiz]: https://arxiv.org/abs/2505.15547
[roy]: https://www.eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf
[alon]: https://arxiv.org/abs/2006.05205
[topping]: https://arxiv.org/abs/2111.14522
[digiovanni]: https://arxiv.org/abs/2302.02941
[vgae]: https://arxiv.org/abs/1611.07308
[maskgae]: https://arxiv.org/abs/2205.10053
[luo]: https://arxiv.org/abs/2210.13148
