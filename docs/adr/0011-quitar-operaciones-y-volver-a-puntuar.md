# 0011. Una explicación quita operaciones del pasado y vuelve a puntuar

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/explain/`

## Contexto

Quien revisa una alerta mira operaciones, no columnas. El [reparto exacto de TreeSHAP](https://arxiv.org/abs/1802.03888) dice que «los envíos de las últimas 24 horas» suman tanto al logit, pero no qué envíos fueron. Además, el servicio tiene que poder explicar igual un modelo de árboles y una red, y una explicación guardada tiene que salir otra vez igual meses después.

Los métodos que miran dentro de una red no cumplen lo segundo, y algunos tampoco lo tercero: GNNExplainer aprende una máscara que [empieza al azar](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/explain/algorithm/gnn_explainer.html). La literatura avisa además de que [muchos no señalan mejor que el azar](https://arxiv.org/abs/2309.16223).

## Decisión

Lo que se sirve es **oclusión exacta**. Se toman las 20 últimas operaciones de cada cuenta, se quita una, se rehace la historia como si no hubiera ocurrido, se vuelve a puntuar y se anota cuánto ha cambiado la probabilidad. Así con todas. No hay azar ni parámetros, y el modelo solo se usa por fuera, a través de `Scorer`.

Con la lista van tres cosas que dicen cuánto fiarse de ella:

- **Si el historial contó.** Un cambio cuenta si mueve la probabilidad 0,05 o más o si, por pequeño que sea, decide que haya alerta o que no la haya. Cuando ninguna operación cuenta, ni sola ni junto a las demás, la nota `history_hardly_counts` lo dice y la orden `explain` no enseña ninguna lista. Otras dos notas avisan de que las operaciones solo cuentan juntas o de que pesó algo que no está en la lista.
- **La fidelidad** de las cinco primeras: qué pasa sin ellas y qué pasa solo con ellas.
- **La estabilidad**: cuánto coinciden esas cinco con las que saldrían si los importes y las horas cambian un poco.

El contrafactual quita, de mayor a menor efecto, las operaciones que subían la probabilidad hasta que deja de haber alerta. Después vuelve a poner las que no hacían falta, así que las que quedan son todas necesarias.

**La historia se lee una vez.** Explicar una operación pregunta por casi el mismo pasado más de cien veces. `EditedPast` guarda cada respuesta del historial y la corrige en memoria para las operaciones quitadas: resta de los totales, busca la anterior, y pregunta por una pareja solo si puede haber desaparecido. Da lo mismo que `HistoryView.without`, y una prueba lo compara con historias en las que de verdad no ocurrió.

**Los demás métodos usan el mismo contrato.** Un `Case` dice qué se puede quitar y puntúa cualquier subconjunto; un `RANKER` ordena las operaciones candidatas. `comparison.py` hace que todos marquen el mismo número, en los mismos casos y con los mismos sorteos.

## Consecuencias

- El coste crece con el número de operaciones candidatas, como mucho 40. En nueve alertas sintéticas tomadas a intervalos iguales, explicar una pide 175 puntuaciones de mediana, con 23 candidatas, y 247 la que más. Dos de cada tres son para la estabilidad.
- `HistoryCase.probabilities` recibe todos los subconjuntos en una llamada, pero `Scorer` solo sabe puntuar de uno en uno. Un modelo que puntúe un lote de una vez abarata la explicación sin tocar nada de `explain/`.
- Quitar de una en una no ve a dos operaciones que se tapan la una a la otra, ni a muchas que cuentan por cuántas son. En 16 de las 133 alertas sintéticas ninguna sube por sí sola la probabilidad más de 0,018, y no hay contrafactual; en 15 de ellas la alerta desaparece al quitarlas todas. La nota `events_count_only_together` lo dice.
- Una operación más antigua que las 20 últimas, o de una cuenta consigo misma, cuenta en las columnas y no sale en la lista. La nota `other_history_counts` avisa cuando pesa.
- Quitar operaciones enseña al modelo pasados que no ha visto. Por eso la fidelidad lleva también la versión que quita solo una de cada diez.
- Una explicación fiel dice qué usó el modelo. No dice que acierte.

## Descartado

- **Servir GNNExplainer, saliencia o gradientes integrados.** Solo valen para redes, y el primero cambia con la semilla. Se comparan con la oclusión en los experimentos.
- **Valores de Shapley por operación.** Exactos, piden puntuar 2ⁿ subconjuntos; por sorteo, cambian al repetirlos.
- **Presentar los pesos de atención como explicación.** Dicen a qué se miró, no qué habría cambiado sin ello.
- **Decidir si el historial contó solo por cuánto mueve la probabilidad.** Si dejar escapar un blanqueo costara lo mismo que cincuenta revisiones inútiles, el umbral bajaría a 0,020 y habría 497 alertas sintéticas. En 297 nada mueve la probabilidad 0,05, y sin el historial no habría ninguna de esas 297. En 27 ni siquiera hay un contrafactual que lo diga.
- **Buscar el contrafactual volviendo a medir los efectos después de cada retirada.** De los 16 que faltan en los datos sintéticos encuentra uno, y lleva una operación que por sí sola no subía la probabilidad. Costaría entender que quitarla ayude, y hay que puntuar muchas más veces.
- **Volver a leer el historial por cada operación quitada.** Es lo más corto de escribir y multiplica las consultas: en esas nueve alertas, y sin contar la estabilidad, 3.350 lecturas de mediana en vez de 105.
