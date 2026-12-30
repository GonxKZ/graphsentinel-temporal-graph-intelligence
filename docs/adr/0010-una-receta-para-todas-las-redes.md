# 0010. Una receta para todas las redes

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/nn/encoder.py`, `src/graphsentinel/nn/training.py`, `src/graphsentinel/detectors/transaction_network.py`

## Contexto

El proyecto pregunta cuánto ayuda el grafo a encontrar transacciones ilícitas, y con qué forma de leerlo. Hay seis candidatas: ninguna arista, GCN, GraphSAGE, GATv2, GIN y atención sobre las vecinas.

Pero una red tiene muchos más mandos que la capa: cuántas unidades, cuántas capas, qué normalización, cuánto dropout, con qué tasa aprende y cuándo se para. Si cada candidata trae los suyos, la tabla compara recetas y no capas. Y si cada una se ajusta por su cuenta, gana la que haya tenido más intentos.

## Decisión

- **Un bloque y una receta.** Todas usan `GraphRecipe`: 128 unidades, 2 capas, dropout 0,5, AdamW con tasa 0,003 y decaimiento 0,0005, gradiente recortado a 1 y 200 épocas. La capa es un parámetro, y cada una es un módulo de `nn/layers/`.
- **La ausencia de aristas es otra capa.** `none` pasa por el mismo bloque. Lo que una red gane sobre ella viene de las aristas.
- **La receta se ajusta una vez**, con `sage` y en la primera ventana de validación, con tantas pruebas como XGBoost. Lo que salga vale para todas las capas y todas las ventanas.
- **Épocas fijas.** Pararse cuando deja de mejorar la ventana que se evalúa es elegir el momento mirando la respuesta.
- **`LayerNorm` en cada transacción, y nunca una normalización por lotes**, que mezclaría un paso con los que vienen después. Tampoco la `LayerNorm` de PyTorch Geometric, que por defecto normaliza con todos los nodos.
- **`graph_autoencoder` usa la misma receta.** `ancestor_transformer` no pasa mensajes y se entrena por lotes, así que lleva la suya: 64 unidades, 2 capas, 4 cabezas, tasa 0,001 y 40 épocas.
- **La receta entera queda en el registro de cada entrenamiento**, también lo que no se puede elegir, como el optimizador o la precisión numérica.

## Consecuencias

- Una capa que necesite otra tasa saldrá peor de lo que podría. La tabla dirá cuál va mejor con esta receta, no cuál es la mejor posible.
- Una diferencia de una o dos centésimas entre capas no significa nada por sí sola. Para eso están las semillas y los intervalos.
- Añadir una capa es añadir un archivo. Las pruebas del gradiente, del recorte y del orden de los nodos la recorren si se apunta en `LAYER_NAMES`.
- Cambiar la receta obliga a repetir la tabla entera.

## Descartado

- **Ajustar cada capa por separado.** Multiplica por seis el gasto y, con solo cuatro ventanas, premia a la que haya tenido suerte.
- **Parar con una parte del entrenamiento.** Habría que apartar los últimos pasos, que son los que más se parecen a lo que viene.
- **La GAT original.** El orden que da a las vecinas es el mismo para todas las transacciones. GATv2 lo corrige con el mismo coste.
