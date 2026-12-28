# 0001. Dos mundos y un contrato

- Estado: aceptada, 28 de diciembre de 2026
- Código: `src/graphsentinel/contracts/`

## Contexto

El proyecto trabaja con dos conjuntos públicos que no se parecen. En Elliptic, cada transacción de Bitcoin aparece una sola vez, dentro de uno de 49 pasos sin hora, y lo que une a dos transacciones es que una gasta de la otra. En IBM AMLworld, las cuentas se repiten y cada operación entre ellas tiene su minuto.

Meterlos en un mismo tipo de grafo obligaría a mentir: habría que inventar una hora para Elliptic o perder las cuentas de IBM. Hacer dos proyectos separados duplicaría lo que más cuidado pide, que es comprobar que ningún modelo mira al futuro.

## Decisión

Hay dos tipos de datos, `TransactionGraph` y `EventLog`, y los dos cumplen un contrato corto, `World`: decir el instante y la clase de cada objetivo, elegir los de un intervalo y devolver el mundo tal como estaba en un instante.

Lo que se comparte solo conoce ese contrato:

- `Timing.cuts` dice hasta qué minuto o paso se puede mirar para decidir sobre cada objetivo. Ningún modelo lo calcula por su cuenta.
- `World.before` devuelve una copia sin nada posterior, tampoco en memoria.
- `Labels` guarda con cada clase el instante en que se supo, y quien aprende solo recibe las que ya se sabían al cerrar su ventana. Una clase desconocida no se convierte nunca en un número.
- Las pruebas de `tests/contract/` cambian el futuro, lo quitan y mienten sobre las clases que aún no se sabían, y exigen que las puntuaciones no se muevan.

Cada modelo declara en su `SPEC` para cuál de los dos está hecho.

## Consecuencias

- Un modelo no sirve para los dos mundos. Los que tienen versión en ambos son dos módulos que comparten sus piezas.
- Añadir otro mundo es escribir otro tipo que cumpla `World` y un generador sintético con el que comprobarlo. Sin el generador, la prueba de contrato falla y lo dice.
- Solo se sirve el de operaciones entre cuentas, porque en Elliptic no llega nada en vivo.

## Descartado

- **Un grafo único con tipos de nodo y de arista.** Es flexible, pero esconde justo lo que hay que vigilar: qué significa «antes» en cada caso.
- **Las estructuras de PyTorch Geometric como tipo común.** Obligarían a cargar PyTorch para servir un modelo de árboles.
