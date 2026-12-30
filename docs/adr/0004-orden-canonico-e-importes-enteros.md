# 0004. Orden canónico e importes enteros

- Estado: aceptada, 30 de diciembre de 2026
- Código: `src/graphsentinel/data/order.py`, `src/graphsentinel/data/ibm_files.py` y `src/graphsentinel/data/catalogue/ibm-aml.toml`

## Contexto

Los ficheros de IBM AMLworld dan la hora en minutos, y en un minuto caben cientos de operaciones. Algo tiene que decidir cuál va primero.

Lo más cómodo es dejar el orden del fichero, y es una trampa. El simulador escribe seguidas las operaciones de cada intento de blanqueo, de modo que dentro de un minuto suelen quedar delante. En los días 1 a 8 de HI-Small, ordenar las operaciones solo por su sitio en el minuto da una precisión media de 0,029. Si se baraja cada minuto, da 0,0011. Un modelo que reciba esa posición, o algo que dependa de ella, aprende cómo escribe el simulador.

Con los importes pasa algo parecido. Vienen con decimales, y una suma en coma flotante cambia según el orden de los sumandos. El entrenamiento y el servicio tienen que calcular las mismas columnas de historia, y una diferencia en la última cifra basta para que un árbol tome otra rama.

## Decisión

**El orden.** Las operaciones van por minuto y, dentro de él, por una huella BLAKE2b de 63 bits de todo lo que dice la fila menos su clase. Dos filas que dicen lo mismo tienen la misma huella. Entonces va delante la de blanqueo o la otra según el último bit de esa huella, que no sabe nada de la clase. En Elliptic, las transacciones de un paso van por la huella de su identificador. El identificador a secas no vale, porque las ilícitas tienden a tener los más altos de su paso. En los pasos 1 a 34, esa posición sola da una precisión media de 0,136. Con la huella da 0,119, dentro de lo que sale al azar: entre 0,111 y 0,122 en 200 intentos.

**Las cuentas** se numeran por banco y número. Numerarlas según aparecen volvería a copiar el orden del fichero.

**Los importes** se leen como texto y se guardan como enteros de la unidad más pequeña de su moneda: centavos, o millonésimas de bitcoin.

**El cambio a dólares** es uno por moneda y está escrito en el catálogo. Se obtiene dividiendo todos los centavos entre todas las unidades de las operaciones de los días 1 a 4 de HI-Small que cambian esa moneda por dólares, o dólares por ella. Son sumas de enteros, así que tampoco dependen del orden. `graphsentinel data prepare` repite la cuenta y se para si no sale lo mismo. Las demás variantes usan esos mismos cambios, con un margen del 0,01 %, para que un modelo de una pueda puntuar otra.

## Consecuencias

- La posición de una operación es su nombre en todo el sistema y no significa nada. Al barajar los ficheros enteros salen las mismas tablas, byte a byte.
- Nadie puede decir que una operación va antes que otra del mismo minuto. Los detectores solo miran los minutos anteriores.
- Las columnas del último importe de una cuenta sí notan el orden: si en ese último minuto hizo varias operaciones, se quedan con la que va detrás. Es arbitrario, pero siempre es la misma.
- Otra huella, o la misma con el texto escrito de otra manera, daría otro nombre a todas las operaciones. Quien la cambie tiene que subir `Manifest.version`, para que nadie lea las tablas viejas. Lo mismo si es el catálogo el que cambia las tablas, por ejemplo con otro último día o con otra columna entre las que Elliptic calculó más tarde: `prepare` no convierte dos veces los mismos ficheros.
- Una moneda que no se cambió por dólares en esos cuatro días no tiene precio, y su importe queda como desconocido.

## Descartado

- **Ordenar solo por hora.** Los empates se quedan como venían en el fichero.
- **Barajar con una semilla.** Quita la trampa, pero el resultado depende de cómo estuviera el fichero, y dos personas con las mismas filas en otro orden tendrían tablas distintas.
- **Deshacer los empates de filas iguales con otra huella que incluya la clase.** Vale igual, y obliga a calcular otra huella por fila cuando basta un bit de la que ya hay.
- **La mediana de los cambios que se ven en cada operación.** Con el bitcoin se equivoca en un 0,055 %, porque los importes pequeños están redondeados.
