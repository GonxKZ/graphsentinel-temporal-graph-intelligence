# Modelo de amenazas del servicio

Qué puede hacer contra el servicio quien tiene un token, quien envía operaciones falsas y quien puede escribir en su fichero; qué se lo impide hoy y qué no. Está hecho sobre el código del 30 de diciembre de 2026. Quien cambie una ruta, un permiso o lo que se guarda tiene que revisarlo en el mismo PR.

## En resumen

Sin un token no se entra, y no conocemos ninguna forma de leer una cuenta o de tocar una decisión desde fuera. El riesgo está en quien ya tiene algo:

- **Un token de `ingest` sirve para aprender el umbral y para ensuciar el historial.** Cada respuesta cuenta la puntuación entera, y una operación falsa no se puede retirar.
- **Un token robado vale hasta que alguien lo quita de la lista y reinicia.** No caduca, y viaja sin cifrar.
- **Quien pueda escribir en el fichero puede cambiar operaciones y análisis sin que nada lo note.** Las decisiones sí lo notan, si se guarda fuera su última huella.

## Qué abarca y qué se supone

Entran `service/`, `store/`, las órdenes `serve`, `store` y `tokens`, el `Dockerfile` y `compose.yaml`. Quedan fuera el CI y las dependencias, que están en [SECURITY.md](../../SECURITY.md), y engañar al modelo moviendo el dinero de otra manera, que es cuestión de lo bien que detecte y aún no se ha medido.

Nadie que opere el servicio ha confirmado estos supuestos, y de ellos depende el orden de la tabla:

1. El puerto solo se alcanza desde el propio equipo, como lo deja `compose.yaml`. Si se abre a una red, robar un token y saturar el servicio pasan a ser lo primero.
2. Quien envía es un solo sistema de una sola entidad. Si son varias, AM-09 deja de ser poca cosa.
3. Las cuentas son de personas reales. Con los datos sintéticos y los de IBM no lo son.

## Cómo es el sistema

Un proceso atiende HTTP, puntúa con un modelo que abre al arrancar y guarda todo en un fichero SQLite. El dibujo de [cómo entra una operación](servicio.md#qué-pasa-con-una-operación) enseña las piezas. Estas son las fronteras, los sitios donde algo pasa de unas manos a otras:

| De → a | Qué cruza | Cómo | Qué se comprueba |
|---|---|---|---|
| Quien llama → servicio | El token, operaciones, puntuaciones, decisiones | HTTP sin cifrar, solo en `127.0.0.1` | Permiso del token, tamaño del cuerpo (64 KB) y cada campo, incluidos los que sobran |
| Servicio → fichero | El historial entero, con números de cuenta | Disco del equipo | El fichero es solo de su usuario; los disparadores impiden modificar y borrar |
| Carpeta del modelo → servicio | Árboles y umbral | Ficheros, al arrancar | La huella SHA-256 de cada uno |
| Secretos → servicio | Huellas de los tokens y dos claves | Ficheros, al arrancar | Que existan, sean válidos y tengan 32 bytes o más las claves. Que la de auditoría sea la de siempre |
| Servicio → registro | Qué se pidió y cómo acabó | Salida del proceso | Nunca lleva cuentas, importes ni tokens |

## Qué hay que proteger

| Qué | Por qué importa | Qué no puede pasarle |
|---|---|---|
| Cuentas, importes y con quién opera cada una | Son datos de personas | Que los lea quien no debe |
| El historial | El modelo juzga cada operación por él | Que alguien lo cambie o lo llene de mentiras |
| Análisis y decisiones | Son la prueba de por qué se investigó a alguien | Que se cambien después |
| La puntuación de un caso a ciegas | Las auditorías solo miden algo si quien juzga no la conoce | Que se vea antes de decidir |
| El umbral y la clave de auditoría | Con ellos se sabe qué pasa sin que nadie mire | Que los conozca quien blanquea |
| Que el servicio responda | Mientras no lo hace, nadie puntúa | Que se pare |

## Quién ataca

Contamos con alguien que tiene un token legítimo o robado, con una persona que revisa y quiere hacer trampa, y con quien ha llegado a una copia del fichero. No contamos con quien ya manda en el equipo: puede cambiar el programa, y contra él solo sirve lo que se guarde en otro sitio. Quien blanquea no tiene token: sus operaciones llegan a través de su banco.

## Por dónde se entra

| Entrada | Quién llega | Dónde se atiende |
|---|---|---|
| `POST /v1/transactions` y `…/analyses` | `ingest` | `service/routes/transactions.py` |
| `GET /v1/transactions/…` y `/v1/accounts/…` | `read` | `service/cases.py`, `service/routes/accounts.py` |
| `/v1/cases/…` | `review` | `service/routes/cases.py` |
| `/healthz`, `/readyz` y `/openapi.json` | Cualquiera que alcance el puerto | `service/routes/health.py`, `service/app.py` |
| Configuración, lista de tokens, claves y carpeta del modelo | Quien administra | `service/app.py`, `service/security.py`, `releases.py` |
| `store import`, `backup` y `verify` | Quien administra | `commands/store.py` |

## Cómo se abusaría

1. **Tantear el umbral.** Con un token de `ingest`, alguien inventa una operación y lee su probabilidad. Cambia el importe, la hora o el número de pagos y repite hasta quedar por debajo. Después le da la receta a quien blanquea.
2. **Señalar a un inocente.** El mismo token envía pagos falsos entre una cuenta real y otras inventadas. El riesgo de esa cuenta sube, se abren casos con su nombre y nadie puede retirar las operaciones.
3. **Decidir sabiendo la respuesta.** Quien revisa consigue además un token de `ingest`, pide otro análisis de un caso a ciegas y recibe la puntuación que la ficha le esconde.
4. **Cambiar el pasado.** Alguien abre el fichero con otro programa, quita los disparadores y baja el importe de una operación. `store verify` lo da por bueno, porque solo las decisiones están selladas.
5. **Parar la entrada.** Un token cualquiera pide sin descanso, o alguien sin token abre muchas conexiones y no termina ninguna petición.

## Amenazas

| | Quién y qué hace | Qué lo frena hoy | Qué falta | Cómo se vería | Probabilidad | Daño | Prioridad |
|---|---|---|---|---|---|---|---|
| **AM-01** | Con `ingest`, envía variantes de una operación y aprende el umbral | Todo queda guardado, y el registro dice qué token envió cada una. Una parte de lo que no llega al umbral se audita al azar, y sin la clave nadie puede elegir un identificador que se libre | No hay cuota por token, y la respuesta lo cuenta todo: probabilidad, semillas y columnas. En `withheld` y en `events` dice además cuántas de las anteriores esperan una revisión a ciegas, y así sabe cuáles ha elegido el sorteo | Un token con muchas operaciones entre cuentas sin pasado | Media | Alto | **Alta** |
| **AM-02** | Con `ingest`, mete operaciones falsas entre cuentas reales | Un identificador ya usado con otro contenido da 409. Decide una persona | No se puede anular una operación, y la tabla no guarda quién la envió: solo el registro | Buscar en el registro las del token (abajo) | Media | Alto | **Alta** |
| **AM-03** | Roba un token | El servicio guarda la huella y no el token. Escucha solo en el equipo. Cada token puede llevar solo los permisos que necesita | No caduca, quitarlo exige reiniciar, y sin TLS se lee en la red | Muchos 401 seguidos, u horas raras en un token | Media | Alto | **Alta** |
| **AM-04** | Escribe en el fichero y cambia operaciones, análisis o decisiones | El fichero es solo de su usuario. Las decisiones forman una cadena, y `verify --expect` la compara con una huella guardada fuera | Operaciones y análisis no están sellados | Comparar con una copia anterior | Baja | Alto | **Media** |
| **AM-05** | Quien revisa averigua la puntuación de un caso a ciegas | Ningún token puede tener `ingest` y `review`. Una prueba recorre todas las rutas de lectura y exige que no digan nada | Una persona puede tener dos tokens, o un cómplice con `ingest`: él sí recibe la puntuación, y sabe qué casos son a ciegas | Un `POST …/analyses` sobre una operación con el caso abierto. El registro lleva su número | Media | Medio | **Media** |
| **AM-06** | Satura el servicio o llena el disco | 64 KB por petición, 1 GB de memoria y 128 hilos en Compose, donde caben las cuarenta peticiones que atiende a la vez. Las explicaciones van de una en una en un hilo aparte, y quien espera la suya no quita sitio a los demás. Sin disco responde 503. Lo confirmado no se pierde y el reenvío no duplica | No hay cuotas: quien lee muchas operaciones sin explicar retrasa las explicaciones de los demás. El cuerpo se lee antes de mirar el token. Una petición que no termina no se corta nunca: esperamos 45 segundos y seguía abierta. El fichero crece sin límite | Duración de las peticiones y espacio libre | Media | Medio | **Media** |
| **AM-07** | Con `read` o `review`, curiosea en cuentas que no le tocan | Hace falta un token, y el registro cuenta sus peticiones | El registro no dice qué cuenta miró, a propósito, para no guardar datos de personas en otro sitio | Muchas peticiones a `/v1/accounts/{bank}/{number}` de un mismo token | Media | Medio | **Media** |
| **AM-08** | Cambia el modelo por otro que no avisa | Con un byte cambiado no se abre. Un nombre de versión que ya significó otro modelo se rechaza | La huella no dice quién lo hizo, y con otro nombre entra. En Compose el modelo está en el mismo volumen que el servicio puede escribir | La tabla `model_release` guarda cada modelo usado | Baja | Alto | **Media** |
| **AM-09** | Un remitente adivina el identificador de una operación de otro y pide su análisis | Nunca recibe los números de cuenta | Los tokens de `ingest` no están separados entre sí. De las columnas del análisis sale el importe, que va en logaritmo, y cuánto se mueven las dos cuentas | Un token que analiza operaciones que no envió | Baja | Medio | **Baja** |

La prioridad junta probabilidad y daño. Sería **crítica** cualquier forma de entrar sin token, de leer cuentas con uno de `ingest` o de que se abriera un modelo alterado: hoy no conocemos ninguna, y si aparece va antes que todo lo demás. Es **alta** cuando basta una credencial para hacer un daño que no se deshace; **media**, cuando hace falta además acceso al equipo o un cómplice, o el daño se repara; y **baja**, cuando depende de un supuesto que hoy no se cumple.

### Qué operaciones envió un token

Cada línea del registro que recibe una operación lleva el nombre del token y `operation`, su número de llegada, también si el modelo falló y respondió 503. Las de `POST …/analyses` lo llevan igual. Con esos números se encuentran en la columna `seq` de la tabla `tx`. Por eso el registro hay que guardarlo fuera del contenedor, que lo pierde cuando se borra.

## Qué recomendamos

Por orden, para quien lo ponga en marcha con datos reales:

1. Delante, un proxy con TLS que limite las peticiones por token y corte las que tardan. Quita la mayor parte de AM-03 y AM-06, y encarece AM-01.
2. Una copia diaria y la última huella de las decisiones en otro equipo, con otros permisos (AM-04).
3. El registro, también fuera (AM-01, AM-02 y AM-05).
4. El disco cifrado. El fichero y sus copias guardan los números de cuenta tal como llegan.
5. La carpeta del modelo en un volumen aparte que el servicio solo pueda leer (AM-08).

Y en el programa, por hacer: quién envió cada operación dentro de la propia tabla, una forma de anularla, tokens que caduquen y una respuesta para `ingest` sin la puntuación cuando quien envía no la necesita.

## Dónde mirar al revisar un cambio

| Archivo | Por qué | Amenazas |
|---|---|---|
| `src/graphsentinel/service/security.py` | Decide quién entra y para qué | AM-01, AM-03, AM-05, AM-09 |
| `src/graphsentinel/service/cases.py` | Único sitio que esconde los casos a ciegas | AM-05 |
| `src/graphsentinel/store/operations.py`, `scored` | Deja las puntuaciones a ciegas fuera de los riesgos de los demás | AM-05 |
| `src/graphsentinel/service/app.py`, `Envelope` | Pone el límite de tamaño y escribe el registro | AM-06, AM-07 |
| `src/graphsentinel/service/turns.py` | Calcula las explicaciones sin ocupar los hilos de las peticiones | AM-06 |
| `src/graphsentinel/store/schema.py` | Tablas, disparadores y ajustes de cada conexión | AM-04 |
| `src/graphsentinel/store/reviews.py`, `seals` | La cadena de decisiones | AM-04 |
| `src/graphsentinel/releases.py` | No abre un modelo alterado | AM-08 |
| `compose.yaml` y `Dockerfile` | Lo que podría tocar un proceso comprometido | AM-06, AM-08 |

Las pruebas que vigilan esto son `tests/contract/test_http_api.py` (permisos, entradas absurdas y casos a ciegas), `tests/unit/service/test_security.py`, `tests/unit/store/test_reviews.py` y `tests/integration/test_service_compose.py`. La última comprueba desde dentro del contenedor que no hay permisos especiales y que ni la raíz ni el programa se pueden modificar.
