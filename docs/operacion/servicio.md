# El servicio

Recibe operaciones por HTTP, puntúa cada una con lo que había pasado antes y abre un caso cuando una persona tiene que mirarla. Esta página cuenta cómo arrancarlo, cómo se le habla, cómo se cuida y qué no hace.

Hoy solo tiene un modelo, el que la demostración entrena con [datos inventados](../datos/sinteticos.md). Sirve para probar el servicio, no para encontrar blanqueo.

## Arrancarlo

### Con Compose

Hace falta Docker, y todo se hace desde la carpeta del repositorio. Primero, los secretos, que Git ignora:

```bash
docker compose build demo
mkdir -m 700 secrets
openssl rand -hex 32 > secrets/audit.key
openssl rand -hex 32 > secrets/session.key
crear() { docker compose run --rm --user "$(id -u):$(id -g)" --volume ./secrets:/secrets \
  demo tokens create /secrets/tokens.toml "$@"; }
BANCO=$(crear --name banco --permission ingest)
ANA=$(crear --name ana --permission read --permission review)
chmod 644 secrets/*
```

Cada token se enseña una sola vez, y aquí se quedan en dos variables. El contenedor lee los secretos con un usuario que no es el tuyo: por eso los ficheros se pueden leer y lo que está cerrado es la carpeta.

Después, el modelo, un historial del que partir y el servicio:

```bash
docker compose run --rm service demo --release /data/releases/synthetic
docker compose run --rm service store import /data/store/service.sqlite3 \
  --release /data/releases/synthetic --data synthetic_events --until 2023-11-22T19:08
docker compose up --detach --wait service
```

Escucha en `http://127.0.0.1:8000`, y solo se llega desde el propio equipo. Tres variables cambian el puerto (`GRAPHSENTINEL_PORT`), la carpeta de los secretos (`GRAPHSENTINEL_SECRETS`) y el fichero de configuración (`GRAPHSENTINEL_CONFIG`). `docker compose stop service` lo para, y `docker compose --profile service down` quita además el contenedor; los datos se quedan en su volumen.

### Sin contenedor

Con el programa [instalado](../../README.md#probarlo) y las dos claves hechas como arriba:

```bash
gs() { uv run --no-sync graphsentinel "$@"; }
BANCO=$(gs tokens create secrets/tokens.toml --name banco --permission ingest)
ANA=$(gs tokens create secrets/tokens.toml --name ana --permission read --permission review)
gs demo --release data/releases/synthetic
gs store import data/store/service.sqlite3 \
  --release data/releases/synthetic --data synthetic_events --until 2023-11-22T19:08
gs serve --config config/service.example.toml
```

Ese fichero de configuración explica cada ajuste. El servicio no empieza a escuchar si algo no cuadra, y lo dice en una línea: un secreto que falta, un modelo con un byte cambiado, unos sorteos hechos con otra clave o una versión de SQLite que podría estropear el fichero.

## Enviar una operación

Esta es la alerta que enseña la demostración:

```bash
curl http://127.0.0.1:8000/v1/transactions -H "Authorization: Bearer $BANCO" --json '{
  "tx_id": "synthetic-017946",
  "event_time": "2023-11-22T19:08:00Z",
  "payer": {"bank": 1, "number": "S001576"},
  "payee": {"bank": 6, "number": "S001931"},
  "amount_paid": 25859, "currency_paid": "B",
  "amount_received": 25859, "currency_received": "B",
  "payment_format": "Y"
}'
```

Responde con un 201 y el análisis. Aquí va resumido y con menos decimales:

```json
{
  "analysis_id": 1, "tx_id": "synthetic-017946", "model_version": "synthetic-1",
  "cut": "2023-11-22T19:08:00Z", "graph_seq": 17947,
  "context": {"events": 10, "truncated": false},
  "result": {
    "probability": 0.788, "alert": true, "interval": [0.683, 0.830], "warnings": [],
    "signals": {"payer": {"risk": 0.006, "events": 0}, "payee": {"risk": 0.006, "events": 0}},
    "explanation": null
  }
}
```

Es la misma probabilidad que da la demostración, porque el modelo lee del fichero el mismo pasado. Ha pasado el umbral, así que se abre un caso y la explicación se calcula aparte. Un momento después está en `GET /v1/transactions/synthetic-017946`, con el token de Ana: la operación que más pesó es `synthetic-017716`, y sin ella no habría alerta.

Los campos que se envían:

- Los importes son enteros, en la unidad más pequeña de su moneda: 25859 son 258,59 B.
- `event_time` lleva zona horaria y no puede estar más de cinco minutos en el futuro.
- `tx_id` lo pone quien envía, y no puede repetirse. Admite letras, cifras y `. _ ~ : -`, hasta cien caracteres. Los números de cuenta siguen la misma regla.
- Una moneda o una forma de pago que el modelo no conoce se acepta, con un aviso en `warnings`.

### Qué pasa con una operación

![Pasos de una operación, desde que llega hasta que se guarda su explicación](../diagramas/entrada-de-una-operacion.svg)

La operación, su análisis y su caso se guardan juntos o no se guarda nada. Cuando llega el 201 ya están en el disco.

- **El modelo ve lo que ocurrió antes de ese minuto**, entre lo que ya había llegado. Lo del mismo minuto queda fuera, porque no se sabe qué fue antes. Cada análisis guarda los dos límites, `cut` y `graph_seq`, y con ellos se puede volver a leer lo que vio.
- **Repetir un envío no duplica nada.** La misma operación recibe un 200 con su primer análisis. Otra distinta con el mismo identificador, un 409.
- **Si el modelo falla, responde 503** y la operación queda guardada. Hay que volver a enviarla: sale el análisis que habría salido entonces, aunque hayan llegado otras. Solo cambia una cosa: si entre medias alguien decide un caso a ciegas de sus cuentas, el riesgo ya lo cuenta.
- **Una que llega tarde no cambia lo ya dicho.** `POST …/analyses` pide otro análisis con todo lo que ha llegado. El primero se queda, y es el que cuenta en el riesgo de las cuentas. Por eso, si la operación no tenía ninguno, porque es del historial o porque el modelo falló, antes se hace el de su llegada.
- **La explicación se calcula aparte**, si se ha abierto un caso. La de cualquier otra operación espera a que alguien la lea, y esa primera lectura tarda más. Se hacen de una en una y van delante las que alguien está esperando. Las que queden sin hacer al parar el servicio se harán cuando alguien las lea.

### Rutas

| Ruta | Permiso | Qué hace |
|---|---|---|
| `POST /v1/transactions` | `ingest` | Guarda una operación y la puntúa |
| `POST /v1/transactions/{tx_id}/analyses` | `ingest` | La analiza otra vez con todo lo que ha llegado. `{"moment": "arrival"}` usa el mismo modelo; `"close"`, uno que espera a ver qué pasa después, si está en la configuración |
| `GET /v1/transactions/{tx_id}` | `read` | La operación, sus análisis y la explicación del último |
| `GET /v1/transactions/{tx_id}/context` | `read` | Las operaciones de sus dos cuentas que se veían, veinte de cada una como mucho. `cut` y `graph_seq` piden otro momento |
| `GET /v1/accounts/{bank}/{number}` | `read` | Qué ha movido una cuenta en un día y en siete, con quién trata más y qué riesgo tiene. `as_of` pide otro instante |
| `GET /v1/cases` | `review` | Los casos, por orden de llegada. `state` elige los abiertos (`open`) o los decididos (`decided`), y `after` pasa de página |
| `GET /v1/cases/{analysis_id}` | `review` | La ficha de un caso, con lo que se supo después puesto aparte |
| `POST /v1/cases/{analysis_id}/reviews` | `review` | Decide un caso |
| `GET /healthz` y `GET /readyz` | ninguno | Si el proceso vive y si puede leer su fichero |
| `GET /openapi.json` | ninguno | Describe todo lo anterior para un programa |

### Errores

Llegan como `application/problem+json` ([RFC 9457](https://www.rfc-editor.org/info/rfc9457/)), con una frase en `detail` que ayuda a corregirlos.

| Código | Qué ha pasado |
|---|---|
| 400 | El cuerpo no se puede leer, o una decisión viene sin su `Idempotency-Key` |
| 401 y 403 | El token falta o no vale, o no tiene ese permiso |
| 404 | No existe esa operación, esa cuenta o ese caso |
| 409 | El identificador es de otra operación, alguien ha decidido antes que tú o el análisis que pides aún tiene que esperar |
| 413 | La petición pasa de 64 KB |
| 422 | Un campo falta, sobra o no vale. `errors` dice cuál |
| 500 | Ha fallado algo que no esperábamos. El registro lo cuenta con el número que viene en `X-Request-Id` |
| 503 | El modelo ha fallado, o el servicio no puede usar su fichero porque otro programa lo tiene bloqueado o no queda disco. Hay que repetir pasados los segundos de `Retry-After` |

`/readyz` solo lee, así que con el disco lleno sigue diciendo que todo va bien. Lo que lo cuenta son los 503 del registro.

## Decidir un caso

Una operación llega a una persona por dos caminos. Si su probabilidad pasa el umbral del modelo, se abre un caso. De las que no lo pasan se sortean unas pocas y también se revisan, porque sin ellas nadie sabría qué se le escapa al modelo. El sorteo sale de una clave y del identificador de la operación: quien tiene la clave puede repetirlo. El modelo de la demostración sortea una de cada cien.

**Algunos casos se juzgan a ciegas**, es decir, sin ver la puntuación. Lo son todos los del sorteo. Si lo fueran solo ellos, que faltara la puntuación ya diría que es baja, así que también se esconde en una parte de las alertas, una de cada cinco con este modelo. Mientras nadie decide, `result` es `null` en todas las rutas de lectura, la ficha no dice por qué se abrió el caso y el riesgo de sus cuentas no lo cuenta: `withheld` dice cuántas operaciones faltan por eso, también a quien envía.

El número de un caso es el del análisis que lo abrió. La alerta de arriba abrió el 1, y así se decide:

```bash
curl http://127.0.0.1:8000/v1/cases/1/reviews -H "Authorization: Bearer $ANA" \
  -H "Idempotency-Key: $(uuidgen)" \
  --json '{"expected_version": 0, "verdict": "illicit", "reason": "Reenvía en minutos lo que cobra"}'
```

- `verdict` puede ser `illicit`, `licit` o `undetermined`, y `reason` es obligatorio.
- `expected_version` dice cuántas decisiones tenía el caso cuando lo leíste. Si alguien ha decidido entre medias recibes un 409, y toca leerlo otra vez.
- `Idempotency-Key` es un texto distinto para cada decisión. Si la misma llega dos veces con la misma clave, solo cuenta una.
- La firma quien tiene el token. Para corregirla se envía otra con la versión siguiente, y las dos se quedan.

## Cuidarlo

### Tokens

Cada token tiene uno o más permisos: `ingest` envía operaciones y ve qué dice el modelo de ellas, `read` mira operaciones y cuentas, y `review` mira los casos y los decide. Nadie puede tener `ingest` y `review` a la vez, porque vería la puntuación de los casos a ciegas.

No caducan. Para quitar uno, borra su bloque de `secrets/tokens.toml` y reinicia con `docker compose restart service`. El fichero guarda la huella de cada token y no el token, así que uno perdido no se recupera: se hace otro.

### Claves

`audit.key` decide los sorteos. Los modelos dicen con qué clave se hacen (`audit_key_id`), y sin ella nadie puede comprobarlos: guárdala en otro sitio. El fichero se queda con su huella, y el servicio no arranca si otra clave usa el mismo nombre. Para cambiarla hace falta un modelo publicado con otro `audit_key_id`. `session.key` firmará las sesiones de la consola de revisión, que todavía no existe; el servicio ya la pide para que la instalación no cambie cuando llegue.

### Historial

`store import` carga las operaciones de un conjunto de datos anteriores a `--until`. Solo entran en un fichero vacío, y todas o ninguna. No se analizan ni abren casos: son el pasado que verán las siguientes. Tampoco tienen puntuación, y por eso el riesgo de las cuentas empieza sin nada en que basarse.

El fichero guarda los cambios de moneda del modelo con el que se crea, y no se abre con uno que use otros.

### Copias

```bash
docker compose exec service graphsentinel store backup /data/store/service.sqlite3 /data/copies/lunes.sqlite3
docker compose exec service graphsentinel store verify /data/copies/lunes.sqlite3
docker compose cp service:/data/copies/lunes.sqlite3 .
```

La copia se hace con el servicio en marcha, y sale entera o no sale: si no cabe, no deja restos. No uses `cp` sobre el fichero: parte de los datos puede estar todavía en el diario que SQLite deja a su lado.

`verify` lee la copia entera, comprueba que no esté dañada y que ninguna decisión haya cambiado, y escribe la huella de la última (`Last seal`). Guárdala en otro sitio. Quien pueda escribir en el fichero puede volver a sellarlo todo, y eso solo se ve con `store verify FICHERO --expect HUELLA`. SQLite escribe en la carpeta aunque solo vaya a leer, así que una copia guardada donde no se puede escribir hay que llevarla antes a otro sitio.

Para volver a una copia, ponla con otro nombre, cambia `store` en la configuración y crea de nuevo el contenedor:

```bash
docker compose stop service
docker compose cp --archive lunes.sqlite3 service:/data/store/lunes.sqlite3
docker compose up --detach --wait --force-recreate service
```

Sin `--archive`, el servicio no podría abrirla: seguiría siendo de tu usuario. El modelo está en el mismo volumen, así que guarda también su carpeta.

### Registro

Escribe una línea de JSON por petición, con la ruta, el código, los milisegundos y el nombre del token. Las que envían una operación o piden otro análisis llevan también su número de llegada, aunque el modelo falle. Nunca una cuenta, un importe ni un token. Docker lo guarda [sin límite de tamaño](https://docs.docker.com/engine/logging/drivers/json-file/) y lo pierde al borrar el contenedor, también con `--force-recreate`. Si vas a necesitar saber qué envió cada token, mándalo a otro sitio.

### Espacio

El fichero solo crece. Con los datos sintéticos, cada operación del historial ocupa 163 bytes, cada una que llega y se puntúa 2,3 KB y cada explicación otros 4 KB. Son las medias de 14.157, 300 y 60 operaciones. A ese ritmo, un millón de operaciones puntuadas son 2,3 GB.

### Seguridad

Habla HTTP sin cifrar y no limita cuántas peticiones acepta. Antes de abrirlo a una red necesita delante un proxy que haga las dos cosas. El [modelo de amenazas](modelo-de-amenazas.md) cuenta qué más puede pasar y qué lo frena.

## Lo que no hace

- **Anular o corregir una operación.** El fichero [solo crece](../adr/0009-un-sqlite-que-solo-crece.md). La salida que vemos es una tabla de anulaciones, con el número de llegada desde el que valen, que se descontaría al leer el pasado. No está hecha ni probada.
- **Borrar los datos de una persona.** Los números de cuenta solo están en la tabla `account`, así que bastaría con cambiar el suyo por uno al azar y dejar el resto como está. Habría que hacer una excepción a la regla de no modificar nada, y repasar lo que alguien haya escrito en `reason` y las copias. Tampoco está hecho.
- **Volver a puntuar el historial al cambiar de modelo.** Lo ya dicho se queda como está, con el nombre del modelo que lo dijo. Se podría repetir por lotes, dando a cada operación el `graph_seq` de su llegada.
- **Ver lo que pasó en el mismo minuto.** Una ráfaga de pagos en treinta segundos no se ve hasta el minuto siguiente.
- **Pedir una segunda opinión.** Decide una persona sola, y nada avisa de los casos que llevan mucho abiertos.
- **Aprender de las decisiones.** Se guardan y no cambian el modelo.
- **Vigilar si los datos cambian** con el tiempo, ni enseñar nada en un navegador. Las dos cosas están previstas.

## Lo que se ha probado y lo que no

En cada cambio, el CI mata el proceso veinticinco veces a media escritura, y también el contenedor: ninguna respuesta que se hubiera dado se pierde. Envía 1.500 operaciones en desorden y vuelve a leer lo que vio cada una. Manda al contenedor cuarenta operaciones a la vez, las que puede atender. Lanza doce decisiones a la vez sobre un caso, y vale una. Con cincuenta lecturas esperando su explicación, sigue recibiendo operaciones. Y recorre todas las rutas con entradas absurdas sin conseguir un error 500.

No hemos medido:

- **Un corte de luz.** Matar el proceso no es lo mismo, porque el sistema operativo sigue vivo y termina de escribir.
- **Un disco lleno de verdad.** Las pruebas lo imitan con un límite al tamaño del fichero: la operación que no cabe recibe un 503, no se guarda a medias y entra cuando vuelve a haber sitio.
- **Cuánto tarda**, ni cuántas operaciones aguanta. Tampoco con un historial grande.
- **Más de un proceso sobre el mismo fichero.** Está pensado para uno. Con varios haría falta otra base de datos, como PostgreSQL, y repetir todas estas pruebas.
