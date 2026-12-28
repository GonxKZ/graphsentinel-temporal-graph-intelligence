# Cómo contribuir

## Preparar el entorno

Hacen falta Linux de 64 bits para Intel o AMD, Git, `make` y [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12.16 o posterior. Docker solo se usa para las órdenes de seguridad y para probar la imagen.

`make setup` instala Python 3.12, las bibliotecas y las herramientas en `.venv/`, con las versiones exactas de `uv.lock`. El PyTorch que instala es el de procesador. Para una tarjeta NVIDIA hay otro, `uv sync --locked --extra cu132 --extra service --all-groups`, que está en `uv.lock` y todavía no se ha probado.

## Antes de subir un cambio

| Orden | Qué hace |
|---|---|
| `make format` | Deja el código con el formato de Ruff |
| `make check` | Mira reglas, formato, tipos y pruebas |
| `make package` | Construye el paquete y lo prueba en un entorno vacío |
| `make security` | Busca secretos, código peligroso, avisos conocidos, licencias sin leer y fallos en los workflows y en la imagen |
| `make integration` | Construye la imagen y comprueba que no puede hacer más de la cuenta |

El CI da esas mismas órdenes. Un PR se puede fusionar cuando su comprobación `required` está en verde, y esa comprobación falla si falla, se cancela o se salta cualquiera de las otras.

## Cómo se escribe

- El código, los commits, los PR y `CHANGELOG.md` van en inglés. Las guías y los documentos, en español.
- Los commits son pequeños y siguen [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `fix(graph): count ties once`.
- La prueba se escribe antes que el código, y se mira cómo falla.
- Pyright trabaja en modo estricto. Solo se desactiva una regla en el módulo que envuelve una biblioteca sin tipos, y se dice por qué.
- Un comentario explica un porqué, una unidad o una fuente. Lo que ya dice el código no se repite.
- Cada carpeta puede importar unas cosas y otras no. Las reglas están en `tests/contract/test_layers.py`, que dice qué módulo se las salta.
- Ninguna función decide por su cuenta hasta dónde puede mirar. Se lo pregunta a `Timing.cuts`.

## Añadir una pieza

Los modelos, los conjuntos de datos y las órdenes se encuentran por el nombre de su archivo ([por qué](docs/adr/0002-componentes-por-nombre-de-modulo.md)). No hay que apuntarlos en ningún sitio.

**Un modelo** es un módulo de `src/graphsentinel/detectors/` con un valor `SPEC`: qué datos lee, qué parámetros admite, en qué momentos puede decidir y cómo se construye y se abre. Uno de esos parámetros, `quick`, tiene que bastar para entrenarlo en segundos. Las pruebas de `tests/contract/test_detectors.py` lo recogen solas y comprueban que:

- con la misma semilla aprende lo mismo;
- nada de lo que pasa después cambia una puntuación;
- no aprende de clases que todavía no se sabían;
- guardado y vuelto a abrir puntúa igual;
- si puntúa operaciones de una en una, da lo mismo que puntuándolas juntas, y sus razones suman la puntuación.

**Un conjunto de datos** es un módulo de `src/graphsentinel/data/sources/` con un valor `SOURCE`: cómo se carga, en qué ventanas se aprende y se puntúa, y qué permite publicar su licencia. Lleva su ficha en `docs/datos/`.

**Una orden** es un módulo de `src/graphsentinel/commands/` con `HELP`, `configure` y `run`. Las bibliotecas que tarden en cargarse se importan dentro de `run`.

## Pruebas

`tests/unit/` prueba cada módulo, `tests/contract/` las reglas que cumplen todos y `tests/integration/` el recorrido entero. Tres marcas dejan fuera de `make check` lo que no se puede ejecutar en cualquier sitio: `slow` (tarda minutos), `gpu` (necesita una tarjeta NVIDIA) y `docker` (construye la imagen). Se piden con `uv run --no-sync pytest -m slow`.

Las pruebas y el CI usan solo datos sintéticos. Ninguna descarga los datos públicos.

## Dependencias

Cada biblioteca va con su versión exacta en `pyproject.toml` y con su huella en `uv.lock`. Dependabot propone las nuevas una vez por semana, cuando ya llevan siete días publicadas, salvo las de PyTorch, que [se suben a mano](docs/adr/0003-pytorch-2.15-y-pyg-en-un-solo-modulo.md).

`make licenses` falla si algo instalado tiene una licencia que no está en la lista `[tool.pip-licenses]` de `pyproject.toml`, o si no declara ninguna. Quien añada una biblioteca lee su licencia y, si permite usarla aquí, la apunta en esa lista.

`make advisories` falla si algo instalado tiene un fallo conocido. Se arregla subiendo de versión. Si aún no hay arreglo y el fallo no nos afecta, se acepta por escrito en `.github/trivyignore.yaml`, con el motivo y una fecha en la que vuelve a fallar.

## Código y datos de otros

- **El código sin licencia no se copia**, aunque esté publicado: sin permiso escrito, sus autores conservan todos los derechos. Así están, a 28 de diciembre de 2026, los repositorios de [TGAT](https://github.com/StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs), [GADBench](https://github.com/squareRoot3/GADBench), [Elliptic++](https://github.com/git-disl/EllipticPlusPlus) y [FraudGT](https://github.com/junhongmit/FraudGT). Lo que haga falta de ellos se programa desde el artículo.
- **Los datos no entran en Git**, ni los modelos entrenados. `make secrets` recorre toda la historia y falla si encuentra alguno, porque lo que se borra en un commit posterior se puede seguir descargando.
- Toda cifra sale de una ejecución hecha con este código, y toda cita de una página abierta. Las que usa el proyecto están en [docs/referencias.md](docs/referencias.md).

## Publicar una versión

1. Un PR cambia `version` en `pyproject.toml`, ejecuta `uv lock` y pone el número y la fecha en el apartado `Unreleased` de `CHANGELOG.md`.
2. Cuando está fusionado, se sube la etiqueta `vX.Y.Z` de ese commit.
3. `release.yml` repite todas las comprobaciones, comprueba que la etiqueta, el paquete y `CHANGELOG.md` dicen la misma versión, y publica el paquete con sus huellas.

Todavía no se ha publicado ninguna, así que el tercer paso no se ha visto funcionar en GitHub.
