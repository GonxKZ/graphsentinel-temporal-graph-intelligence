# Seguridad

## Avisar de un fallo

Usa el [aviso privado de vulnerabilidades](https://github.com/GonxKZ/graphsentinel-temporal-graph-intelligence/security/advisories/new) de GitHub. Solo lo ve quien mantiene el proyecto. No abras una incidencia pública: el fallo quedaría a la vista antes de tener arreglo.

Cuenta qué versión o commit usas, qué hiciste, qué pasó y qué podría conseguir alguien con ello. El proyecto lo mantiene una persona y no promete un plazo de respuesta.

Los arreglos se hacen en la rama `main`. Todavía no hay ninguna versión publicada.

## De qué se protege hoy

El programa lee dos cosas que podrían venir de fuera: la carpeta de un modelo publicado y los archivos de configuración. Todavía no hay servicio web ni descargas.

- **Un modelo publicado** lleva la huella SHA-256 de cada archivo, y la huella de la lista entera. Si cambia un byte, sobra o falta un archivo, no se abre. Sus árboles están en el formato de XGBoost, no en `pickle`, que puede ejecutar código al abrirse.
- **Esas huellas dicen que nadie ha cambiado el modelo por el camino, no quién lo hizo.** Quien fabrique uno malicioso puede calcularlas igual de bien. Abre solo los que vengan de alguien de confianza.
- **La configuración** se valida campo a campo. Un nombre mal escrito es un error, no un valor que se ignora.
- **La imagen** corre con un usuario sin privilegios y no trae intérprete de órdenes. `compose.yaml` le quita además la red, la escritura en disco y todos los permisos especiales de Linux. `tests/integration/test_image.py` lo comprueba.
- **Nada informa de su uso.** `demo` y `doctor` no abren ninguna conexión, y una prueba falla si puntuar o explicar intenta abrirla.

## Qué se mira en cada PR y cada semana

`make security` da estas órdenes, y el CI también:

| Orden | Qué busca | Con qué |
|---|---|---|
| `make secrets` | Claves, datos y modelos en toda la historia | Gitleaks y un programa propio |
| `make code` | Código peligroso | Bandit y Semgrep |
| `make advisories` | Fallos conocidos en las dependencias | pip-audit y Trivy |
| `make licenses` | Licencias que nadie ha leído | pip-licenses |
| `make workflows` | Fallos en los workflows y en el Dockerfile | actionlint, zizmor y Hadolint |
| `make image-advisories` | Fallos conocidos en la imagen | Trivy |

Las acciones de GitHub y las imágenes van fijadas por su huella, porque una etiqueta se puede mover a otro contenido.

## Lo que se sabe y se acepta

- [CVE-2026-137940](https://nvd.nist.gov/vuln/detail/CVE-2026-137940), en Pillow. Está en ImageMath, que aquí no se usa. Pillow llega con Matplotlib, que solo dibuja las figuras de los documentos y no está en la imagen. Lo corrige la versión 13.1.0, prevista para el 2 de enero de 2027. La excepción caduca el 31 de enero: desde ese día el CI falla si no se ha subido de versión.
- La imagen parte de Debian 13. Los fallos de sus paquetes que Debian aún no ha corregido no paran el CI, porque no hay a qué subir. Para verlos se quita `--ignore-unfixed` de la orden `image-advisories` del `Makefile`.
