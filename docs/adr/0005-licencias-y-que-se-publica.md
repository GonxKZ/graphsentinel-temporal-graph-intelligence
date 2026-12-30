# 0005. Licencias y qué se publica

- Estado: aceptada, 30 de diciembre de 2026
- Código: `Publication`, en `src/graphsentinel/contracts/datasets.py`, y `src/graphsentinel/data/sources/`

## Contexto

Los dos conjuntos públicos que usa el proyecto tienen licencias muy distintas.

- **Elliptic** se publica con [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en). Deja compartirlo tal cual y sin ánimo de lucro. Lo que se adapte a partir de él se puede producir, pero no compartir (apartado 2.a.1).
- **IBM AMLworld** se publica con [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Quien publique filas tiene que hacerlo con ese mismo acuerdo, avisar en los ficheros que haya cambiado y conservar las menciones (3.1). Dar acceso remoto ya cuenta como publicar (1.9). Lo que sale de un análisis queda libre (3.5), siempre que no lleve dentro más que una parte mínima de los datos (1.11).

La de IBM llama resultado a lo que produce un análisis, y un modelo entrenado entra ahí. La de Elliptic no habla de modelos. [Creative Commons](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) lo mira de dos maneras:

- **Lo que exige la licencia.** La condición «sin derivadas» solo se activa al compartir en público la obra o una adaptación de ella. La «no comercial» alcanza a cualquier uso que necesite permiso.
- **Lo que recomienda a quien no quiera correr riesgos.** No entrenar con obras «sin derivadas», y que no haya ánimo de lucro en ningún paso, desde copiar los datos hasta compartir el modelo. Avisa de que eso probablemente es cumplir de más.

Sigue sin estar claro si un modelo que ha aprendido de unas filas es una adaptación de ellas.

## Decisión

| | Métricas agregadas | Filas y tablas | Modelos |
|---|---|---|---|
| Elliptic | Sí | No | No |
| IBM AMLworld | Sí | Sí, con su licencia | Sí |
| Datos sintéticos propios | Sí | Sí | Sí |

Con Elliptic se entrena. Aunque el modelo fuera una adaptación, la licencia deja producirla siempre que no se comparta y que no haya ánimo de lucro (2.a.1). Por eso se entrena en local y el modelo se queda en la máquina de quien lo entrena. También se quedan las puntuaciones de cada transacción, que dirían algo de cada fila.

Cada conjunto declara en su `Publication` la licencia y si se pueden publicar sus filas y sus modelos, y `graphsentinel data list` lo enseña. El repositorio solo trae la dirección, el tamaño y la huella de cada fichero original: quien quiera los datos se los descarga a su dueño.

Es nuestra lectura de las dos licencias, no un dictamen legal. Con Elliptic no es la más prudente: esa sería no entrenar.

## Consecuencias

- El CI no descarga nada. Usa ficheros inventados con el formato de los originales (`tests/unit/data/invented.py`), sin una sola fila real, y las comprobaciones con los ficheros de verdad se piden aparte con `pytest -m slow`.
- La demostración y el servicio trabajan con datos sintéticos o de IBM.
- Quien quiera repetir un resultado de Elliptic tiene que entrenar el modelo.
- Si algún día entran filas de IBM en el repositorio, irán en una carpeta propia con el texto de su licencia y un aviso de lo que se ha cambiado.
- No se puede añadir un conjunto sin decir qué permite su licencia: `Publication` es obligatoria.

## Descartado

- **No entrenar con Elliptic.** Es lo que recomienda Creative Commons a quien no quiera correr riesgos. Pero es el único de los dos conjuntos con transacciones reales, y entrenar sin compartir el modelo cabe en su licencia, tal como la leemos.
- **Publicar los modelos de Elliptic con un aviso.** Ahorra tiempo a quien quiera comprobarlos, pero un aviso no da un permiso que la licencia no da.
- **Publicar las tablas ya convertidas.** Con Elliptic no se puede. Con IBM sí, pero la conversión tarda minutos y siempre da los mismos ficheros, así que no hace falta guardar otra copia.
- **Usar Elliptic++.** Trae los importes y las direcciones que a Elliptic le faltan, pero [su repositorio](https://github.com/git-disl/EllipticPlusPlus) no declara ninguna licencia.
