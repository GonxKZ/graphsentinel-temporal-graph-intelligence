# 0002. Los componentes se encuentran por el nombre de su módulo

- Estado: aceptada, 28 de diciembre de 2026
- Código: `src/graphsentinel/components.py`, `src/graphsentinel/cli.py`

## Contexto

Habrá cerca de veinte modelos, varios conjuntos de datos y una orden para cada tarea, y los escriben equipos que trabajan a la vez. Con una lista central, todos tocarían el mismo archivo. Además, unos modelos necesitan PyTorch y otros no, y quien sirve un modelo de árboles no debería cargarlo.

## Decisión

Un componente es un módulo dentro de la carpeta de su familia que exporta un valor con un nombre acordado: `SPEC` en `detectors/`, `SOURCE` en `data/sources/`. `Family.names()` mira qué archivos hay, sin importarlos, y `Family.load(nombre)` importa solo el que se pide y comprueba que su valor es del tipo esperado. Los módulos que empiezan por `_` son piezas compartidas y no cuentan.

Las órdenes siguen la misma idea: cada archivo de `commands/` es una orden de `graphsentinel`, con su texto de ayuda, sus opciones y su función. Sus bibliotecas pesadas se importan al ejecutarla, para que pedir ayuda sea inmediato.

Las pruebas de contrato recorren lo que encuentran. Un modelo nuevo queda sujeto a ellas sin que nadie lo apunte en ningún sitio, y `tests/contract/test_planted_detectors.py` lo demuestra plantando modelos defectuosos.

## Consecuencias

- Añadir un modelo es añadir un archivo.
- El nombre del archivo es público: va escrito en cada versión publicada y en cada experimento. Cambiarlo impide abrir las versiones anteriores.
- Un nombre mal escrito se descubre al pedirlo, no antes. El error enumera los que existen.
- No se pueden añadir componentes desde fuera del paquete.

## Descartado

- **Un registro con decoradores.** Hay que importar todos los módulos para saber cuáles existen, y con ellos PyTorch.
- **Los puntos de entrada de los paquetes de Python.** Sirven para extensiones de terceros. Aquí obligarían a reinstalar el paquete cada vez que se añade un archivo.
