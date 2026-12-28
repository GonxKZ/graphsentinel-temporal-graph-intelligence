# 0003. PyTorch 2.15, y PyTorch Geometric en un solo módulo

- Estado: aceptada, 28 de diciembre de 2026
- Código: `pyproject.toml`, `.github/dependabot.yml`, `tests/contract/test_layers.py`

## Contexto

Las redes de grafos usan capas de PyTorch Geometric (PyG). La última versión publicada, la 2.8.1, llama a `torch.jit.script` al importarse, y PyTorch 2.16.0 [quitó esa función](https://github.com/pytorch/pytorch/releases/tag/v2.16.0): se instalan juntas sin quejarse, pero `import torch_geometric` falla. PyG lo [corrigió el 18 de diciembre](https://github.com/pyg-team/pytorch_geometric/pull/10979) en su rama principal y aún no ha publicado una versión con el arreglo.

Hacia atrás tampoco hay mucho sitio. En PyTorch 2.14, `torch.load(weights_only=True)`, que es la forma segura de abrir pesos, [permitía leer archivos del equipo](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83); se corrigió en la 2.15.0.

PyG, por su parte, no trae tipos, y Pyright trabaja aquí en modo estricto.

## Decisión

- El proyecto se queda en PyTorch 2.15.0 hasta que PyG publique una versión que admita la 2.16. Dependabot no propone subir `torch` ni `pyg-lib`: abriría cada semana un cambio que no puede pasar.
- PyTorch se instala con uno de dos extras: `cpu`, que es el de las pruebas y el CI, o `cu132`, para una tarjeta NVIDIA con CUDA 13.2. Sin ninguno, los árboles funcionan igual.
- Solo `nn/_pyg.py` podrá importar `torch_geometric`. Ese módulo envolverá las capas que se usen y declarará sus tipos. Todavía no existe, porque las redes tampoco, pero la regla ya se vigila en `tests/contract/test_layers.py`.

## Consecuencias

- Subir de versión es un cambio a mano que toca `torch`, `torch-geometric` y `pyg-lib` a la vez.
- Mientras tanto, los avisos de seguridad de PyTorch se atienden a mano. `make advisories` los busca en cada PR y cada semana, y el CI falla si aparece uno.
- `pyg-lib` no está en PyPI y solo la usan las pruebas. Su dirección completa y su huella están en `uv.lock`, pero `pip-audit` no puede buscar sus avisos.

## Descartado

- **Definir un `torch.jit.script` falso antes de importar PyG.** Funciona, pero es un parche sobre una biblioteca ajena que habría que recordar en cada proceso.
- **Escribir las capas sin PyG.** Se pierde la referencia contra la que comprobarlas.
