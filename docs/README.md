# Documentación

Empieza por el [README](../README.md): cuenta qué hace el programa, qué funciona hoy y cómo probarlo. Para cambiar algo, sigue con la [guía de contribución](../CONTRIBUTING.md).

| Carpeta | Qué hay |
|---|---|
| [adr/](adr) | Una página por decisión: qué problema había, qué se eligió, qué se descartó y qué cuesta |
| [datos/](datos) | Una ficha por conjunto de datos: de dónde sale, qué trae, qué límites tiene y qué permite su licencia |
| [diagramas/](diagramas) | Los dibujos y la descripción de la que sale cada uno |
| [matematicas/](matematicas) | Las fórmulas, con la función que calcula cada una |

[referencias.md](referencias.md) reúne los artículos y las páginas que cita el proyecto.

Aún no hay fichas de modelos, resultados con datos públicos ni guía del servicio, porque tampoco hay modelos entrenados con esos datos ni servicio.

## Al escribir

- Un documento nuevo entra en el mismo PR que el código que describe.
- Una decisión que se cambia no se borra: se marca como sustituida y enlaza con la nueva.
- Los diagramas se describen en un JSON y se dibujan en SVG con la herramienta archify. Se guardan los dos, y cada caja y cada flecha tienen que existir en el código.
- Ninguna cifra se copia a mano de otro documento. Se enlaza.
- Una tabla o una gráfica de resultados se pide con una marca, como `<!-- report: summary smoke/transactions -->`, y se cierra con `<!-- /report -->`. Lo que va en medio lo escribe `graphsentinel report`, y el CI falla si alguien lo cambia a mano. Las que se pueden pedir, y con qué opciones, están en `src/graphsentinel/evaluation/tables.py`.
