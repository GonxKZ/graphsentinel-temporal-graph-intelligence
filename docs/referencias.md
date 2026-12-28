# Referencias

Lo que cita el proyecto y dónde lo usa. Todas estas páginas se abrieron el 28 de diciembre de 2026.

## Datos

- M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson y C. E. Leiserson. [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://arxiv.org/abs/1908.02591), 2019. Presenta el conjunto Elliptic, que todavía no se puede cargar.
- E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel y K. Atasu. [Realistic Synthetic Financial Transactions for Anti-Money Laundering Models](https://arxiv.org/abs/2306.16424), 2023. Presenta los conjuntos IBM AMLworld, que todavía no se pueden cargar.

## Modelos y explicaciones

- T. Chen y C. Guestrin. [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754), 2016. Los árboles de `detectors/`.
- S. M. Lundberg, G. G. Erion y S.-I. Lee. [Consistent Individualized Feature Attribution for Tree Ensembles](https://arxiv.org/abs/1802.03888), 2018. El reparto exacto de la puntuación entre las columnas. Lo calcula XGBoost con [`pred_contribs`](https://xgboost.readthedocs.io/en/stable/prediction.html).

## Calibración

- H.-T. Lin, C.-J. Lin y R. C. Weng. [A Note on Platt's Probabilistic Outputs for Support Vector Machines](https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf). La sigmoide de `walkthrough.py` y las clases suavizadas con las que se ajusta, para que unos pocos casos bien separados no prometan una certeza.

## Programas

- PyTorch 2.16.0. [Notas de la versión](https://github.com/pytorch/pytorch/releases/tag/v2.16.0): quita `torch.jit.script`. El [aviso GHSA-v32g-mr63-3j83](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83) explica por qué tampoco sirve la 2.14.
- PyTorch Geometric. [PR 10979](https://github.com/pyg-team/pytorch_geometric/pull/10979), que deja de usar esa función.
- SQLite. [Write-Ahead Logging](https://www.sqlite.org/wal.html), con el fallo que corrompe una base de datos y las versiones que lo arreglan. Lo comprueba `graphsentinel doctor`.
