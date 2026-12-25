# Portfolio Check, l'outil web

```bash
python -m outil
```

Ouvre l'outil sur `http://127.0.0.1:8600`. Aucune dépendance de plus que `requirements.txt`, aucun accès à Internet.

- **Sans les cours** : les résultats fournis (`web/donnees/`) s'affichent, avec 6 méthodes, 3 poids maximaux et 3 niveaux de frais.
  `web/` est un site statique : il peut être publié tel quel, sans le serveur.
- **Avec les cours** (`data_cache/yfinance_2026-12-23.parquet`, non distribué) : « Autres réglages » lance un calcul sur cette machine.

| Fichier | Rôle |
|---|---|
| `calculs.py` | réglages, refus, appel du moteur, mise en forme ; aucune formule financière |
| `crises.py` | simulation par blocs, crises rejouées et chocs |
| `conclure.py` | trois méthodes simples et verdict « Peut-on conclure ? » |
| `travail.py` | un calcul à la fois, dans un processus à part, annulable |
| `serveur.py` | pages et API locale (`/api/etat`, `/api/calcul`, `/api/resultat`) |
| `precalculer.py` | régénère `web/donnees/` (environ 4 minutes, demande les cours) |
| `web/js/` | `noyau` (formats, état), `graphiques`, `pages`, `calcul`, `app` |

Le serveur n'écoute que cette machine et refuse les requêtes venues d'un autre site. Les pages Crises et Peut-on conclure ? gardent
toujours les résultats fournis. Charte : [`DESIGN.md`](../DESIGN.md).
