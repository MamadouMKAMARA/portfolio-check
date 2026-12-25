# Conventions du projet — PortfolioLab

> Règles que tout contributeur doit suivre. En cas de conflit avec un autre
> document, [`principes.md`](principes.md) fait foi.

## 1. Code

- **Python ≥ 3.10**, `from __future__ import annotations`, type hints sur toute nouvelle
  signature publique (l'existant se met à niveau au fil des retouches).
- **Style** : ruff (config dans `pyproject.toml`), ligne ≤ 100.
- **Nommage** : `snake_case` fonctions/variables, `PascalCase` classes, `UPPER_CASE` constantes.
  Noms d'estimateurs honnêtes : si une méthode ne fait pas ce que son nom suggère, l'alias
  clarifie (précédent : `FirstNAlphabetical = TopN`).
- **Docstrings en français, avec justification méthodologique** — c'est la signature du projet :
  on explique *pourquoi* (référence, hypothèse, piège) et pas seulement *quoi*.
- **Modules courts** : une responsabilité ; > ~400 lignes ⇒ découper.
- **`__all__`** tenu à jour dans chaque module ; API publique ré-exportée par `__init__.py`.
- Pas de constante métier en dur non documentée ; les conventions chiffrées (λ=0.94, seuil 1.2,
  seed 42) vivent en UN endroit et sont importées.

## 2. Conventions quantitatives (non négociables)

1. **Unités** : les estimateurs renvoient du **par période** ; annualisation ×ppy (i.i.d.) en un
   seul point, juste avant `solve()`. Jamais de double annualisation.
2. **μ, Σ, rf annualisés** en entrée de tout `solve()`.
3. **Hors échantillon strict** : estimation sur train uniquement ; toute exception (calibration,
   in-sample) est étiquetée comme telle dans le nom et le rapport.
4. **Coûts symétriques** : tout benchmark paie ses coûts de transaction.
5. **Échecs visibles** : pas de fallback silencieux — compter et afficher (`Fallback count`).
6. **PSD par construction** quand c'est possible (Gram), `cp.psd_wrap` sinon.
7. **Une variable à la fois** : tout benchmark = un `base_config` + `dataclasses.replace`.
8. **Contrôles de santé** : dégénérescence N×w_max > 1.2, univers effectif vs demandé —
   automatiques via `RunReport`, jamais retirés.
9. **Sharpe du projet** = (CAGR − rf)/vol annualisée (géométrique). Toute comparaison externe le
   précise. Pour comparer à la littérature, `pl.sharpe_arithmetic(returns, ppy, rf)` calcule la
   variante arithmétique `(moyenne·ppy − rf)/(std·√ppy)` ; elle n'est volontairement pas dans les
   métriques des moteurs walk-forward (golden tests ; intégration prévue avec B-020).

## 3. Reproductibilité

- Seeds fixés (42 par défaut), solveur CLARABEL épinglé.
- Tout run de recherche s'achève par un `RunReport` sauvegardé dans `results/`.
- [cible P1] Les données d'un résultat publié proviennent d'un **snapshot daté** ; le rapport en
  cite l'identifiant.
- Les tests et la CI tournent **hors-ligne** (synthétique, fixtures, snapshots) — aucun appel
  réseau en test.

## 4. Git

- Branche par fonctionnalité, `main` toujours verte.
- Messages : impératif court + corps expliquant le *pourquoi* méthodologique si pertinent.
- Tag de version à chaque jalon de phase (`v2.1.0` = fin P1, etc.).
- Ne jamais committer : snapshots de données volumineux, `results/` (régénérables), secrets/API
  keys (`.env` gitignoré), `__pycache__`, `.DS_Store`.

## 5. Notebooks

- **Aucune logique métier** : les notebooks importent depuis le package et servent à explorer,
  valider, visualiser, raconter.
- Trame commune : question → hypothèse → variables contrôlées → run → tables → interprétation →
  exemple concret → `RunReport`.
- `USE_SYNTHETIC` en tête de chaque notebook (exécution hors-ligne possible).
- Les brouillons restent hors du dépôt (anciens brouillons archivés le 2026-12-22, B-016) ou sont
  supprimés. `notebooks/not_included/` reste ignoré par git, par sécurité.

## 6. Documentation

- [`principes.md`](principes.md) = invariants, pièges, décisions techniques ; `docs/` = détail ; `README.md` =
  vitrine utilisateur. Une info vit à UN endroit, les autres y renvoient.
- Toute décision structurante = une ligne dans [`principes.md`](principes.md) §3.
- Interdiction de documenter un résultat dont le code n'est pas dans le repo.
