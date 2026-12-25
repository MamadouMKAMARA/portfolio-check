# Principes du projet

> Les règles à respecter, les pièges connus et les décisions techniques. Les résultats sont dans [`resultats.md`](resultats.md),
> l'organisation du code dans [`architecture_technique.md`](architecture_technique.md). Les codes `B-0xx` et `F1` à `F17`, dans la
> documentation et le code, sont les numéros d'un suivi de travail qui n'est pas publié.

## 1. Invariants non négociables

1. **Unités** : les estimateurs renvoient du **par période** ; annualisation ×ppy (i.i.d.) **une
   seule fois**, juste avant `solve()` ; μ, Σ, rf **annualisés** dans tout `solve()`.
2. **Hors échantillon strict** : estimation sur le train uniquement ; coûts **symétriques**
   (le benchmark 1/N paie les siens) ; échecs **visibles** (fallbacks comptés, jamais silencieux).
3. **Une variable à la fois** : tout benchmark = un `base_config` + données identiques +
   `dataclasses.replace` sur une seule dimension.
4. **Reproductibilité** : seeds fixés, solveur **CLARABEL épinglé**, chaque run journalisé par
   `RunReport` ; [dès P1] toute table publiée cite son **snapshot de données daté**.
5. **PSD par construction** (Gram pour EWMA/IEWMA) ; `cp.psd_wrap` côté solveur.
6. **Aucune logique métier dans les notebooks ni dans l'UI** (l'outil web passe par `outil/*.py`).
7. **Aucun résultat documenté sans le code et les données qui le régénèrent** (leçon F1).
8. **L'IA n'est jamais un prédicteur de rendement vendu comme tel** (l'IA sert à estimer le risque, à expliquer et à discipliner la recherche).

> ⚠️ **`backtest.py` se modifie uniquement selon l'[ADR 0001](adr/0001-moteur-walk-forward-unique.md)** :
> golden tests verts sans régénération pendant l'unification des moteurs.

## 2. Pièges connus (à relire avant de coder)

- **Dégénérescence N×w_max** : si N×w_max ≈ 1, tous les objectifs convergent vers 1/N. Viser ≥ 2
  (RunReport le vérifie : seuil 1.2).
- **`TopN` = ordre alphabétique**, PAS capitalisation (alias `FirstNAlphabetical`).
- **Biais de survivance** : univers = composition actuelle du S&P 500 ; comparaisons relatives
  valides, niveaux absolus optimistes.
- **EWMA `demean=False`** : estime E[rrᵀ] (convention RiskMetrics), assumé.
- **Sharpe du projet = (CAGR − rf)/vol** (géométrique) : cohérent en interne, non comparable tel
  quel aux Sharpe arithmétiques de la littérature.
- **Sélection par fenêtre** : sur l'estimation seule (F4 corrigé le 2026-12-22, B-021) ; un
  rendement manquant en détention vaut 0 et se compte dans `history["missing_test"]`.
- **`clean_prices` ne choisit aucun titre** (B-039) : le choix se fait par fenêtre, dans le moteur.
  `clean_prices_in_sample` regarde toute la période : jamais dans un backtest. Hors échantillon,
  `compute_returns(..., drop="all")`, sinon l'historique commence au dernier titre introduit.
- **Titre radié** : il reste à 0 % jusqu'à la fin, et min-variance peut le charger jusqu'à `w_max`.
- **Un Sharpe OOS spectaculaire = suspecter le leakage d'abord** ; pour le ML : purged CV
  obligatoire, `check_no_leakage` comme modèle de test.
- **Calibration** : tout hyperparamètre ajusté ⇒ évaluation sur période disjointe (F8).
  `calibrate_markowitzpp` l'impose (`split_date` obligatoire) : ne citer que les lignes
  « évaluation », jamais `CalibrationResult.score` (note en échantillon).

## 3. Décisions techniques

> Format : `Date — Décision — Pourquoi — Alternatives écartées`.

| Date | Décision | Pourquoi | Alternatives écartées |
|---|---|---|---|
| v1 | Patron **Strategy** partout + `ExperimentConfig` pivot | une expérience = un objet ; extension = une classe | frameworks de config lourds |
| v1 | **CVXPY + CLARABEL épinglé** | reproductibilité inter-machines, QP et SOCP | solveur par défaut variable |
| v1 | Coûts symétriques, Sharpe net de rf, fallbacks comptés | honnêteté méthodologique | benchmarks gratuits |
| v2 | Démo Streamlit avec couche service cachée | UI remplaçable, cœur intact | UI appelant le package en direct |
| 2026-07-08 | Pivot **plateforme quant × IA**, positionnement anti-hype (IA = risque/explication/discipline) | seul positionnement compatible avec les résultats établis | « IA prédit les rendements » |
| 2026-07-08 | P0/P1 obligatoires avant toute fonctionnalité (git, pytest, CI, snapshots) | l'audit a montré que l'infrastructure ne suit plus l'ambition | empiler des features sur des fondations absentes |
| 2026-07-08 | Levée programmée (P2) de « ne pas modifier backtest.py » → moteur OOS unique | 3 moteurs parallèles divergents = dette méthodologique | maintenir la duplication |
| 2026-12-22 | **ADR 0001 accepté** : un seul moteur walk-forward, invariant « ne pas modifier `backtest.py` » levé ; amendement : trou de prix dans les golden avant l'étape (a) | 3 moteurs parallèles, métriques homonymes à définitions différentes | garder trois moteurs ; corriger F4/F15 pendant l'unification |
| 2026-12-22 | Snapshots de prix : **Parquet** hors git + **manifest JSON** versionné avec SHA-256 des valeurs ; sauvegarde hors git ; types et dates normalisés avant hachage | reproductibilité (invariant 4) sans données dans git | CSV dans git |
| 2026-12-24 | **Poids qui dérivent** entre deux rebalancements (B-056) ; rotation comptée contre les poids dérivés | l'ancien moteur supposait un retour quotidien gratuit aux cibles et sous-estimait la rotation de 1/N | garder l'approximation et la signaler partout |
| 2026-12-25 | **Outil web `outil/`** (B-073) : pages HTML/JS sans compilation, résultats fournis publiables, API locale en bibliothèque standard ; charte `DESIGN.md` | Streamlit imposait sa mise en page et rechargeait à chaque geste ; démo montrable sans les cours | garder Streamlit ; FastAPI ; framework JS |
| 2026-12-25 | **Nom public : Portfolio Check**, dépôt `portfolio-check` ; le paquet Python reste `portfolio_lab` | collision avec PortfolioLab de Hudson & Thames ; nom simple, compris en français et en anglais | noms marins (inconnus du public) ; renommer le paquet |
