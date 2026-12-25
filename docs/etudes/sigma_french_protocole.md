# Protocole — l'estimation de Σ change-t-elle la volatilité réelle du portefeuille de variance minimale ?

Écrit et commité le 2026-12-24, **avant** le téléchargement des données et avant tout résultat.
Accord de Mamadou le 2026-12-24 (seuil S compris). Toute modification ultérieure est listée en fin de fichier, datée,
avec sa raison.

Σ : matrice de covariance des rendements des secteurs. Elle décrit comment ils varient, seuls et ensemble.

## 1. Question et hypothèses

Question : à données, contraintes et calendrier identiques, changer l'estimateur de Σ change-t-il la volatilité réalisée
hors échantillon du portefeuille de variance minimale, et à quel coût de rotation ?

- **H1** : sans vente à découvert, l'écart de volatilité avec la covariance empirique est négligeable pour Ledoit-Wolf et OAS.
- **H2** : EWMA 0,94 a la rotation la plus forte des huit ; la corrélation constante, l'une des plus faibles.
- **H3** : la corrélation constante a la volatilité la plus élevée des huit.
- **H4** : les écarts de volatilité sont plus grands quand les ventes à découvert sont autorisées.

Ces hypothèses ne sont pas aveugles : elles viennent de la littérature (Jagannathan et Ma 2003) et des résultats du projet
sur des actions américaines, 2013-2025 (`docs/recalculs/`). Aucun résultat n'a été vu sur les données de French.

## 2. Données

- Source : Kenneth R. French Data Library, fichiers `49_Industry_Portfolios_daily_CSV.zip` et
  `30_Industry_Portfolios_daily_CSV.zip`. Redistribution interdite : ni données ni extrait dans git, tests sur données simulées.
- Table « Average Value Weighted Returns -- Daily » (pondération par la capitalisation, dividendes inclus). Une étiquette
  introuvable arrête le programme.
- −99,99 et −999 deviennent « manquant », puis les pourcentages sont divisés par 100.
- Fin : dernière séance d'octobre 2026.
- **Début de l'essai principal** : première date à partir de laquelle les 49 séries sont toutes présentes jusqu'à la fin.
  Si elle tombe après 1975, ou si une valeur manque ensuite, arrêt et retour vers Mamadou.
- Avant le calcul, seuls des contrôles d'intégrité sont permis : dates, doublons, codes manquants, étiquettes, bornes.

## 3. Essais

| Essai | Données | Ventes à découvert | Rôle |
|---|---|---|---|
| **P** | 49 secteurs, du début ci-dessus à octobre 2026 | non | **principal : lui seul fonde la conclusion** |
| S1 | comme P | oui, chaque poids entre −100 % et +100 % | secondaire |
| S2 | 30 secteurs, de la première date complète à la veille du début de P | non | secondaire, autre époque |
| D | P coupé en deux : décisions avant le 2013-01-01, puis à partir de cette date | non | descriptif |

Communs à tous : Σ estimée sur les 252 séances précédentes, portefeuille gardé 21 séances, seules les périodes de détention
complètes comptent. Fenêtres données par `iter_windows`, optimiseur `CVXPYOptimizer` (CLARABEL), objectif `min_variance`, sans plafond
par secteur (`w_max=1`), Σ annualisée une seule fois. Le premier jour de détention suit le dernier jour d'estimation.

## 4. Ce qui change : l'estimateur de Σ, et rien d'autre

Référence : **covariance empirique**. Comparés : les sept du README, aux réglages de `scripts/recalcul_readme.py`,
sans aucun ajustement : Rolling-120, EWMA λ=0,94, EWMA λ=0,97, IEWMA (63/125), Ledoit-Wolf (rétrécissement vers une matrice diagonale à
variance unique, version scikit-learn), OAS, corrélation constante. Soit **7 comparaisons** par essai.
1/N est affiché comme repère, hors des comparaisons.

## 5. Mesures

- **Volatilité** : écart-type (ddof=1) des rendements quotidiens hors échantillon **avant coûts**, × √252, en %. La même convention
  de 252 séances vaut pour toute l'histoire, y compris quand la Bourse ouvrait le samedi.
- **Dérive** : entre deux rééquilibrages, les poids évoluent avec les rendements.
- **Rotation** : à chaque rééquilibrage, Σ|poids cible − poids dérivé| (achats plus ventes), achat initial exclu ; moyenne × 12 par an, en %.
- **Coût** : rotation annuelle × 10 points de base, en % par an. Les échanges internes aux secteurs de French ne sont pas comptés.
- **Sensibilité** : volatilité et rotation avec la convention du moteur (poids ramenés à la cible chaque jour, sans coût ; B-056).
- **Écart** : estimateur moins covariance empirique, en points de volatilité ou de rotation par an.

## 6. Incertitude

- Bootstrap apparié par blocs circulaires de périodes de détention entières : mêmes tirages pour tous les estimateurs, 10 000 tirages, graine 42.
  Bloc principal : **6 périodes (126 séances)**. Sensibilité : 1 et 12 périodes.
- Erreur type (ET) : écart-type des écarts tirés.
- **Intervalle individuel à 95 %** : écart ± c·ET, où c est le quantile à 95 % de |écart tiré − écart observé| / ET.
- **Intervalle corrigé** pour les 7 comparaisons : même formule, c étant le quantile à 95 % du **maximum** des 7 valeurs. Correction séparée pour
  la volatilité et pour la rotation, et par essai.
- **Écart minimal détectable** (puissance 80 %, test bilatéral à 5 %) : 2,8 × ET ; version corrigée : (c corrigé + 0,84) × ET.

## 7. Règle de conclusion

Seuil **S = 0,5 point** de volatilité annuelle. Pour chaque comparaison de l'essai P, avec l'intervalle **corrigé** et le bloc de 6 :

- **important** : intervalle entièrement au-dessus de +S ou entièrement au-dessous de −S ;
- **négligeable** : intervalle entièrement entre −S et +S ;
- **on ne peut pas conclure** : sinon. Si l'intervalle exclut zéro, on ajoute « sens établi, importance non établie ».

Réponse globale : « oui » si au moins une comparaison est importante (en disant laquelle) ; « non, à ce seuil » si les sept sont négligeables ;
« on ne peut pas conclure » sinon. Si un bloc de sensibilité change un verdict, la page le dit à côté du verdict.
Pour la rotation, pas de seuil : on dit si l'intervalle corrigé exclut zéro.

## 8. Arrêts et contrôles

- Un estimateur ou un solveur en échec arrête le calcul : aucun repli vers 1/N.
- Poids : somme à 1 (±1e-6), aucun poids sous −1e-6 dans P et S2. Les résidus sont mis à zéro puis les poids renormalisés.
- Optimalité, P et S2 : l'excès de variance, majoré par 2·(wᵀΣw − minᵢ(Σw)ᵢ) / wᵀΣw, doit rester sous 1e-3, sinon arrêt. S1 : comparaison à la forme
  fermée quand elle respecte les bornes, même limite ; le nombre de fenêtres où une borne est atteinte est affiché.
- Arrêt au-delà de 30 minutes de calcul ou si l'empreinte des données ne correspond pas.
- Test anti-fuite : modifier les données à partir d'une date de décision ne change aucun poids jusqu'à cette date comprise. Il doit échouer sur
  une version où une fuite est introduite exprès.
- Recalcul indépendant : un agent neuf, avec ce protocole et les fichiers bruts seulement, sans le code ni les chiffres de l'étude. Tolérance :
  **0,01 point** sur chaque volatilité de P, S1 et S2. Tout écart supérieur est expliqué ou bloque la conclusion.

## 9. Rejouer

Une commande relit le fichier daté, vérifie son empreinte, refait tout et compare aux résultats commités. French révise ses fichiers : avec une autre
version, la commande l'annonce et les chiffres peuvent différer légèrement.

## 10. Modifications après le commit initial

- **2026-12-24, après le téléchargement, avant tout calcul de portefeuille** (accord de Mamadou). Les contrôles d'intégrité ont trouvé une seule valeur
  manquante après la première date complète (1969-07-01) : secteur `Softw`, le 1971-03-11. P commence donc le **1971-03-12**, première date à partir
  de laquelle les 49 séries sont présentes jusqu'à la fin (définition du §2) ; S2 s'arrête le 1971-03-11. Écarté : garder 1969 en mettant 0 % ce jour-là,
  car ce serait une valeur inventée. Coût : 420 séances sur 14 448. Un trou dans S2 arrête toujours le calcul.
- **2026-12-24, après les résultats, sans effet sur les calculs.** (a) Correction : le nouveau début coûte **429 séances sur 14 457**, et non 420 sur 14 448 comme écrit ci-dessus.
  (b) Le vérificateur indépendant a aussi reçu une fiche de définition des huit estimateurs, faute de quoi il n'aurait pas pu les recalculer ; ni code ni chiffres.
  (c) Vérifications ajoutées après coup, sur la suggestion du vérificateur, présentées comme telles : `scripts/diagnostic_sigma_french.py`.
