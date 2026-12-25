# Faut-il une estimation sophistiquée du risque pour construire un portefeuille peu volatil ?

**En bref.** Un portefeuille « de variance minimale » cherche à bouger le moins possible. Il faut pour cela estimer Σ, la matrice de covariance, qui décrit
comment les secteurs varient, seuls et ensemble. Nous avons comparé huit façons de l'estimer sur 49 secteurs de la Bourse américaine, de 1972 à 2026,
sans rien changer d'autre.

- **Cinq des sept autres méthodes donnent presque la même volatilité que la plus simple** (la covariance empirique, 11,6 % par an) : leur écart est négligeable
  au seuil fixé d'avance, 0,5 point.
- **Les deux autres font plus de volatilité** : +0,38 point pour l'EWMA 0,94 et +0,45 point pour la corrélation constante. Le sens est établi, mais les données ne
  permettent pas de dire si l'écart dépasse 0,5 point.
- **La rotation, elle, change beaucoup** : de 202 % à 1 142 % du portefeuille échangés par an.

**Réponse à la question posée, selon la règle écrite avant les calculs : on ne peut pas conclure** qu'un choix de Σ change la volatilité de façon importante, ni l'exclure
pour les sept méthodes à la fois.

![Écarts de volatilité et rotation des estimateurs](sigma_french_resultats/figure.svg)

## Résultat principal

49 secteurs, sans vente à découvert, 656 périodes de 21 séances, du 9 mars 1972 au 30 octobre 2026. Volatilité annualisée, mesurée après chaque décision et avant coûts.

| Estimateur de Σ | Volatilité (%) | Écart (points) | Intervalle à 95 % | Intervalle corrigé | Écart minimal détectable | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Covariance empirique (référence) | 11,60 | | | | | |
| Rolling-120 (120 derniers jours) | 11,67 | +0,07 | [−0,04 ; +0,17] | [−0,08 ; +0,21] | 0,15 | négligeable |
| EWMA 0,94 (poids surtout sur le dernier mois) | 11,98 | +0,38 | [+0,22 ; +0,53] | [+0,18 ; +0,58] | 0,22 | on ne peut pas conclure (sens établi) |
| EWMA 0,97 | 11,67 | +0,07 | [−0,05 ; +0,19] | [−0,09 ; +0,23] | 0,17 | négligeable |
| IEWMA (deux vitesses) | 11,53 | −0,07 | [−0,16 ; +0,02] | [−0,19 ; +0,04] | 0,13 | négligeable |
| Ledoit-Wolf | 11,63 | +0,03 | [−0,01 ; +0,07] | [−0,02 ; +0,09] | 0,06 | négligeable |
| OAS | 11,60 | +0,00 | [−0,02 ; +0,02] | [−0,02 ; +0,03] | 0,03 | négligeable |
| Corrélation constante | 12,05 | +0,45 | [+0,21 ; +0,69] | [+0,13 ; +0,77] | 0,34 | on ne peut pas conclure (sens établi) |

| Estimateur de Σ | Rotation (% par an) | Coût (% par an) | Écart de rotation (points) | Intervalle à 95 % | Intervalle corrigé | Écart minimal détectable |
|---|---:|---:|---:|---:|---:|---:|
| Covariance empirique (référence) | 248 | 0,25 | | | | |
| Rolling-120 (120 derniers jours) | 470 | 0,47 | +221 | [+198,5 ; +244,4] | [+191,2 ; +251,7] | 32,9 |
| EWMA 0,94 (poids surtout sur le dernier mois) | 1142 | 1,14 | +894 | [+851,9 ; +936,5] | [+838,5 ; +949,9] | 60,7 |
| EWMA 0,97 | 752 | 0,75 | +504 | [+471,7 ; +537,1] | [+461,4 ; +547,4] | 46,8 |
| IEWMA (deux vitesses) | 359 | 0,36 | +111 | [+94,9 ; +126,4] | [+89,8 ; +131,5] | 22,7 |
| Ledoit-Wolf | 241 | 0,24 | −7 | [−11,6 ; −2,2] | [−13,1 ; −0,7] | 6,7 |
| OAS | 244 | 0,24 | −4 | [−7,7 ; −1,1] | [−8,71 ; −0,04] | 4,7 |
| Corrélation constante | 202 | 0,20 | −46 | [−56,8 ; −35,5] | [−60,2 ; −32,1] | 15,3 |

Comment lire ces tableaux :

- **Écart** : l'estimateur moins la covariance empirique. Un écart positif veut dire plus de volatilité ou plus d'échanges.
- **Intervalle à 95 %** : l'incertitude sur l'écart, obtenue en retirant au hasard des blocs d'environ six mois de l'historique, 10 000 fois. L'intervalle **corrigé** est plus large,
  car sept comparaisons donnent sept occasions de se tromper. C'est lui qui fonde le verdict.
- **Écart minimal détectable** : le plus petit écart réel que l'étude verrait huit fois sur dix (seuil de 5 %, avant correction).
- **Rotation** : achats plus ventes, en part du portefeuille. 100 % correspond à la moitié du portefeuille vendue et remplacée dans l'année.
- **Coût** : rotation × 0,10 %, une hypothèse et non une mesure. À titre de repère, 1/N (le même poids partout) a une volatilité de 16,7 % et une rotation de 40 %.

Aucun verdict sur la volatilité ne change avec des blocs d'un mois ou d'un an. En revanche, la petite baisse de rotation de Ledoit-Wolf et d'OAS n'est **pas** solide :
avec des blocs d'un an, leur intervalle corrigé contient zéro. Si l'on ramenait chaque jour les poids à la cible sans frais, comme le faisait le moteur du projet jusqu'au 24 décembre 2026 (colonnes « moteur » des tableaux), la volatilité changerait
d'au plus 0,02 point et la rotation annuelle d'au plus 3 points.

## Les huit méthodes en une phrase

| Méthode | Principe |
|---|---|
| Covariance empirique | la covariance ordinaire des 252 derniers jours, chaque jour comptant autant |
| Rolling-120 | la même, sur les 120 derniers jours seulement |
| EWMA 0,94 et 0,97 | moyenne qui donne plus de poids aux jours récents ; le poids d'un jour est divisé par deux tous les 11 jours environ (0,94) ou 23 jours (0,97) |
| IEWMA | même idée à deux vitesses : volatilités mises à jour vite (demi-vie 63 jours), corrélations plus lentement (125 jours) |
| Ledoit-Wolf, OAS | covariance empirique rapprochée d'une matrice très simple (même variance partout, aucune corrélation) pour réduire le bruit ; les deux dosent ce rapprochement différemment |
| Corrélation constante | chaque secteur garde sa volatilité, mais toutes les paires reçoivent la même corrélation moyenne |

## Ce que montrent les essais secondaires

Annoncés d'avance, ils n'entrent pas dans la conclusion. Écart de volatilité avec la covariance empirique, en points ; entre crochets, l'intervalle corrigé.

| Estimateur | Ventes à découvert autorisées, 1972-2026 | 30 secteurs, 1927-1971 | Avant 2013 | Depuis 2013 |
|---|---:|---:|---:|---:|
| Rolling-120 | +1,38 [+1,10 ; +1,66] | +0,97 [−0,08 ; +2,02] | +0,14 [+0,01 ; +0,27] | −0,13 [−0,42 ; +0,16] |
| EWMA 0,94 | +5,15 [+4,24 ; +6,06] | +4,44 [−1,12 ; +10,00] | +0,42 [+0,21 ; +0,63] | +0,27 [−0,13 ; +0,67] |
| EWMA 0,97 | +1,94 [+1,37 ; +2,52] | +1,58 [−1,20 ; +4,36] | +0,13 [−0,02 ; +0,28] | −0,06 [−0,41 ; +0,29] |
| IEWMA | −0,07 [−0,26 ; +0,13] | +0,05 [−0,47 ; +0,56] | −0,03 [−0,15 ; +0,10] | −0,19 [−0,40 ; +0,02] |
| Ledoit-Wolf | −0,34 [−0,47 ; −0,20] | +0,03 [−0,14 ; +0,19] | +0,06 [−0,01 ; +0,13] | −0,04 [−0,074 ; −0,005] |
| OAS | −0,24 [−0,32 ; −0,16] | −0,02 [−0,06 ; +0,02] | +0,02 [−0,01 ; +0,05] | −0,03 [−0,06 ; −0,01] |
| Corrélation constante | +2,26 [+1,74 ; +2,77] | +0,18 [−0,69 ; +1,04] | +0,41 [+0,01 ; +0,81] | +0,55 [+0,15 ; +0,95] |

- **Avec ventes à découvert, le choix de Σ compte bien plus.** Ledoit-Wolf et OAS réduisent alors la volatilité **et** la rotation. L'EWMA 0,94 ajoute plus de cinq points.
  C'est cohérent avec Jagannathan et Ma (2003) : interdire les ventes à découvert stabilise déjà les poids et laisse peu à gagner à une meilleure estimation.
- **De 1927 à 1971, seuls Ledoit-Wolf et OAS restent clairement proches de la covariance empirique.** Pour les autres, l'incertitude est trop grande. Les chiffres de cette époque tiennent à quelques jours des
  années 1930 : une seule période, commencée le 15 novembre 1933, porte 34 % de la variance de l'EWMA 0,94, avec 87 % du portefeuille dans le secteur « Services ».
- **Avant et depuis 2013**, l'EWMA 0,94 et la corrélation constante restent les deux plus volatiles. Les autres écarts restent petits et changent parfois de signe.

L'écart minimal détectable de chacun de ces écarts est dans les [tableaux complets](sigma_french_resultats/tableaux.md).

## Vérifications faites après coup

Elles n'étaient pas prévues au protocole et ne changent pas la conclusion ([détail](sigma_french_resultats/diagnostic.md)).

- **Date de départ de la grille.** En décalant les décisions de 3 à 18 séances, aucun des sept verdicts ne change. L'écart de l'EWMA 0,94 va de 0,38 à 0,50 point : la grille retenue donne le plus petit.
  Celui de la corrélation constante va de 0,40 à 0,46.
- **Jours extrêmes, 1927-1971.** Sans les 10 séances les plus violentes pour l'EWMA 0,94, son écart passe de +4,44 à +0,01 point. Ces séances étant choisies d'après cette méthode, cela montre
  une fragilité, pas une égalité.
- **Décennies.** Les écarts varient beaucoup : pour la corrélation constante, +0,73 point dans les années 1980 et +0,08 dans les années 2000. Sans intervalle, on ne peut rien en conclure.

## Les hypothèses écrites d'avance

| Hypothèse | Résultat |
|---|---|
| H1. Sans vente à découvert, écart négligeable pour Ledoit-Wolf et OAS | **Confirmée** |
| H2. L'EWMA 0,94 a la rotation la plus forte, la corrélation constante l'une des plus faibles | **Confirmée** : la plus forte et la plus faible des huit |
| H3. La corrélation constante a la volatilité la plus élevée | **Vraie sur les valeurs mesurées** (12,05 % contre 11,98 % pour l'EWMA 0,94), mais cet écart-là n'a pas été testé |
| H4. Les écarts sont plus grands avec ventes à découvert | **Vraie pour six méthodes sur sept** ; l'IEWMA ne bouge pas |

Ces hypothèses n'étaient pas aveugles : elles viennent de la littérature et de résultats antérieurs du projet sur des actions américaines, 2013-2025.

## Méthode

1. À chaque décision, Σ est estimée sur les 252 séances précédentes, jamais sur la suite.
2. On calcule le portefeuille de variance minimale, puis on le garde 21 séances. Les poids dérivent avec les cours.
3. On recommence, avec les mêmes dates, les mêmes données et les mêmes contraintes pour les huit méthodes. Seule Σ change.

Un écart est « important » si tout son intervalle corrigé dépasse 0,5 point, « négligeable » si l'intervalle tient entre −0,5 et +0,5, sinon « on ne peut pas conclure ». Le
[protocole](sigma_french_protocole.md) a été commité avant le téléchargement des données. Il a été modifié une fois, avant tout calcul de portefeuille : une seule valeur manquait
le 11 mars 1971, donc les données de l'essai principal commencent le lendemain.

## Limites

- **Des secteurs, pas des actions.** Avec 49 actifs et 252 jours, estimer Σ est assez facile. Le résultat ne se transpose pas à des centaines de titres, où les méthodes de rétrécissement
  (Ledoit-Wolf, OAS) sont censées aider davantage.
- **Portefeuilles concentrés** : l'équivalent d'environ quatre à cinq secteurs à poids égal, et 31 % en moyenne dans les services publics (*Utilities*) avec la covariance empirique. Aucun plafond n'a été imposé.
- **Un seul réglage par méthode**, une seule durée d'estimation et une seule durée de détention.
- **Coûts simplifiés** : 0,10 % à toutes les époques, sans les échanges internes aux secteurs. Une rotation de plusieurs centaines de pour cent était bien plus chère avant les années 2000.
- **Avec ventes à découvert, les portefeuilles ne sont pas réalistes** : la somme des positions, achats et ventes à découvert, atteint jusqu'à 18 fois le capital pour l'EWMA 0,94.
- Les données historiques sont révisées par leur auteur. L'étude ne dit rien des rendements futurs et n'est pas un conseil d'investissement.

## Rejouer

Données : [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), fichiers quotidiens « 49 Industry Portfolios » et « 30 Industry Portfolios »,
version téléchargée le 24 décembre 2026. **Leur redistribution est interdite : ils ne sont pas dans ce dépôt.** Empreintes : [49 secteurs](../../data/manifests/french49_2026-12-24.json),
[30 secteurs](../../data/manifests/french30_2026-12-24.json).

Le code est public, dans le dépôt [portfolio-check](https://github.com/MamadouMKAMARA/portfolio-check). Installation, depuis la racine du dépôt, avec Python 3.10 ou plus :

```bash
pip install -r requirements.txt
```

Chiffres obtenus avec Python 3.13.5, pandas 2.3.3, numpy 2.3.4, scipy 1.17.1, scikit-learn 1.9.0, cvxpy 1.9.0 et clarabel 0.11.1. D'autres versions peuvent changer les dernières décimales.

**Avec les fichiers datés** dans `data_cache/`, cette commande vérifie les empreintes, refait tout (une à deux minutes) et répond « identiques » :

```bash
python scripts/etude_sigma_french.py calculer --date 2026-12-24 --sortie results/rejeu --comparer docs/etudes/sigma_french_resultats/resultats.json
```

**Sans ces fichiers**, télécharger les deux zips CSV sur le site, puis lancer la commande ci-dessous. Si French a révisé ses données, les chiffres différeront un peu, et la commande le signale :

```bash
python scripts/etude_sigma_french.py calculer --autre-version --zip49 49_Industry_Portfolios_daily_CSV.zip --zip30 30_Industry_Portfolios_daily_CSV.zip
```

Elle écrit `results/etude_sigma_french_autre_version/tableaux.md`, à comparer aux [tableaux de l'étude](sigma_french_resultats/tableaux.md).

## Contrôles

- **Recalcul indépendant** : un second programme, écrit sans voir ni le code ni les résultats, à partir du protocole, des définitions des estimateurs et des fichiers bruts. Sur les 27 volatilités
  (9 portefeuilles, 3 essais), l'écart le plus grand est de 0,000008 point, pour une tolérance fixée d'avance à 0,01. Les intervalles de l'essai principal concordent aussi.
- **Pas d'usage du futur** : un test modifie toutes les données à partir d'une date de décision et vérifie qu'aucun poids antérieur ne change, pour les huit méthodes. Il échoue
  bien quand une fuite est introduite exprès.
- **Rejeu** : un second calcul complet a donné un fichier de résultats identique à l'octet près.
- **Aucun échec de solveur** et aucun repli : un seul échec aurait arrêté le calcul. Avec ventes à découvert, le contrôle interne d'optimalité ne couvre pas toutes les périodes (52 manquent sur 656 pour
  l'EWMA 0,94) ; le recalcul indépendant les couvre.

Tous les chiffres : [tableaux complets](sigma_french_resultats/tableaux.md) · [resultats.json](sigma_french_resultats/resultats.json).

## Références

- R. Jagannathan, T. Ma (2003), [*Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps*](https://nber.org/papers/w8922) (résumé lu).
- O. Ledoit, M. Wolf (2011), [*Robust Performance Hypothesis Testing with the Variance*](https://www.econbiz.de/Record/robust-performance-hypothesis-testing-with-the-variance/10013136910) (résumé
  lu) : pourquoi comparer deux volatilités demande un bootstrap par blocs. Notre version est plus simple que la leur.
