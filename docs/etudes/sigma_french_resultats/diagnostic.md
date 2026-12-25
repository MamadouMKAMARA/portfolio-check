# Étude Σ — constats après coup, hors protocole, sans effet sur la conclusion

Données French du 2026-12-24. Ventes à découvert interdites.

## 1. Essai P, covariance empirique : 6 secteurs les plus détenus

Poids cible moyen sur 656 périodes.

| Secteur | Poids cible moyen (%) |
|---|---:|
| Util | 30.8 |
| Food | 9.0 |
| RlEst | 7.5 |
| Beer | 6.4 |
| Telcm | 4.7 |
| Gold | 4.4 |

## 2. Essai S2 : périodes de détention dominantes

Part de chaque période dans la somme, sur toute la série hors échantillon, des (rendement quotidien − moyenne globale)².

### EWMA λ=0.94 (575 périodes)

| Date de décision | Part (%) | 3 plus gros poids (%) |
|---|---:|---|
| 1933-11-15 | 34.0 | Servs 86.8, Telcm 8.4, Mines 2.9 |
| 1935-07-19 | 10.4 | Servs 24.6, Clths 24.4, Hlth 23.3 |
| 1934-08-21 | 5.2 | Servs 61.0, Smoke 30.3, Telcm 5.2 |
| 1938-04-12 | 3.2 | Servs 49.6, Smoke 25.4, Clths 19.5 |

### Empirique (575 périodes)

| Date de décision | Part (%) | 3 plus gros poids (%) |
|---|---:|---|
| 1933-11-15 | 6.6 | Smoke 34.4, Servs 33.2, Telcm 21.5 |
| 1929-10-23 | 5.5 | Clths 37.1, Trans 15.3, Hlth 11.7 |
| 1931-12-09 | 2.3 | Clths 45.3, Books 31.9, Hshld 9.0 |
| 1932-07-27 | 2.3 | Txtls 26.9, Clths 21.7, Other 18.0 |

## 3. Essai P : phase de la grille

Les k premières séances du panneau sont retirées, k = 0, 3, 6, 9, 12, 15, 18. Périodes par k : 0 : 656, 3 : 655, 6 : 655, 9 : 655, 12 : 655, 15 : 655, 18 : 655. Intervalle corrigé à 95 % (bootstrap de l'étude, bloc 6) pour les 7 comparaisons d'une phase, non corrigé pour le nombre de phases. k = 0 redonne les écarts de resultats.json (contrôlé).

Écarts avec Empirique en points ; les 5 dernières colonnes comptent les phases.

| Estimateur | Écart min | Écart max | Important + | Important − | Négligeable | Non concluant | Non concluant, sens établi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rolling-120 | +0.060 | +0.147 | 0 | 0 | 7 | 0 | 0 |
| EWMA λ=0.94 | +0.376 | +0.504 | 0 | 0 | 0 | 0 | 7 |
| EWMA λ=0.97 | +0.053 | +0.120 | 0 | 0 | 7 | 0 | 0 |
| IEWMA | -0.118 | -0.046 | 0 | 0 | 7 | 0 | 0 |
| Ledoit-Wolf | +0.003 | +0.039 | 0 | 0 | 7 | 0 | 0 |
| OAS | -0.004 | +0.003 | 0 | 0 | 7 | 0 | 0 |
| Corr. constante | +0.396 | +0.457 | 0 | 0 | 0 | 0 | 7 |

### EWMA λ=0.94, détail par phase

| k | Écart | Intervalle corrigé | Verdict |
|---|---:|---:|---:|
| 0 | +0.376 | [+0.176 ; +0.577] | Non concluant, sens établi |
| 3 | +0.385 | [+0.176 ; +0.594] | Non concluant, sens établi |
| 6 | +0.497 | [+0.187 ; +0.808] | Non concluant, sens établi |
| 9 | +0.504 | [+0.255 ; +0.754] | Non concluant, sens établi |
| 12 | +0.391 | [+0.091 ; +0.692] | Non concluant, sens établi |
| 15 | +0.388 | [+0.116 ; +0.659] | Non concluant, sens établi |
| 18 | +0.427 | [+0.246 ; +0.608] | Non concluant, sens établi |

### Corr. constante, détail par phase

| k | Écart | Intervalle corrigé | Verdict |
|---|---:|---:|---:|
| 0 | +0.450 | [+0.133 ; +0.767] | Non concluant, sens établi |
| 3 | +0.444 | [+0.196 ; +0.693] | Non concluant, sens établi |
| 6 | +0.432 | [+0.137 ; +0.728] | Non concluant, sens établi |
| 9 | +0.457 | [+0.105 ; +0.810] | Non concluant, sens établi |
| 12 | +0.421 | [+0.143 ; +0.700] | Non concluant, sens établi |
| 15 | +0.396 | [+0.129 ; +0.662] | Non concluant, sens établi |
| 18 | +0.427 | [+0.110 ; +0.743] | Non concluant, sens établi |

## 4. Essai S2 : sans les 10 séances extrêmes

Règle : parmi les 12075 séances hors échantillon de S2, on retire les 10 où la valeur absolue du rendement quotidien du portefeuille EWMA λ=0.94 est la plus grande (à égalité, la plus ancienne d'abord). Les mêmes séances sont retirées pour les 8 portefeuilles. Les poids ne sont pas recalculés ; la volatilité (écart-type, ddof=1, × √252) porte sur les séances restantes.

Séances retirées : 1929-10-29, 1932-07-07, 1933-03-15, 1933-11-24, 1933-11-25, 1934-08-29, 1935-07-23, 1935-07-27, 1935-07-29, 1938-05-06.

| Estimateur | Écart, toutes les séances | Écart sans les 10 |
|---|---:|---:|
| Rolling-120 | +0.969 | +0.209 |
| EWMA λ=0.94 | +4.436 | +0.009 |
| EWMA λ=0.97 | +1.579 | -0.223 |
| IEWMA | +0.049 | -0.194 |
| Ledoit-Wolf | +0.028 | +0.040 |
| OAS | -0.018 | -0.017 |
| Corr. constante | +0.177 | +0.516 |

## 5. Essai P : écarts par décennie de décision

Écarts de volatilité avec Empirique, en points, sans intervalle (k = 0).

| Estimateur | 1972-1979 | 1980-1989 | 1990-1999 | 2000-2009 | 2010-2019 | 2020-2026 |
|---|---:|---:|---:|---:|---:|---:|
| Périodes | 94 | 121 | 120 | 120 | 120 | 81 |
| Rolling-120 | +0.065 | +0.243 | +0.316 | +0.015 | +0.076 | -0.256 |
| EWMA λ=0.94 | +0.552 | +0.492 | +0.710 | +0.201 | +0.486 | +0.045 |
| EWMA λ=0.97 | +0.214 | +0.197 | +0.278 | -0.050 | +0.184 | -0.249 |
| IEWMA | -0.016 | -0.002 | +0.035 | -0.081 | -0.065 | -0.278 |
| Ledoit-Wolf | +0.054 | +0.114 | +0.058 | +0.051 | -0.033 | -0.036 |
| OAS | +0.043 | +0.017 | +0.012 | +0.015 | -0.020 | -0.036 |
| Corr. constante | +0.537 | +0.729 | +0.726 | +0.082 | +0.195 | +0.704 |
