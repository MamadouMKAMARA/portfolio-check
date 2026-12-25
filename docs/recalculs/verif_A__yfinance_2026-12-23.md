# Univers sigma

## 1. Formules : paquet contre résolution indépendante
- Variance minimale : écart L1 moyen 3.4e-06, max 3.8e-05
- Parité de risque : écart L1 moyen 5.0e-13, max 2.8e-12
- Diversification max : écart L1 moyen 3.2e-06, max 5.2e-05
- Parité de risque, (max − min)/moyenne des contributions : paquet 0.0000 (max 0.0000), référence 6.1e-12
- Sharpe de la parité de risque : paquet 0.6744, résolution exacte 0.6744

## 2. Poids dérivants et taux sans risque
| Stratégie | Sharpe, poids constants | Sharpe, moteur (dérive) | rotation, poids constants | rotation, moteur (dérive) | Sharpe rf 0% | Sharpe rf 2% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/N | 0.696 | 0.691 | 0.002 | 0.055 | 0.922 | 0.806 |
| Variance minimale | 0.626 | 0.621 | 0.266 | 0.273 | 0.919 | 0.770 |
| Parité de risque | 0.680 | 0.674 | 0.044 | 0.067 | 0.930 | 0.802 |
| Diversification max | 0.801 | 0.794 | 0.266 | 0.282 | 1.059 | 0.926 |
| Max Sharpe | 0.826 | 0.828 | 0.501 | 0.503 | 1.059 | 0.943 |
| Mean-Variance | 0.789 | 0.793 | 0.500 | 0.527 | 0.982 | 0.887 |

## 3. Écart de Sharpe avec 1/N
| Stratégie | écart | intervalle 95 % | part ≤ 0 |
| --- | ---: | ---: | ---: |
| Variance minimale | -0.070 | [-0.44 ; +0.27] | 66% |
| Parité de risque | -0.016 | [-0.12 ; +0.08] | 64% |
| Diversification max | +0.103 | [-0.19 ; +0.38] | 24% |
| Max Sharpe | +0.137 | [-0.29 ; +0.52] | 27% |
| Mean-Variance | +0.103 | [-0.35 ; +0.53] | 33% |

| Sharpe par moitié | 2013 – mi-2019 | mi-2019 – 2025 |
| --- | ---: | ---: |
| 1/N | 0.99 | 0.55 |
| Variance minimale | 1.18 | 0.29 |
| Parité de risque | 1.01 | 0.50 |
| Diversification max | 1.16 | 0.56 |
| Max Sharpe | 0.96 | 0.76 |
| Mean-Variance | 0.88 | 0.77 |

## 4. Titres
- Sans les titres tardifs, même calendrier : 1/N 0.64, Variance minimale 0.62, Parité de risque 0.63, Diversification max 0.70
- 1/N, part des 5 premiers titres dans la somme des rendements (poids cibles) : 14% (BE, KLAC, META, DECK, RCL)
- Diversification max, part des 5 premiers titres dans la somme des rendements (poids cibles) : 29% (BE, BBY, MCK, KDP, DECK)
