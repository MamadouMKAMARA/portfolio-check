# Univers mu

## 1. Formules : paquet contre résolution indépendante
- Variance minimale : écart L1 moyen 6.0e-06, max 1.1e-04
- Parité de risque : écart L1 moyen 5.3e-13, max 3.5e-12
- Diversification max : écart L1 moyen 5.2e-06, max 7.6e-05
- Parité de risque, (max − min)/moyenne des contributions : paquet 0.0000 (max 0.0000), référence 4.2e-12
- Sharpe de la parité de risque : paquet 0.6850, résolution exacte 0.6850

## 2. Poids dérivants et taux sans risque
| Stratégie | Sharpe, poids constants | Sharpe, moteur (dérive) | rotation, poids constants | rotation, moteur (dérive) | Sharpe rf 0% | Sharpe rf 2% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/N | 0.706 | 0.698 | 0.002 | 0.052 | 0.933 | 0.815 |
| Variance minimale | 0.581 | 0.576 | 0.288 | 0.294 | 0.873 | 0.725 |
| Parité de risque | 0.693 | 0.685 | 0.043 | 0.065 | 0.941 | 0.813 |
| Diversification max | 0.815 | 0.802 | 0.293 | 0.304 | 1.068 | 0.935 |
| Max Sharpe | 0.719 | 0.710 | 0.547 | 0.548 | 0.942 | 0.826 |
| Mean-Variance | 0.796 | 0.790 | 0.515 | 0.540 | 0.975 | 0.883 |

## 3. Écart de Sharpe avec 1/N
| Stratégie | écart | intervalle 95 % | part ≤ 0 |
| --- | ---: | ---: | ---: |
| Variance minimale | -0.121 | [-0.46 ; +0.20] | 76% |
| Parité de risque | -0.012 | [-0.10 ; +0.07] | 62% |
| Diversification max | +0.104 | [-0.18 ; +0.37] | 23% |
| Max Sharpe | +0.013 | [-0.41 ; +0.38] | 49% |
| Mean-Variance | +0.093 | [-0.36 ; +0.49] | 35% |

| Sharpe par moitié | 2013 – mi-2019 | mi-2019 – 2025 |
| --- | ---: | ---: |
| 1/N | 0.95 | 0.58 |
| Variance minimale | 0.97 | 0.35 |
| Parité de risque | 0.99 | 0.53 |
| Diversification max | 1.12 | 0.61 |
| Max Sharpe | 1.05 | 0.50 |
| Mean-Variance | 0.87 | 0.78 |

## 4. Titres
- Sans les titres tardifs, même calendrier : 1/N 0.70, Variance minimale 0.57, Parité de risque 0.70, Diversification max 0.80
- 1/N, part des 5 premiers titres dans la somme des rendements (poids cibles) : 13% (NVDA, TPL, ANET, CIEN, RCL)
- Diversification max, part des 5 premiers titres dans la somme des rendements (poids cibles) : 30% (TPL, EQT, CMG, DPZ, NVDA)
