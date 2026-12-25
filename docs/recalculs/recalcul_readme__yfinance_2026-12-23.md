# Recalcul des chiffres du README

| Réglage | Valeur |
| --- | ---: |
| Snapshot de prix | `yfinance_2026-12-23` (source yfinance, 156 titres, 3519 séances, 2012-01-03 → 2025-12-30) |
| Empreinte SHA-256 des prix | `5606d6343cacbdc36b72f460182a914bdbd65195fd01a5f7eabfd692e77f5d45` |
| Constituants | `sp500_constituents_2026-12-20`, SHA-256 du fichier `921ad0908461a2ae9207100f3631ece51c932771b06770ad5f6048331cba2197` |
| Commit du code | `923958ee9a8f3358eef01ba80da3e8a915d704d1` |
| Bibliothèques | Python 3.13.5, numpy 2.3.4, pandas 2.3.3, cvxpy 1.9.0, clarabel 0.11.1 |
| Univers Σ / μ | StratifiedBySector(n_total=80, seed=42) ; StratifiedBySector(n_total=100, seed=42) |
| Fenêtre / détention | 252 / 21 séances, quotidien |
| Coûts / taux sans risque | 10 bps / 4 % |
| Portefeuille | long seulement, poids ≤ 10 %, rendements simples, CVXPYOptimizer (CLARABEL), aversion au risque 3 |
| μ du run Σ (max Sharpe) | EWMAMean(lam=0.97) |
| μ des stratégies | SampleMean |
| Σ des stratégies | Ledoit-Wolf |
| Estimateurs μ | SampleMean = SampleMean ; RollingMean = RollingMean(window=63) ; EWMAMean = EWMAMean(lam=0.94) ; JamesStein = JamesSteinMean ; PCAFactor = PCAFactorMean(n_factors=3) |
| Estimateurs Σ | Rolling-120 = RollingCovariance(window=120) ; EWMA λ=0.94 = EWMACovariance(lam=0.94, demean=False) ; EWMA λ=0.97 = EWMACovariance(lam=0.97, demean=False) ; IEWMA = IEWMACovariance(vol_halflife=63, corr_halflife=125, demean=False, clip=4.2, min_periods=20) ; Ledoit-Wolf = LedoitWolfCovariance ; OAS = OASCovariance ; Corr. constante = ConstantCorrelationCovariance(shrink=1) |
| Seuil d'absence | 20 séances |
| Avant / après B-039 | `clean_prices_in_sample` / `clean_prices`, même snapshot, mêmes réglages |

156 titres contrôlés sur les prix bruts ; plus longue absence après la première cotation : 0 séances (AEE), seuil 20 ; 22 titres cotés après la première séance. Prix ignorés, avant la cotation américaine : AMCR avant le 2019-06-11 (1778 prix), SW avant le 2024-07-08 (3146 prix). Prix répétés d'une séance à l'autre : au plus 19 % d'une fenêtre (NWS), seuil 25 %.

## 0. Univers et périodes

| Univers | titres après nettoyage | N 1re fenêtre | N dernière fenêtre | début des prix | début hors échantillon | fin | fenêtres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| univers Σ, avant | 67 | 67 | 67 | 2012-05-18 | 2013-05-23 | 2025-12-30 | 151 |
| univers Σ, après | 77 | 66 | 77 | 2012-01-03 | 2013-01-07 | 2025-12-30 | 156 |
| univers μ, avant | 87 | 87 | 87 | 2012-04-12 | 2013-04-17 | 2025-12-30 | 153 |
| univers μ, après | 99 | 86 | 98 | 2012-01-03 | 2013-01-07 | 2025-12-30 | 156 |

Avant et après ne couvrent pas forcément les mêmes dates ni les mêmes titres. Chaque « écart » (après − avant) est l'effet total du nettoyage : titres ajoutés, mais aussi date de départ différente, donc tout le calendrier de rebalancement décalé. Il ne mesure pas les seuls titres ajoutés.

## 1. IC de Spearman des estimateurs de μ (univers μ)

| Estimateur | IC avant | IC après | IC écart | Signes justes avant | Signes justes après | Signes justes écart | Fenêtres avec IC avant | Fenêtres avec IC après |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SampleMean | -0.0009 | 0.0147 | +0.0156 | 0.544 | 0.548 | +0.005 | 153/153 | 156/156 |
| RollingMean | -0.0044 | -0.0066 | -0.0023 | 0.513 | 0.518 | +0.005 | 153/153 | 156/156 |
| EWMAMean | -0.0018 | -0.0070 | -0.0052 | 0.515 | 0.519 | +0.003 | 153/153 | 156/156 |
| JamesStein | -0.0618 | -0.0223 | +0.0394 | 0.566 | 0.563 | -0.003 | 19/153 | 27/156 |
| PCAFactor | 0.0039 | 0.0154 | +0.0115 | 0.556 | 0.560 | +0.004 | 153/153 | 156/156 |

L'IC n'est pas défini quand μ est identique pour tous les titres (James-Stein qui rétrécit totalement vers la moyenne) : la moyenne ne porte que sur les fenêtres comptées ci-dessus. « n/a » : aucune.

## 2. Sharpe hors échantillon par stratégie (Σ = Ledoit-Wolf)

### Stratégies, univers Σ

| Stratégie | Sharpe avant | Sharpe après | Sharpe écart | CAGR % avant | CAGR % après | CAGR % écart | Vol % avant | Vol % après | Vol % écart | Replis avant | Replis après | Replis écart | Rotation par rebalancement avant | Rotation par rebalancement après | Rotation par rebalancement écart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/N | 0.587 | 0.691 | +0.103 | 14.06 | 15.94 | +1.88 | 17.13 | 17.29 | +0.16 | 0 | 0 | +0 | 0.0511 | 0.0546 | +0.0035 |
| Variance minimale | 0.579 | 0.621 | +0.042 | 11.91 | 12.33 | +0.41 | 13.65 | 13.41 | -0.25 | 0 | 0 | +0 | 0.2744 | 0.2731 | -0.0013 |
| Parité de risque | 0.580 | 0.674 | +0.094 | 13.07 | 14.57 | +1.49 | 15.64 | 15.67 | +0.03 | 0 | 0 | +0 | 0.0636 | 0.0667 | +0.0031 |
| Diversification max | 0.637 | 0.794 | +0.157 | 13.54 | 16.01 | +2.47 | 14.97 | 15.12 | +0.14 | 0 | 0 | +0 | 0.2827 | 0.2817 | -0.0010 |
| Mean-Variance (max_utility) | 0.610 | 0.793 | +0.184 | 15.99 | 20.83 | +4.84 | 19.67 | 21.22 | +1.55 | 0 | 0 | +0 | 0.5105 | 0.5269 | +0.0164 |
| Max Sharpe | 0.632 | 0.828 | +0.196 | 14.58 | 18.30 | +3.72 | 16.75 | 17.28 | +0.52 | 0 | 0 | +0 | 0.5007 | 0.5030 | +0.0023 |

### Stratégies, univers μ

| Stratégie | Sharpe avant | Sharpe après | Sharpe écart | CAGR % avant | CAGR % après | CAGR % écart | Vol % avant | Vol % après | Vol % écart | Replis avant | Replis après | Replis écart | Rotation par rebalancement avant | Rotation par rebalancement après | Rotation par rebalancement écart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/N | 0.684 | 0.698 | +0.014 | 15.66 | 15.86 | +0.21 | 17.04 | 17.01 | -0.04 | 0 | 0 | +0 | 0.0515 | 0.0521 | +0.0006 |
| Variance minimale | 0.464 | 0.576 | +0.113 | 10.27 | 11.77 | +1.50 | 13.52 | 13.48 | -0.04 | 0 | 0 | +0 | 0.2920 | 0.2944 | +0.0024 |
| Parité de risque | 0.655 | 0.685 | +0.030 | 14.28 | 14.71 | +0.43 | 15.70 | 15.63 | -0.06 | 0 | 0 | +0 | 0.0638 | 0.0646 | +0.0008 |
| Diversification max | 0.749 | 0.802 | +0.053 | 15.33 | 16.07 | +0.74 | 15.13 | 15.06 | -0.08 | 0 | 0 | +0 | 0.3038 | 0.3040 | +0.0001 |
| Mean-Variance (max_utility) | 0.591 | 0.790 | +0.199 | 16.46 | 21.12 | +4.66 | 21.07 | 21.66 | +0.59 | 0 | 0 | +0 | 0.5373 | 0.5403 | +0.0030 |
| Max Sharpe | 0.642 | 0.710 | +0.068 | 15.08 | 16.27 | +1.20 | 17.25 | 17.28 | +0.03 | 0 | 0 | +0 | 0.5194 | 0.5478 | +0.0284 |

### max_utility selon μ, univers μ

| Stratégie | Sharpe avant | Sharpe après | Sharpe écart | CAGR % avant | CAGR % après | CAGR % écart | Vol % avant | Vol % après | Vol % écart | Replis avant | Replis après | Replis écart | Rotation par rebalancement avant | Rotation par rebalancement après | Rotation par rebalancement écart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| max_utility / SampleMean | 0.591 | 0.790 | +0.199 | 16.46 | 21.12 | +4.66 | 21.07 | 21.66 | +0.59 | 0 | 0 | +0 | 0.5373 | 0.5403 | +0.0030 |
| max_utility / RollingMean | 0.717 | 0.651 | -0.066 | 18.30 | 17.44 | -0.86 | 19.95 | 20.66 | +0.70 | 0 | 0 | +0 | 1.0273 | 1.0507 | +0.0234 |
| max_utility / EWMAMean | 0.780 | 0.511 | -0.270 | 20.04 | 14.59 | -5.45 | 20.55 | 20.74 | +0.19 | 0 | 0 | +0 | 1.4757 | 1.5046 | +0.0289 |
| max_utility / JamesStein | 0.329 | 0.456 | +0.127 | 8.59 | 10.46 | +1.88 | 13.93 | 14.17 | +0.24 | 0 | 0 | +0 | 0.4183 | 0.4961 | +0.0777 |
| max_utility / PCAFactor | 0.399 | 0.547 | +0.148 | 12.75 | 16.70 | +3.94 | 21.96 | 23.22 | +1.26 | 0 | 0 | +0 | 0.5235 | 0.5480 | +0.0244 |

### Étendue des Sharpe (tableau du README)

| Stratégie | avant | après |
| --- | ---: | ---: |
| Max Diversification / Risk Parity | 0.58 – 0.75 | 0.67 – 0.80 |
| Équipondéré 1/N | 0.59 – 0.68 | 0.69 – 0.70 |
| Min Variance | 0.46 – 0.58 | 0.58 – 0.62 |
| Max Sharpe / Mean-Variance | 0.33 – 0.78 | 0.46 – 0.83 |

Étendue sur les deux univers de ce recalcul (et les 5 μ pour la dernière ligne). Non comparable aux fourchettes de juin, tirées de runs d'univers et de périodes différents.

## 3. Effet de l'estimateur de Σ (univers Σ)

### Variance minimale : on ne change que Σ

| Σ | CAGR % avant | CAGR % après | CAGR % écart | Vol % avant | Vol % après | Vol % écart | Sharpe avant | Sharpe après | Sharpe écart | Rotation par rebalancement avant | Rotation par rebalancement après | Rotation par rebalancement écart | Herfindahl avant | Herfindahl après | Herfindahl écart | Replis avant | Replis après | Replis écart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolling-120 | 11.18 | 12.73 | +1.55 | 13.71 | 13.45 | -0.26 | 0.524 | 0.649 | +0.125 | 0.5101 | 0.5169 | +0.0068 | 0.0728 | 0.0723 | -0.0005 | 0 | 0 | +0 |
| EWMA λ=0.94 | 10.22 | 9.78 | -0.44 | 13.76 | 13.73 | -0.04 | 0.452 | 0.421 | -0.031 | 1.0311 | 1.0331 | +0.0020 | 0.0774 | 0.0771 | -0.0003 | 0 | 0 | +0 |
| EWMA λ=0.97 | 10.09 | 10.81 | +0.72 | 13.48 | 13.38 | -0.11 | 0.452 | 0.509 | +0.058 | 0.7274 | 0.7327 | +0.0053 | 0.0741 | 0.0735 | -0.0006 | 0 | 0 | +0 |
| IEWMA | 10.94 | 11.64 | +0.71 | 13.58 | 13.37 | -0.20 | 0.511 | 0.572 | +0.061 | 0.3906 | 0.3913 | +0.0006 | 0.0723 | 0.0718 | -0.0005 | 0 | 0 | +0 |
| Ledoit-Wolf | 11.91 | 12.33 | +0.41 | 13.65 | 13.41 | -0.25 | 0.579 | 0.621 | +0.042 | 0.2744 | 0.2731 | -0.0013 | 0.0637 | 0.0631 | -0.0006 | 0 | 0 | +0 |
| OAS | 11.88 | 12.27 | +0.39 | 13.65 | 13.44 | -0.21 | 0.577 | 0.615 | +0.038 | 0.2826 | 0.2818 | -0.0008 | 0.0662 | 0.0658 | -0.0004 | 0 | 0 | +0 |
| Corr. constante | 11.04 | 11.77 | +0.73 | 14.59 | 14.47 | -0.12 | 0.482 | 0.537 | +0.054 | 0.1661 | 0.1696 | +0.0035 | 0.0747 | 0.0744 | -0.0003 | 0 | 0 | +0 |

| Étendue (max − min) | avant | après |
| --- | ---: | ---: |
| CAGR % | 1.82 | 2.95 |
| Vol % | 1.11 | 1.10 |
| Sharpe | 0.128 | 0.228 |

### Max Sharpe : on ne change que Σ

| Σ | CAGR % avant | CAGR % après | CAGR % écart | Vol % avant | Vol % après | Vol % écart | Sharpe avant | Sharpe après | Sharpe écart | Rotation par rebalancement avant | Rotation par rebalancement après | Rotation par rebalancement écart | Herfindahl avant | Herfindahl après | Herfindahl écart | Replis avant | Replis après | Replis écart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolling-120 | 12.63 | 10.73 | -1.90 | 15.89 | 16.34 | +0.44 | 0.543 | 0.412 | -0.131 | 1.0706 | 1.1155 | +0.0449 | 0.0861 | 0.0862 | +0.0001 | 1 | 0 | -1 |
| EWMA λ=0.94 | 11.25 | 10.68 | -0.56 | 15.75 | 15.95 | +0.20 | 0.460 | 0.419 | -0.041 | 1.0766 | 1.1126 | +0.0360 | 0.0859 | 0.0860 | +0.0001 | 1 | 0 | -1 |
| EWMA λ=0.97 | 12.25 | 10.14 | -2.11 | 15.81 | 16.14 | +0.33 | 0.522 | 0.380 | -0.141 | 1.0851 | 1.1246 | +0.0394 | 0.0862 | 0.0863 | +0.0001 | 1 | 0 | -1 |
| IEWMA | 11.93 | 10.02 | -1.91 | 15.89 | 16.39 | +0.50 | 0.499 | 0.367 | -0.132 | 1.1022 | 1.1557 | +0.0534 | 0.0874 | 0.0871 | -0.0004 | 1 | 0 | -1 |
| Ledoit-Wolf | 11.86 | 9.92 | -1.93 | 15.98 | 16.56 | +0.58 | 0.492 | 0.358 | -0.134 | 1.1045 | 1.1509 | +0.0464 | 0.0857 | 0.0858 | +0.0001 | 1 | 0 | -1 |
| OAS | 11.82 | 9.91 | -1.91 | 15.96 | 16.53 | +0.57 | 0.490 | 0.357 | -0.132 | 1.1047 | 1.1524 | +0.0478 | 0.0862 | 0.0864 | +0.0002 | 1 | 0 | -1 |
| Corr. constante | 10.79 | 8.43 | -2.36 | 16.82 | 17.44 | +0.61 | 0.403 | 0.254 | -0.149 | 1.1762 | 1.2370 | +0.0608 | 0.0870 | 0.0873 | +0.0003 | 1 | 0 | -1 |

| Étendue (max − min) | avant | après |
| --- | ---: | ---: |
| CAGR % | 1.84 | 2.30 |
| Vol % | 1.07 | 1.49 |
| Sharpe | 0.140 | 0.165 |

Rotation par rebalancement : montants échangés par le moteur, contre les poids dérivés, achat initial exclu. Elle ne se compare ni à l'« Average turnover » des rapports de juin (une moyenne par séance), ni à celui des moteurs actuels (par rebalancement, achat initial compris).

### Qualité statistique de Σ (moyenne des fenêtres)

| Σ | Conditionnement avant | Conditionnement après | Conditionnement écart | Instabilité avant | Instabilité après | Instabilité écart | Log-vraisemblance avant | Log-vraisemblance après | Log-vraisemblance écart | Erreur de vol avant | Erreur de vol après | Erreur de vol écart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolling-120 | 1861.8 | 2481.7 | +619.8 | 0.3228 | 0.2666 | -0.0562 | 132.36 | 133.37 | +1.01 | 0.00360 | 0.00364 | +0.00003 |
| EWMA λ=0.94 | 21365.4 | 31233.4 | +9868.0 | 0.9198 | 0.8920 | -0.0278 | -466.57 | -695.15 | -228.58 | 0.00322 | 0.00318 | -0.00003 |
| EWMA λ=0.97 | 2612.4 | 3300.3 | +687.9 | 0.6203 | 0.5520 | -0.0683 | 98.98 | 93.72 | -5.26 | 0.00327 | 0.00333 | +0.00006 |
| IEWMA | 662.8 | 799.4 | +136.6 | 0.2584 | 0.2042 | -0.0543 | 177.03 | 189.68 | +12.64 | 0.00358 | 0.00367 | +0.00010 |
| Ledoit-Wolf | 201.9 | 219.0 | +17.1 | 0.1632 | 0.1330 | -0.0302 | 188.20 | 202.08 | +13.89 | 0.00381 | 0.00380 | -0.00001 |
| OAS | 306.3 | 332.6 | +26.3 | 0.1669 | 0.1344 | -0.0325 | 185.98 | 198.63 | +12.65 | 0.00387 | 0.00387 | -0.00001 |
| Corr. constante | 104.1 | 122.4 | +18.3 | 0.1486 | 0.1115 | -0.0372 | 184.06 | 196.61 | +12.55 | 0.00395 | 0.00398 | +0.00004 |

Log-vraisemblance : quand le nombre de titres change d'une fenêtre à l'autre, elle ne se compare qu'entre estimateurs d'une même colonne.
