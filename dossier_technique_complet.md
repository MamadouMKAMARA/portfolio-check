# Dossier technique complet — Portfolio Lab
## Tout le contenu mathématique du projet

> **But.** Référence exhaustive : théorie de Markowitz, formules, méthodes de résolution,
> hypothèses qui marchent le mieux pour chaque estimateur, contraintes, métriques d'évaluation
> (à quoi elles servent, ce qu'elles représentent, leur formule, comment les calculer).
> **Notation :** $w$ = poids ($N$ actifs), $\mu$ = rendements espérés, $\Sigma$ = covariance,
> $r_f$ = taux sans risque, $\mathbf{1}$ = vecteur de 1, $T$ = nb d'observations, $k$ = périodes/an.

---

## 0. Le pipeline en une image

```
Univers → Prix ajustés → Rendements → Estimer μ (rendement) et Σ (risque)
        → Annualiser (×k) → Optimiser sous contraintes → Poids w
        → Backtest hors échantillon → Métriques (Sharpe, drawdown, …)
```

Deux familles de questions, deux familles de métriques :
1. **La qualité des ingrédients** : μ se prédit-il (`mean_eval`) ? Σ est-il bon (`cov_eval`) ?
2. **La qualité du portefeuille** : performance/risque de la stratégie (`backtest`, `metrics`).

---

## 1. Fondations de Markowitz (1952)

### 1.1 Les deux moments
- **Rendement du portefeuille** : $\boxed{\mu_p = w^\top \mu = \sum_i w_i \mu_i}$ — linéaire en $w$.
- **Variance (risque) du portefeuille** :
$$\boxed{\sigma_p^2 = w^\top \Sigma w = \underbrace{\sum_i w_i^2\sigma_i^2}_{\text{risques propres}} + \underbrace{\sum_{i\neq j} w_iw_j\sigma_{ij}}_{\text{co-mouvements}}}$$
**Idée-clé** : le risque n'est PAS la moyenne des risques. Les covariances (hors-diagonale)
peuvent le réduire → c'est là qu'agit la **diversification**.

### 1.2 Covariance et corrélation
$$\sigma_{ij} = \mathbb{E}[(r_i-\mu_i)(r_j-\mu_j)], \qquad \rho_{ij} = \frac{\sigma_{ij}}{\sigma_i\sigma_j}\in[-1,1], \qquad \sigma_{ij}=\rho_{ij}\sigma_i\sigma_j$$
$\Sigma$ est **symétrique** et **semi-définie positive (PSD)** : $w^\top\Sigma w\ge 0$ (une variance
est positive). C'est cette propriété qui rend l'optimisation **convexe**.

### 1.3 Diversification (cas $\rho$ constant) — à connaître par cœur
$N$ actifs équipondérés, même vol $\sigma$, même corrélation $\rho$ :
$$\sigma_p^2 = \frac{\sigma^2}{N} + \frac{N-1}{N}\rho\sigma^2 \xrightarrow[N\to\infty]{} \rho\sigma^2$$
Le risque **idiosyncratique** ($\sigma^2/N$) disparaît ; reste le risque **systématique** ($\rho\sigma^2$),
non diversifiable. **On ne peut pas diversifier en dessous du risque de marché.**

### 1.4 Frontière efficiente
Ensemble des portefeuilles **Pareto-optimaux** (risque minimal pour un rendement donné) :
$$\min_w\ w^\top\Sigma w \quad\text{s.c.}\quad w^\top\mu=\mu^*,\ \ w^\top\mathbf1=1$$
C'est une **hyperbole** dans le plan $(\sigma,\mu)$ (parabole dans $(\sigma^2,\mu)$). Sa pointe
gauche = le portefeuille à variance minimale (MVP).

### 1.5 MVP — portefeuille à variance minimale
$$\min_w w^\top\Sigma w \ \text{s.c.}\ w^\top\mathbf1=1 \quad\Rightarrow\quad \boxed{w_{\text{MVP}}=\frac{\Sigma^{-1}\mathbf1}{\mathbf1^\top\Sigma^{-1}\mathbf1}}$$
**Propriété centrale : ne dépend QUE de $\Sigma$, pas de $\mu$** → le plus robuste.

### 1.6 Portefeuille tangent — ratio de Sharpe maximal
$$S(w)=\frac{w^\top\mu - r_f}{\sqrt{w^\top\Sigma w}}, \qquad \boxed{w_{\text{tan}}=\frac{\Sigma^{-1}(\mu-r_f\mathbf1)}{\mathbf1^\top\Sigma^{-1}(\mu-r_f\mathbf1)}}$$
**Théorème de séparation à deux fonds (Tobin)** : avec un actif sans risque, tout investisseur
optimal détient une combinaison de l'actif sans risque et **du même** portefeuille tangent.
⚠️ **Dépend fortement de $\mu$** → instable (« error-maximizing machine », Michaud 1989).

### 1.7 Utilité moyenne-variance
$$U(w)=w^\top\mu - \tfrac12\gamma\,w^\top\Sigma w, \qquad \gamma=\text{aversion au risque}$$
$\gamma\to\infty$ → MVP ; $\gamma\to 0$ → max rendement. Exact si utilité quadratique **ou**
rendements gaussiens.

---

## 2. Données : rendements, fréquences, annualisation

### 2.1 Rendements (`returns.py`)
| | Simple | Log |
|---|---|---|
| Formule | $r_t=\dfrac{P_t-P_{t-1}}{P_{t-1}}$ | $r_t=\ln\dfrac{P_t}{P_{t-1}}$ |
| Agrégation **portefeuille** | **exacte** : $r_p=\sum_i w_ir_i$ | approchée |
| Agrégation **temporelle** | $\prod(1+r_t)$ | **additive** : $\sum r_t$ |
| Choix du projet | **défaut** (car optim = problème transversal) | optionnel |

### 2.2 Fréquences & annualisation (`frequencies.py`)
$k=$ {daily : 252, weekly : 52, monthly : 12, yearly : 1}. Ré-échantillonnage = **dernier prix**
de la période (`resample().last()`).
$$\boxed{\mu_{\text{an}}=k\,\mu,\qquad \Sigma_{\text{an}}=k\,\Sigma,\qquad \sigma_{\text{an}}=\sqrt{k}\,\sigma}$$
**Hypothèse i.i.d.** : la variance d'une somme de $k$ rendements indépendants est $k\sigma^2$ →
l'écart-type croît en $\sqrt k$ (« racine du temps »), pas en $k$.
**Quand ça casse** : autocorrélation et *volatility clustering* (GARCH) violent l'i.i.d. →
l'annualisation par $\sqrt k$ est approximative. Convention assumée et documentée en un seul endroit.

---

## 3. Estimation de μ — le rendement attendu (`estimators.py`)

> **Interface** : `estimate(returns T×N) → vecteur (N,)` PAR PÉRIODE.
> **Vérité dérangeante** : $\mu$ est le paramètre **le plus bruité**. L'erreur-type de la moyenne
> est $se(\hat\mu_i)\approx \sigma_i/\sqrt T$ : avec 1 an (T≈252) et $\sigma\!\approx\!1\%$/jour,
> $se\approx 0{,}06\%$/jour ≈ le signal lui-même → quasi inestimable (cf. §10.A, IC≈0).

| Estimateur | Formule | Idée / hypothèse qui marche le mieux |
|---|---|---|
| **Moyenne empirique** `SampleMean` | $\hat\mu_i=\frac1T\sum_t r_{it}$ | référence non biaisée ; OK si $T\gg N$, mais très bruitée |
| **James-Stein** `JamesSteinMean` | $\hat\mu = \bar\mu_g\mathbf1 + (1-\phi)(\hat\mu_{\text{emp}}-\bar\mu_g\mathbf1)$, $\phi=\min\!\big(1,\frac{(N-3)\overline{v}}{\sum_i(\hat\mu_i-\bar\mu_g)^2}\big)$, $v_i=s_i^2/T$ | **rétrécit** vers la moyenne globale $\bar\mu_g$ ; gagne quand les vrais μ sont proches (peu dispersés) → réduit l'erreur d'estimation |
| **EWMA** `EWMAMean` | $\hat\mu_i=\sum_t w_t r_{it}$, $w_t\propto(1-\lambda)\lambda^{T-1-t}$, $\sum w_t=1$ | poids décroissants vers le passé ; gagne si **dérive récente** du rendement (λ=0,94) |
| **Moyenne glissante** `RollingMean` | moyenne sur les `window` (63) derniers jours | capte un régime récent ; compromis fenêtre courte (bruit) / longue (périmé) |
| **Facteurs ACP** `PCAFactorMean` | $\hat\mu=V_kV_k^\top\,\mu_{\text{emp}}$, $V_k$=$k$ premières directions principales (SVD des rendements centrés) | **débruite** : ne garde que la part de μ dans le sous-espace factoriel dominant (APT) |
| **Black-Litterman** `BlackLittermanMean` | $\pi=\delta\Sigma w_{mkt}$ ; $\Omega=\tau\,\mathrm{diag}(P\Sigma P^\top)$ ; $\mu_{BL}=M^{-1}[(\tau\Sigma)^{-1}\pi+P^\top\Omega^{-1}q]$, $M=(\tau\Sigma)^{-1}+P^\top\Omega^{-1}P$ | combine l'**équilibre de marché** (prior CAPM $\pi$) avec des **vues** $q$ ; gagne si on a une info externe crédible |
| **ML / facteurs** `MLMeanEstimator` (`ml_model.py`) | régression **cross-sectionnelle** (Ridge / RF / ensemble, ou composite *factor* à signe fixe) sur des features (momentum, vol, RSI, distance aux MA) → prédit le rendement futur | seule voie pour **viser IC>0** ; en pratique le ML flexible **sur-apprend** (IC test < 0), seuls quelques facteurs robustes (low-vol, tendance) gardent un IC test légèrement positif |

**À retenir** : aucun de ces estimateurs ne fait émerger de signal (IC ≈ 0, §10.A) — c'est le
résultat central. James-Stein / Black-Litterman **réduisent l'erreur** mais ne **créent pas** de
prédiction. De même, un modèle **ML sur features** (`ml_model.py`) ne dégage **pas** d'IC OOS
robuste : le signal factoriel est réel mais **minuscule et régime-dépendant** (low-vol, tendance),
et un modèle trop flexible le sur-apprend (IC d'entraînement positif, IC test négatif).

---

## 4. Estimation de Σ — le risque (`estimators.py`)

> **Interface** : `estimate(returns T×N) → matrice N×N` PAR PÉRIODE. Toutes PSD (sauf empirique mal
> conditionnée si $N\gtrsim T$).

| Estimateur | Formule | Hypothèse / quand c'est le meilleur |
|---|---|---|
| **Empirique** `EmpiricalCovariance` | $\hat\Sigma=\frac1{T-1}\sum_t(r_t-\bar r)(r_t-\bar r)^\top$ | non biaisée ; **meilleure si $T\gg N$** ; singulière/instable si $N\gtrsim T$ |
| **Glissante** `RollingCovariance` | empirique sur les `window` (60) derniers jours | capte le **régime récent** ; « effet fantôme » quand un choc sort de la fenêtre |
| **EWMA** `EWMACovariance` | $\hat\Sigma=(X\sqrt w)^\top(X\sqrt w)$, $w_t\propto(1-\lambda)\lambda^{T-1-t}$ | **PSD par construction** (Gram) ; **volatility clustering** : pondère le récent (λ=0,94 daily / 0,97 monthly). Réactif mais rang effectif faible → **conditionnement médiocre** |
| **IEWMA** `IEWMACovariance` | $\sigma_i$ par EWMA **lente** de $r_i^2$ ; corrélation $R$ par EWMA **rapide** sur $z_t=r_t/\sigma_t$ ; $\Sigma=DRD$, $D=\mathrm{diag}(\sigma)$ | hypothèse : **vol et corrélation évoluent à des vitesses différentes**. Plus stable en niveau de risque que l'EWMA simple |
| **Ledoit-Wolf** `LedoitWolfCovariance` | $\hat\Sigma=(1-\delta)S+\delta F$, $\delta\in[0,1]$ minimise l'erreur quadratique attendue | **shrinkage** : biais volontaire pour réduire la variance d'estimation. **Meilleur si $N\gtrsim T$** ; **excellent conditionnement** |
| **OAS** `OASCovariance` | shrinkage type Ledoit-Wolf, $\delta$ « oracle » | $\delta$ souvent mieux calibré sur **petits échantillons gaussiens** |
| **Corrélation constante** `ConstantCorrelationCovariance` | remplace toutes les corrélations par leur **moyenne** $\bar\rho$, garde les variances : $\sigma_{ij}=\bar\rho\,\sigma_i\sigma_j$ | Elton-Gruber ; cible très **bien conditionnée**, forte si un **facteur de marché commun** domine |

**Compromis fondamental** : empirique/rolling = équipondérés (statiques) ; EWMA/IEWMA = dynamique
**temporel** (réactivité) ; Ledoit-Wolf/OAS/Corr-constante = régularisation **transversale**
(conditionnement). **Réactivité ↔ conditionnement** : l'EWMA gagne en réactivité, perd en
conditionnement ; le shrinkage l'inverse.

> ⚠️ **EWMA `demean=False`** (défaut) : estime $\mathbb{E}[rr^\top]$ (moment d'ordre 2 non centré),
> pas $\mathrm{Cov}(r)=\mathbb{E}[rr^\top]-\mu\mu^\top$. En quotidien $\mu\mu^\top$ est négligeable →
> convention RiskMetrics, à assumer. **Demi-vie EWMA** : $\ln 2/\ln(1/\lambda)\approx 11$ j (λ=0,94) —
> et **pas** 74 j (qui est l'horizon couvrant 99 % du poids).

> 🧪 **Détection de chocs (`notebooks/simulation.py`)** : sur une **simulation à choc de volatilité
> injecté** (×3 à une date connue), on mesure le **délai de détection** de chaque estimateur (nb de
> jours avant que sa vol prévue franchisse la mi-chemin vers le nouveau niveau). EWMA λ=0,94 (~21 j)
> et IEWMA (~26 j) réagissent **~3× plus vite** que l'empirique / Ledoit-Wolf (~73 j) : c'est le
> revers concret du compromis **réactivité ↔ conditionnement**.

---

## 5. Fonctions objectif (`config.objective`)

| Objectif | Problème | Dépend de μ ? | Nature | Solution |
|---|---|---|---|---|
| `min_variance` | $\min_w w^\top\Sigma w$ | **non** | QP convexe | la plus **robuste** |
| `max_sharpe` | $\max_w \frac{w^\top\mu-r_f}{\sqrt{w^\top\Sigma w}}$ | **oui (fort)** | quasi-concave (reformulable) | tangent, **instable** |
| `max_return` | $\max_w w^\top\mu$ | oui | LP | **dégénérée** (un coin) |
| `max_utility` | $\max_w w^\top\mu-\tfrac12\gamma w^\top\Sigma w$ | oui | QP concave | réglée par $\gamma$ |
| `target_return` | $\min_w w^\top\Sigma w$ s.c. $w^\top\mu=\mu^*$ | oui | QP convexe | un point de la frontière |

Toujours sous $\sum_i w_i=1$, plus optionnellement $w_i\ge0$ (long-only) et $w_i\le w_{\max}$.

---

## 6. Méthodes de résolution — les optimiseurs (`optimizers.py`)

### 6.1 `AnalyticLagrangian` — formes fermées (égalités seulement)
Minimise une forme quadratique sous contraintes d'**égalité** via multiplicateurs de Lagrange
$\mathcal L = w^\top\Sigma w - \lambda(w^\top\mu-\mu^*) - \gamma(w^\top\mathbf1-1)$ ; on dérive, on
annule, on résout le système linéaire.
- `min_variance` → $w=\Sigma^{-1}\mathbf1/(\mathbf1^\top\Sigma^{-1}\mathbf1)$
- `max_sharpe` → $w=\Sigma^{-1}(\mu-r_f\mathbf1)/(\mathbf1^\top\Sigma^{-1}(\mu-r_f\mathbf1))$
- `target_return` → $w=\Sigma^{-1}(\lambda_1\mu+\lambda_2\mathbf1)$ avec
$A=\mathbf1^\top\Sigma^{-1}\mu,\ B=\mu^\top\Sigma^{-1}\mu,\ C=\mathbf1^\top\Sigma^{-1}\mathbf1,\ D=BC-A^2$,
$\lambda_1=\frac{C\mu^*-A}{D},\ \lambda_2=\frac{B-A\mu^*}{D}$.
**Hypothèse** : $\Sigma$ inversible. **Limite** : ignore les inégalités (peut sortir des poids < 0).
Sert de **référence théorique** et de test.

### 6.2 `CVXPYOptimizer` (défaut) — programmation convexe (solveur **CLARABEL** épinglé)
- `min_variance` / `max_utility` / `target_return` : QP standard `cp.quad_form`.
- `max_return` : programme linéaire (solution en coin).
- `max_sharpe` : le ratio n'est pas concave → **reformulation de Cornuéjols-Schaible** :
$$\min_y\ y^\top\Sigma y \quad\text{s.c.}\quad (\mu-r_f)^\top y=1,\ y\ge0 \quad\Rightarrow\quad w=\frac{y}{\sum_i y_i}$$
Le plafond $w_i\le w_{\max}$ devient $y_i\le w_{\max}\sum_j y_j$ (homogénéité). **Faisable
seulement s'il existe un portefeuille à excès de rendement positif** ; sinon → erreur explicite
(comptée en *fallback* par le backtest).
- `cp.psd_wrap(Σ)` force le traitement PSD malgré des valeurs propres ~0⁻ numériques.
**Pourquoi le défaut** : convexité → optimum **global** garanti ; passe à l'échelle ($N\approx500$).

### 6.3 `ScipyOptimizer` (SLSQP)
Sequential Least-Squares Quadratic Programming : approxime localement par un QP à chaque itération,
gère égalités + inégalités + bornes. **Gradient numérique** → plus lent, peut tomber dans un
**optimum local** sur le Sharpe (non convexe), sensible au point de départ $w_0=1/N$.

### 6.4 `DifferentialEvolutionOptimizer`
Métaheuristique **évolutionnaire sans gradient** : population de solutions recombinées/mutées,
sélection des meilleures. Recherche **globale** stochastique. Normalise par `clip(0)+renorm`.
**Lent** → petits univers ($N\lesssim30$). Reproductible (`seed`).

| Méthode | Convexité requise | Contraintes d'inégalité | Optimum | Échelle |
|---|---|---|---|---|
| Lagrangien | — (forme fermée) | ❌ | exact (égalités) | grande |
| CVXPY | oui | ✅ | **global** | grande (N≈500) |
| SLSQP | non | ✅ | local | moyenne |
| Diff. Evolution | non | via pénalité | global (stochastique) | petite (N≲30) |

---

## 7. Contraintes (`config`)
- $\sum_i w_i=1$ : **budget** pleinement investi (toujours).
- $w_i\ge0$ (**long-only**) : pas de vente à découvert → **régularise** fortement (Jagannathan-Ma
  2003 : agit comme un **shrinkage implicite de Σ**).
- $w_i\le w_{\max}$ : **plafond de concentration** → diversification forcée, baisse le Herfindahl.
- ⚠️ **Garde-fou de dégénérescence** : si $N\times w_{\max}\approx 1$, l'espace admissible se réduit
  à 1/N et **tous** les objectifs donnent le même portefeuille. Viser **$N\times w_{\max}\ge 2$**
  (idéalement ≥ 3). Vérifié automatiquement par `RunReport`.

---

## 8. Allocations basées risque — comparateurs de référence (`optimizers.py`)
Elles **ignorent μ** → robustes par construction (sauf les **poids aléatoires**, pure référence
naïve). Plafonnées au même $w_{\max}$ que les objectifs (comparaison « toutes choses égales »).

| Méthode | Formule | Idée |
|---|---|---|
| **Équipondéré 1/N** `EqualWeight` | $w_i=1/N$ | référence **difficile à battre** OOS (DeMiguel 2009) |
| **Poids aléatoires** `RandomWeight` | $w\sim\text{Dirichlet}(\mathbf1)$ plafonné, **redessiné à chaque rebalancement** | référence « **zéro intelligence** » (le singe de Malkiel) ; turnover élevé → coûts élevés. À battre, sinon l'optimisation n'apporte rien |
| **Inverse-vol** `InverseVolatility` | $w_i\propto 1/\sigma_i$ (diagonale de Σ seule) | ignore les corrélations |
| **Parité de risque** `RiskParity` | $\min_w\sum_i(RC_i-\tfrac{\sigma_p^2}{N})^2$, $RC_i=w_i(\Sigma w)_i$ | chaque actif **contribue également au risque** (ERC). Résolu par SLSQP |
| **Diversification max** `MaxDiversification` | $\max_w\dfrac{w^\top\sigma}{\sqrt{w^\top\Sigma w}}$ | Choueifaty-Coignard : maximise le ratio de diversification |

- **Contribution marginale au risque** : $\dfrac{\partial\sigma_p}{\partial w_i}=\dfrac{(\Sigma w)_i}{\sigma_p}$ ;
  **contribution au risque** : $RC_i=w_i(\Sigma w)_i$, avec $\sum_i RC_i=\sigma_p^2$.

---

## 9. Markowitz++ — formulation institutionnelle (`markowitz.py`)
Optimiseur **unifié** QP (ou **SOCP** si robustesse) consommant un `ConstraintSet` (contraintes
dures) et un `PenaltySet` (pénalités molles) :
$$\max_w\ \mu^\top w - \tfrac12\gamma_{\text{risk}}\,w^\top\Sigma w - \gamma_{\text{turn}}\|w-w_0\|_1 - \gamma_{\text{trade}}\,\kappa^\top|w-w_0| - \gamma_{\text{lev}}(\|w\|_1-1)_+ - \kappa_\mu\,\|\Omega^{1/2}w\|_2$$
$$\text{s.c.}\quad \mathbf1^\top w=\text{budget},\quad \text{bornes},\quad \|w\|_1\le L,\quad \|w-w_0\|_1\le T_{\max}$$
- $w_0$ = portefeuille **précédent** (mémoire) → turnover/coûts.
- **Terme de robustesse $\mu$** : $\kappa_\mu\|\Omega^{1/2}w\|_2$ (incertitude ellipsoïdale sur μ) →
  rend le problème **SOCP** (cône du second ordre). $\Omega=\mathrm{diag}(se^2)$ avec
  $se^2(\hat\mu_{\text{an}})=\mathrm{diag}(\Sigma_{\text{an}})\cdot k/T$ (incertitude énorme sur μ).
- **5 variantes** (`make_variant`) : *standard* (mean-variance nu), *linear* (bornes + levier=1),
  *operational* (turnover borné + coûts), *robust* (robustesse μ), *pp* (tout, modéré).
- **Calibration** par montée de coordonnées (×1,25 / ×0,80) sur un score
  $\text{Sharpe} - \lambda_{\text{turn}}\cdot\text{turnover} - \lambda_{\text{dd}}\cdot|\text{MaxDD}|$.
- **Sensibilité des poids** : variation L1 des poids sous perturbation ±20 % de μ et Σ (robustesse).

---

## 10. Métriques d'évaluation — à quoi elles servent, formule, calcul

### 10.A Évaluer μ : sait-on PRÉDIRE le rendement ? (`mean_eval.py`)
On compare, fenêtre par fenêtre, $\hat\mu$ (estimé sur le train) au rendement **réalisé** sur le
test (jamais vu).

| Métrique | À quoi ça sert / ce que ça représente | Formule | Calcul |
|---|---|---|---|
| **IC de Spearman** ⭐ | LA métrique : $\hat\mu$ **ordonne**-t-il bien les actifs ? (l'optim ne dépend que de l'ordre) | $\mathrm{corr}\big(\mathrm{rang}(\hat\mu),\,\mathrm{rang}(r_{\text{réalisé}})\big)$ | corrélation de Pearson sur les **rangs** |
| **IC de Pearson** | corrélation de **niveau** (pas seulement l'ordre) | $\mathrm{corr}(\hat\mu, r_{\text{réalisé}})$ | `np.corrcoef` |
| **Hit-rate** | prévision **directionnelle** (bon signe ?) | $\frac1N\sum_i \mathbb1[\mathrm{sign}(\hat\mu_i)=\mathrm{sign}(r_i)]$ | 50 % = pile ou face |
| **RMSE** | erreur de niveau | $\sqrt{\frac1N\sum_i(\hat\mu_i-r_i)^2}$ | — |
| **MAE** | erreur absolue | $\frac1N\sum_i|\hat\mu_i-r_i|$ | — |
| **WMAPE** | MAPE robuste (le MAPE explose quand $r\approx0$) | $\sum_i|\hat\mu_i-r_i|/\sum_i|r_i|$ | — |

> **Repère** : IC = 0 → aucune info ; IC ≈ 0,02–0,05 → déjà « bon ». **Résultat du projet : IC ≈ 0**
> pour tous les estimateurs (au niveau du hasard). C'est ça qu'il faut savoir défendre.

### 10.B Évaluer Σ : la matrice de risque est-elle bonne ? (`cov_eval.py`)
On prédit $\Sigma$ sur le train, on confronte aux rendements/covariance **réalisés** du test.

| Métrique | À quoi ça sert / ce que ça représente | Formule |
|---|---|---|
| **Log-vraisemblance gaussienne** ⭐ | capacité **prédictive** : Σ rend-il les rendements futurs « probables » ? (haut = mieux) | $\frac1{T}\sum_t -\tfrac12\big[N\ln 2\pi + \ln|\Sigma| + r_t^\top\Sigma^{-1}r_t\big]$ |
| **RMSE / MAE de covariance** | proximité élément-à-élément à la covariance réalisée | $\sqrt{\overline{(\Sigma_{\text{pred}}-\Sigma_{\text{réel}})^2}}$ ; $\overline{|\cdot|}$ |
| **Erreur de Frobenius** | distance matricielle globale | $\|\Sigma_{\text{pred}}-\Sigma_{\text{réel}}\|_F$ |
| **Erreur de prévision de vol** | la vol annoncée du portefeuille 1/N se réalise-t-elle ? | $\big|\sqrt{w^\top\Sigma_{\text{pred}}w}-\sigma_{\text{réel}}\big|$, $w=1/N$ |
| **Conditionnement** ⭐ | **stabilité numérique** de l'inversion (élevé = instable, poids erratiques) | $\kappa=\lambda_{\max}/\lambda_{\min}$ (valeurs propres de Σ) |
| **Stabilité temporelle** | l'estimateur saute-t-il d'une fenêtre à l'autre ? | $\overline{\|\Sigma_t-\Sigma_{t-1}\|_F/\|\Sigma_{t-1}\|_F}$ |
| **Découpage par régime** | dégradation en **crise** vs **calme** (fenêtres triées par vol réalisée, seuil = quantile 0,75) | moyenne des métriques par régime |

> **Résultat du projet** : le **rendement** d'un portefeuille min-variance est ~identique quel que
> soit l'estimateur, mais le **conditionnement** varie de ~40 (Ledoit-Wolf, Corr-constante) à ~900+
> (EWMA). Σ agit sur la **stabilité**, pas sur le rendement.

### 10.C Évaluer le portefeuille : performance & risque (`backtest.py`, `metrics.py`)
Toutes calculées sur la série de rendements **hors échantillon** ; NAV = valeur cumulée.

| Métrique | Ce que ça représente | Formule |
|---|---|---|
| **Rendement total** | gain cumulé | $\text{NAV}_T-1$ |
| **CAGR** | rendement annualisé composé | $\text{NAV}_T^{\,k/T}-1$ |
| **Volatilité annualisée** | ampleur des fluctuations | $\mathrm{std}(r)\sqrt{k}$ (ddof=1) |
| **Sharpe** ⭐ | rendement **excédentaire** par unité de risque | $(\text{CAGR}-r_f)/\sigma_{\text{an}}$ |
| **Sortino** | comme Sharpe mais ne pénalise que le **risque baissier** | $(\text{rdt an}-r_f)/\sigma_{\text{down}}$, $\sigma_{\text{down}}=\sqrt{\overline{\min(r-r_{f,p},0)^2}}\,\sqrt k$ |
| **Max drawdown** | pire perte depuis un plus-haut | $\min_t(\text{NAV}_t/\max_{s\le t}\text{NAV}_s-1)$ |
| **Calmar** | rendement vs pire perte | $\text{CAGR}/|\text{MaxDD}|$ |
| **VaR $\alpha$** | perte non dépassée au seuil $\alpha$ (5 %) | $-\,\text{quantile}_\alpha(r)$ |
| **CVaR / Expected Shortfall** | perte **moyenne au-delà** de la VaR | $-\,\mathbb{E}[r\mid r\le \text{quantile}_\alpha(r)]$ |
| **Skewness** | asymétrie de la distribution | moment d'ordre 3 normalisé |
| **Kurtosis** | épaisseur des queues (chocs extrêmes) | moment d'ordre 4 normalisé (excès) |
| **Tracking error** | écart de risque au benchmark | $\mathrm{std}(r_{\text{strat}}-r_{\text{bench}})\sqrt k$ |
| **Turnover** | rotation = coût d'implémentation | $\overline{\|w_t-w_{t-1}\|_1}$ (L1, moyenne par rebalancement) |
| **Coût de transaction** | frais appliqués au turnover | $\text{turnover}\times \text{bps}/10^4$ |
| **Herfindahl** | **concentration** ($1/H$ = nb d'actifs effectifs) | $H=\sum_i w_i^2$ |

> Le **Sharpe** du projet utilise un CAGR (géométrique) au numérateur et une vol arithmétique au
> dénominateur — convention répandue (écart ≈ $\sigma^2/2$ vs le Sharpe « papier »), à assumer.

---

## 11. Méthodologie de backtest hors échantillon (`backtest.py`)
**Walk-forward (fenêtre glissante)** :
1. **Train** = 252 jours passés → estimer μ, Σ → annualiser → optimiser → poids $w$.
2. **Test** = 21 jours suivants → appliquer $w$ → mesurer le rendement réalisé.
3. **Glisser** de 21 jours, recommencer (≈150 rebalancements sur 13 ans).

Garde-fous (corrections d'audit intégrées) :
- **Anti look-ahead** : sélection des actifs disponibles **par fenêtre** (`dropna` dans la boucle,
  pas globalement → pas de présupposé sur les « survivants »).
- **Coûts symétriques** : la stratégie **et** le benchmark 1/N paient leur turnover.
- **Sharpe net de $r_f$** ; benchmark traité à l'identique.
- **Fallback compté** : un `max_sharpe` infaisable bascule en 1/N **visible** (`Fallback count`),
  jamais silencieux.
- **Convention d'exécution** : décision au close de la barre, application au close (à mentionner).

**Validation croisée** : mêmes μ, Σ injectés dans `portfolio_lab` et **PyPortfolioOpt** → écart L1
des poids = **10⁻⁶**. Solveur **CLARABEL épinglé**, graines fixées → reproductible.

---

## 12. Quelle méthode pour quelle hypothèse — synthèse (à dégainer)

| Si… (hypothèse / régime) | …alors le meilleur choix | Pourquoi |
|---|---|---|
| Beaucoup de données, peu d'actifs ($T\gg N$) | Σ **empirique** | non biaisée, bien dimensionnée |
| Beaucoup d'actifs, peu de données ($N\gtrsim T$) | Σ **Ledoit-Wolf / OAS** | shrinkage → inversible, bien conditionnée |
| Volatilité qui change vite (clusters) | Σ **EWMA / IEWMA** | pondère le récent |
| Vol et corrélation à vitesses différentes | Σ **IEWMA** | deux demi-vies |
| Fort facteur de marché commun | Σ **corrélation constante** | cible très régularisée |
| On ne fait pas confiance à μ (le cas réel) | objectif **min_variance** ou baselines **sans μ** (1/N, Risk Parity, Max Div) | ne dépendent pas du paramètre bruité |
| On a une **vue** externe crédible sur μ | μ **Black-Litterman** | mélange équilibre + vue |
| Beaucoup d'actifs, toutes contraintes | optimiseur **CVXPY** | convexe, global, passe à l'échelle |
| Objectif non lisse / petit univers | **SLSQP** ou **Diff. Evolution** | gèrent le non-convexe |
| Incertitude sur μ à intégrer | **Markowitz++ robuste** (SOCP) | pénalité ellipsoïdale $\kappa_\mu\|\Omega^{1/2}w\|_2$ |
| Coûts/turnover à maîtriser | **Markowitz++ opérationnel** | turnover borné + coûts dans l'objectif |

---

## 13. Les hypothèses du modèle (et quand elles cassent)

| Hypothèse | Où | Réaliste ? |
|---|---|---|
| Rendements **i.i.d.** (annualisation ×k) | `annualize` | ❌ violée (autocorrélation de vol) ; EWMA/IEWMA la relâchent en partie |
| **Normalité** (loglik, utilité MV) | démo, `gaussian_loglik` | ❌ violée (kurtosis > 0, queues épaisses) — le projet la **mesure** (skew/kurt) |
| **Stationnarité** de μ, Σ | `temporal_stability`, `regime_split` | ❌ violée — c'est **le résultat** (IC ≈ 0) |
| Seuls μ et Σ comptent (2 moments) | cadre MV | approximation (ignore skew/kurtosis) |
| Liquidité parfaite, pas d'impact marché | implicite | acceptable pour des large caps + coûts forfaitaires |
| Univers = composition **actuelle** | `get_sp500_constituents` | ⚠️ **biais de survivance** résiduel, assumé |

**Le projet est exemplaire sur un point** : il **instrumente la violation de ses propres
hypothèses** (IC, stabilité, régimes, fallbacks) au lieu de la cacher.

---

## 14. Aide-mémoire (toutes les formules sur une page)

| Concept | Formule |
|---|---|
| Rendement portefeuille | $\mu_p=w^\top\mu$ |
| Variance portefeuille | $\sigma_p^2=w^\top\Sigma w$ |
| Sharpe | $S=(w^\top\mu-r_f)/\sqrt{w^\top\Sigma w}$ |
| Utilité MV | $U=w^\top\mu-\tfrac12\gamma w^\top\Sigma w$ |
| **MVP** | $w=\Sigma^{-1}\mathbf1/(\mathbf1^\top\Sigma^{-1}\mathbf1)$ |
| **Tangent** | $w=\Sigma^{-1}(\mu-r_f\mathbf1)/(\mathbf1^\top\Sigma^{-1}(\mu-r_f\mathbf1))$ |
| Frontière (target) | $w=\Sigma^{-1}(\lambda_1\mu+\lambda_2\mathbf1)$, $A,B,C,D$ ci-dessus |
| Covariance empirique | $\hat\Sigma=\frac1{T-1}\sum_t(r_t-\bar r)(r_t-\bar r)^\top$ |
| EWMA (poids / matrice) | $w_t\propto(1-\lambda)\lambda^{T-1-t}$ ; $\hat\Sigma=(X\sqrt w)^\top(X\sqrt w)$ |
| Ledoit-Wolf | $\hat\Sigma=(1-\delta)S+\delta F$ |
| Annualisation | $\mu_{\text{an}}=k\mu,\ \Sigma_{\text{an}}=k\Sigma,\ \sigma_{\text{an}}=\sqrt k\sigma$ |
| Demi-vie EWMA | $\ln2/\ln(1/\lambda)\approx 11$ j (λ=0,94) |
| Diversification ($\rho$ const) | $\sigma_p^2=\frac{\sigma^2}{N}+\frac{N-1}{N}\rho\sigma^2\to\rho\sigma^2$ |
| Reformulation max-Sharpe | $\min y^\top\Sigma y$ s.c. $(\mu-r_f)^\top y=1,\ y\ge0$ ; $w=y/\sum y$ |
| IC (Spearman) | $\mathrm{corr}(\mathrm{rang}(\hat\mu),\mathrm{rang}(r))$ |
| Log-vraisemblance Σ | $-\tfrac12[N\ln2\pi+\ln|\Sigma|+r^\top\Sigma^{-1}r]$ |
| Conditionnement | $\kappa=\lambda_{\max}/\lambda_{\min}$ |
| CAGR / MaxDD | $\text{NAV}_T^{k/T}-1$ ; $\min(\text{NAV}/\text{cummax}-1)$ |
| Sortino / Calmar | $(\text{rdt}-r_f)/\sigma_{\text{down}}$ ; $\text{CAGR}/|\text{MaxDD}|$ |
| VaR / CVaR | $-\text{quantile}_\alpha(r)$ ; $-\mathbb E[r\,|\,r\le\text{quantile}_\alpha]$ |
| Herfindahl | $H=\sum_i w_i^2$ ; $N_{\text{eff}}=1/H$ |
| Contribution au risque | $RC_i=w_i(\Sigma w)_i$, $\sum_i RC_i=\sigma_p^2$ |
| Risk parity (objectif) | $\min\sum_i(RC_i-\sigma_p^2/N)^2$ |
| Max diversification | $\max (w^\top\sigma)/\sqrt{w^\top\Sigma w}$ |

---

*Formules vérifiées contre le code (`estimators.py`, `optimizers.py`, `markowitz.py`, `cov_eval.py`,
`mean_eval.py`, `metrics.py`, `backtest.py`, `frequencies.py`).*
