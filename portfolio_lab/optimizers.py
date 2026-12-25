"""Optimisation : objectifs et méthodes configurables .

Toutes les grandeurs (μ, Σ, rf) sont ANNUALISÉES en entrée de `solve()`.

Deux familles :
  - Optimiseurs « Markowitz » paramétrés par un `objective`
    (max_sharpe | min_variance | max_return | max_utility | target_return) :
    AnalyticLagrangian, CVXPYOptimizer, ScipyOptimizer, DifferentialEvolutionOptimizer.
  - Allocations « basées risque » de référence (ignorent l'`objective`) :
    EqualWeightOptimizer, InverseVolatilityOptimizer, RiskParityOptimizer,
    MaxDiversificationOptimizer, HRPOptimizer. Elles servent de comparateurs honnêtes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import minimize, differential_evolution

from .config import RANDOM_SEED

try:
    import cvxpy as cp
except ImportError:
    cp = None

# Solveur épinglé pour la REPRODUCTIBILITÉ (sinon CVXPY choisit selon l'install → écarts
# au 4ᵉ chiffre entre machines). CLARABEL est livré avec cvxpy>=1.3 et gère QP ET SOCP.
_CVXPY_SOLVER = "CLARABEL"


# --------------------------------------------------------------------------- #
#  Statistiques et fonctions objectif                                         #
# --------------------------------------------------------------------------- #
def portfolio_stats(w, mu, Sigma, rf=0.0):
    """Rendement, volatilité et Sharpe (toutes grandeurs ANNUALISÉES en entrée)."""
    w = np.asarray(w).flatten()
    ret = float(w @ mu)
    vol = float(np.sqrt(max(w @ Sigma @ w, 0.0)))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return ret, vol, sharpe


def _neg_sharpe(w, mu, S, rf):
    v = np.sqrt(w @ S @ w)
    return -(w @ mu - rf) / v if v > 0 else 1e6


def _variance(w, mu, S, rf):
    return w @ S @ w


def _neg_return(w, mu, S, rf):
    return -(w @ mu)


def _neg_utility(w, mu, S, rf, ra):
    return -(w @ mu - 0.5 * ra * (w @ S @ w))


# --------------------------------------------------------------------------- #
#  Interface                                                                   #
# --------------------------------------------------------------------------- #
class Optimizer(ABC):
    name = "base"

    @abstractmethod
    def solve(self, mu, Sigma, *, objective, rf, long_only, w_max,
              risk_aversion, mu_target) -> np.ndarray:
        ...


# --------------------------------------------------------------------------- #
#  Optimiseurs Markowitz                                                       #
# --------------------------------------------------------------------------- #
class AnalyticLagrangian(Optimizer):
    """Forme fermée via multiplicateurs de Lagrange (contraintes d'ÉGALITÉ seulement).

    Constantes A,B,C,D : A=1ᵀΣ⁻¹μ, B=μᵀΣ⁻¹μ, C=1ᵀΣ⁻¹1, D=BC−A².
    Pas de contrainte long-only/plafond (solution potentiellement à découvert).
    `max_sharpe` lève `ValueError` si 1ᵀΣ⁻¹(μ−rf) <= 0 (pas de portefeuille tangent).
    """
    name = "lagrangien"

    def solve(self, mu, Sigma, *, objective="min_variance", rf=0.0, long_only=False,
              w_max=1.0, risk_aversion=1.0, mu_target=None):
        Si = np.linalg.inv(Sigma)
        ones = np.ones(len(mu))
        if objective == "min_variance":
            return Si @ ones / (ones @ Si @ ones)
        if objective == "max_sharpe":  # portefeuille tangent
            ex = mu - rf * ones
            z = Si @ ex
            total = ones @ z
            # Avec total < 0, z/total est le portefeuille de Sharpe MINIMAL ; avec total = 0,
            # la somme des poids ne peut pas valoir 1. `not >` couvre aussi le NaN.
            if not total > 0:
                raise ValueError(
                    f"max_sharpe : pas de portefeuille tangent (1ᵀΣ⁻¹(μ−rf) = {total:.4g} <= 0)."
                )
            return z / total
        if objective == "target_return":
            A = ones @ Si @ mu
            B = mu @ Si @ mu
            C = ones @ Si @ ones
            D = B * C - A * A
            l1 = (C * mu_target - A) / D
            l2 = (B - A * mu_target) / D
            return Si @ (l1 * mu + l2 * ones)
        raise ValueError(f"Lagrangien ne gère pas l'objectif {objective!r} (pas de forme fermée).")


def _scale_factor(Sigma) -> float:
    """Facteur s = 1/mean(diag Σ) qui ramène la variance moyenne à 1 (B-038).

    Renvoie 1.0 si la diagonale n'est pas strictement positive et finie (le problème est
    alors résolu tel quel : la mise à l'échelle ne doit jamais masquer une entrée invalide).
    """
    d = float(np.mean(np.diag(np.asarray(Sigma, dtype=float))))
    return 1.0 / d if np.isfinite(d) and d > 0 else 1.0


class CVXPYOptimizer(Optimizer):
    """Optimiseur convexe (QP) — gère toutes les contraintes et passe à l'échelle."""
    name = "cvxpy"

    def solve(self, mu, Sigma, *, objective="max_sharpe", rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        if cp is None:
            raise ImportError("cvxpy requis : pip install cvxpy")
        N = len(mu)
        # B-038 — Normalisation interne de l'échelle. CLARABEL s'arrête avant l'optimum si
        # Σ est minuscule (par période, ≈ 1e-5) : ses tolérances sont absolues. On multiplie
        # μ, Σ, rf et mu_target par le même s = 1/mean(diag Σ) : chaque objectif est alors
        # multiplié par s (ou s², max_sharpe reformulé : y → y/s), l'argmin en w est
        # inchangé et risk_aversion garde son sens. Seule la précision du solveur change.
        s = _scale_factor(Sigma)
        mu, Sigma, rf = s * np.asarray(mu, dtype=float), s * np.asarray(Sigma, dtype=float), s * rf
        if mu_target is not None:
            mu_target = s * mu_target
        Sig = cp.psd_wrap(Sigma)
        if objective == "max_sharpe":
            # Reformulation convexe : min yᵀΣy s.c. (μ−rf)ᵀy=1, y≥0 ; puis w = y/Σyᵢ
            y = cp.Variable(N)
            cons = [(mu - rf) @ y == 1, cp.sum(y) >= 0]
            if long_only:
                cons += [y >= 0]
                if w_max < 1.0:
                    cons += [y <= w_max * cp.sum(y)]
            else:
                # B-022 — |w| ≤ w_max, comme les autres objectifs, y compris à w_max = 1
                # (avec des ventes à découvert, un poids peut sinon dépasser 1).
                cons += [y >= -w_max * cp.sum(y), y <= w_max * cp.sum(y)]
            cp.Problem(cp.Minimize(cp.quad_form(y, Sig)), cons).solve(solver=_CVXPY_SOLVER)
            # La reformulation suppose qu'il EXISTE un portefeuille à excès de rendement
            # positif. Sinon (ex. fenêtre baissière où tous les μ < rf) le problème est
            # infaisable : on lève une erreur EXPLICITE plutôt que de renvoyer un NaN
            # silencieux (le backtest la compte alors comme un fallback visible).
            if y.value is None or np.sum(y.value) <= 1e-12:
                raise ValueError(
                    "max_sharpe infaisable : aucun portefeuille à excès de rendement "
                    "positif sur cette fenêtre (tangent inexistant)."
                )
            return y.value / np.sum(y.value)
        w = cp.Variable(N)
        cons = [cp.sum(w) == 1]
        cons += [w >= 0, w <= w_max] if long_only else [w >= -w_max, w <= w_max]
        if objective == "min_variance":
            obj = cp.Minimize(cp.quad_form(w, Sig))
        elif objective == "max_return":
            obj = cp.Maximize(mu @ w)
        elif objective == "max_utility":
            obj = cp.Maximize(mu @ w - 0.5 * risk_aversion * cp.quad_form(w, Sig))
        elif objective == "target_return":
            cons += [mu @ w == mu_target]
            obj = cp.Minimize(cp.quad_form(w, Sig))
        else:
            raise ValueError(objective)
        cp.Problem(obj, cons).solve(solver=_CVXPY_SOLVER)
        return w.value


class ScipyOptimizer(Optimizer):
    """SLSQP — généraliste, tous objectifs + contraintes (gradient numérique)."""
    name = "slsqp"

    def solve(self, mu, Sigma, *, objective="max_sharpe", rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        N = len(mu)
        w0 = np.ones(N) / N
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        if objective == "target_return":
            cons.append({"type": "eq", "fun": lambda w: w @ mu - mu_target})
        bounds = [(0, w_max)] * N if long_only else [(-w_max, w_max)] * N
        f = {
            "max_sharpe": lambda w: _neg_sharpe(w, mu, Sigma, rf),
            "min_variance": lambda w: _variance(w, mu, Sigma, rf),
            "max_return": lambda w: _neg_return(w, mu, Sigma, rf),
            "target_return": lambda w: _variance(w, mu, Sigma, rf),
            "max_utility": lambda w: _neg_utility(w, mu, Sigma, rf, risk_aversion),
        }[objective]
        res = minimize(f, w0, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-10})
        return _converged_weights(res, self.name)


class DifferentialEvolutionOptimizer(Optimizer):
    """Métaheuristique SANS GRADIENT (long-only). Lent => petits univers (N≲30)."""
    name = "differential_evolution"

    def __init__(self, maxiter: int = 200, seed: int = RANDOM_SEED):
        self.maxiter, self.seed = maxiter, seed

    def solve(self, mu, Sigma, *, objective="max_sharpe", rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        N = len(mu)

        def norm(x):
            x = np.clip(x, 0, None)
            s = x.sum()
            return x / s if s > 0 else np.ones(N) / N

        def f(x):
            w = norm(x)
            return {
                "max_sharpe": _neg_sharpe(w, mu, Sigma, rf),
                "min_variance": _variance(w, mu, Sigma, rf),
                "max_return": _neg_return(w, mu, Sigma, rf),
                "max_utility": _neg_utility(w, mu, Sigma, rf, risk_aversion),
            }[objective]

        res = differential_evolution(f, [(0, 1)] * N, seed=self.seed,
                                     maxiter=self.maxiter, tol=1e-8, polish=True)
        return norm(res.x)


# --------------------------------------------------------------------------- #
#  Allocations basées risque (comparateurs de référence)                      #
# --------------------------------------------------------------------------- #
def _cap_and_renormalize(w, w_max, n_iter=50):
    """Plafonne les poids à w_max et renormalise (somme=1), de façon itérative.

    Variable de contrôle : si les benchmarks ignorent w_max alors que les objectifs
    Markowitz le respectent, la comparaison n'est plus 'toutes choses égales'. On
    applique donc le même plafond. (Infaisable si w_max < 1/N : on renvoie alors 1/N.)
    """
    w = np.asarray(w, dtype=float)
    N = len(w)
    if w_max >= 1.0:
        return w / w.sum()
    if w_max * N < 1.0 - 1e-9:           # plafond incompatible avec somme=1
        return np.ones(N) / N
    for _ in range(n_iter):
        w = w / w.sum()
        over = w > w_max
        if not over.any():
            break
        excess = (w[over] - w_max).sum()
        w[over] = w_max
        under = ~over
        if under.any():
            w[under] += excess * w[under] / w[under].sum()
    return w / w.sum()


def _converged_weights(res, name: str) -> np.ndarray:
    """Poids d'une résolution SLSQP, ou erreur explicite si elle n'a pas convergé (B-024).

    Le backtest compte alors un fallback visible au lieu d'utiliser un point quelconque.
    """
    if not res.success:
        raise RuntimeError(f"{name} : SLSQP n'a pas convergé ({res.message})")
    return res.x


class EqualWeightOptimizer(Optimizer):
    """1/N. Référence robuste et difficile à battre hors échantillon (DeMiguel 2009)."""
    name = "equal_weight"

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        N = len(mu)
        return _cap_and_renormalize(np.ones(N) / N, w_max)


class RandomWeightOptimizer(Optimizer):
    """Poids tirés au hasard (Dirichlet) puis plafonnés à w_max — référence « zéro
    intelligence » (le singe de Malkiel). Redessine un portefeuille à CHAQUE rebalancement :
    turnover élevé, donc coûts élevés (un rebalanceur aveugle se pénalise lui-même).
    Reproductible via la graine ; ignore μ et Σ."""
    name = "random_weight"

    def __init__(self, seed: int = RANDOM_SEED):
        self.rng = np.random.default_rng(seed)

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        N = len(mu)
        w = self.rng.dirichlet(np.ones(N))
        return _cap_and_renormalize(w, w_max)


class InverseVolatilityOptimizer(Optimizer):
    """Poids ∝ 1/σ_i. Ignore les corrélations ; n'utilise que la diagonale de Σ."""
    name = "inverse_vol"

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        vol = np.sqrt(np.diag(Sigma))
        inv = 1.0 / np.where(vol > 0, vol, np.inf)
        return _cap_and_renormalize(inv / inv.sum(), w_max)


class RiskParityOptimizer(Optimizer):
    """Parité de risque (Equal Risk Contribution, Maillard-Roncalli-Teïletche 2010) : chaque actif
    contribue également au risque total, w_i (Σw)_i identique pour tous.

    Forme convexe : min ½ xᵀΣx − (1/N) Σ ln x_i, puis w = x / Σx. À l'optimum x_i (Σx)_i = 1/N.
    Solution unique si Σ est définie positive, trouvée par Newton. L'ancienne version (moindres
    carrés sur les contributions, SLSQP) s'arrêtait trop tôt (B-054). Toujours long-only.

    `w_max` : si un poids dépasse le plafond, il y est ramené et l'excès est réparti, comme pour
    `InverseVolatilityOptimizer` ; la parité n'est alors plus exacte.
    """
    name = "risk_parity"
    max_iter = 200

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        S = np.asarray(Sigma, dtype=float)
        N = len(S)
        if not np.isfinite(S).all() or not (np.diag(S) > 0).all():
            raise ValueError(f"{self.name} : Σ invalide (NaN, ou variance nulle ou négative).")
        if w_max * N < 1.0 - 1e-9:
            raise ValueError(f"{self.name} : plafond w_max={w_max} impossible avec {N} actifs.")
        vol = np.sqrt(np.diag(S))
        C = S / np.outer(vol, vol)  # en corrélations : même problème, sans effet d'échelle

        def value(z):
            return 0.5 * z @ C @ z - np.log(z).mean()

        z = np.full(N, 1.0 / np.sqrt(C.sum())) if C.sum() > 0 else np.full(N, 1.0 / np.sqrt(N))
        for _ in range(self.max_iter):
            grad = C @ z - 1.0 / (N * z)
            if np.abs(N * z * grad).max() < 1e-10:  # contributions égales à 1e-10 près (relatif)
                return _cap_and_renormalize(z / vol / (z / vol).sum(), w_max)
            step = -np.linalg.solve(C + np.diag(1.0 / (N * z * z)), grad)
            down = step < 0
            t = min(1.0, 0.99 * float((-z[down] / step[down]).min())) if down.any() else 1.0
            current, slope = value(z), grad @ step
            # 1e-15 : près de l'optimum, le gain passe sous la précision des flottants.
            while value(z + t * step) > current + 1e-4 * t * slope + 1e-15 and t > 1e-12:
                t /= 2
            z = z + t * step
        raise RuntimeError(f"{self.name} : Newton n'a pas convergé en {self.max_iter} itérations.")


class MaxDiversificationOptimizer(Optimizer):
    """Ratio de diversification maximal : (wᵀσ) / sqrt(wᵀΣw). Choueifaty-Coignard."""
    name = "max_diversification"

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        N = len(mu)
        Sigma = np.asarray(Sigma)
        vol = np.sqrt(np.diag(Sigma))

        def neg_dr(w):
            denom = np.sqrt(max(w @ Sigma @ w, 1e-18))
            return -(w @ vol) / denom

        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        bounds = [(0.0, w_max)] * N if long_only else [(-w_max, w_max)] * N
        w0 = np.ones(N) / N
        res = minimize(neg_dr, w0, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        return _converged_weights(res, self.name)


def _cluster_variance(S, items):
    """Variance de la grappe `items` avec des poids en inverse de variance (López de Prado)."""
    sub = S[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def _quasi_diagonal(link) -> list:
    """Ordre des feuilles de l'arbre de `scipy.cluster.hierarchy.linkage` (AFML, ch. 16) :
    les actifs proches se retrouvent côte à côte."""
    n = int(link[-1, 3])
    order = [int(link[-1, 0]), int(link[-1, 1])]
    while max(order) >= n:
        out = []
        for i in order:
            if i >= n:
                row = link[i - n]
                out += [int(row[0]), int(row[1])]
            else:
                out.append(i)
        order = out
    return order


def hrp_order(Sigma) -> list:
    """Ordre quasi-diagonal des actifs : distance √((1−ρ)/2), puis lien simple appliqué aux
    colonnes de la matrice de distances (López de Prado 2016, §3.1)."""
    from scipy.cluster.hierarchy import linkage

    S = np.asarray(Sigma, dtype=float)
    if len(S) == 1:
        return [0]
    vol = np.sqrt(np.diag(S))
    corr = np.clip(S / np.outer(vol, vol), -1.0, 1.0)
    dist = np.sqrt(0.5 * (1.0 - corr))
    if len(S) == 2:
        return [0, 1]
    return _quasi_diagonal(linkage(dist, method="single"))


class HRPOptimizer(Optimizer):
    """Hierarchical Risk Parity (López de Prado 2016, « Building Diversified Portfolios that
    Outperform Out of Sample », J. Portfolio Management 42(4)) : regroupement hiérarchique des
    actifs, ordre quasi-diagonal, puis bissection récursive : chaque grappe reçoit une part en
    proportion inverse de sa variance (poids en inverse de variance dans la grappe).

    Sans inversion de Σ, donc stable quand Σ est mal conditionnée ; toujours long-only, ignore
    μ et l'`objective`. `w_max` est appliqué APRÈS COUP (plafonnement puis renormalisation, comme
    les autres références) : il déforme l'allocation de HRP, qui n'est plus celle de l'article
    (ex. poids 0,1 / 0,1 / 0,4 / 0,4 avec `w_max` = 0,3 → 0,2 / 0,2 / 0,3 / 0,3).
    """
    name = "hrp"

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        S = np.asarray(Sigma, dtype=float)
        N = len(S)
        if not np.isfinite(S).all() or not (np.diag(S) > 0).all():
            raise ValueError(f"{self.name} : Σ invalide (NaN, ou variance nulle ou négative).")
        order = hrp_order(S)
        w = np.ones(N)
        groups = [order]
        while groups:
            groups = [g[i:j] for g in groups if len(g) > 1
                      for i, j in ((0, len(g) // 2), (len(g) // 2, len(g)))]
            for k in range(0, len(groups), 2):
                left, right = groups[k], groups[k + 1]
                v_l, v_r = _cluster_variance(S, left), _cluster_variance(S, right)
                alpha = 1.0 - v_l / (v_l + v_r)
                w[left] *= alpha
                w[right] *= 1.0 - alpha
        return _cap_and_renormalize(w / w.sum(), w_max)


class CVaROptimizer(Optimizer):
    """Minimisation de la CVaR (Rockafellar-Uryasev 2000, « Optimization of Conditional
    Value-at-Risk », J. Risk 2(3)) sur des scénarios, par programme linéaire (HiGHS) :

        min  ζ + 1/((1−α)T) Σ_t u_t    s.c.  u_t ≥ −rₜ·w − ζ,  u ≥ 0,  Σw = 1,  0 ≤ w ≤ w_max.

    `scenarios` : matrice T × N de rendements par période (par exemple l'historique de la fenêtre
    d'estimation). L'optimiseur ignore μ, Σ et l'`objective` (comme les références), mais
    `solve` reçoit Σ pour en vérifier la taille. Long-only. Après `solve`, `last_var` et
    `last_cvar` donnent une VaR (ζ n'est pas unique quand (1−α)T est entier) et la CVaR (perte,
    par période) du portefeuille trouvé. La CVaR égale la moyenne des (1−α)T pires pertes quand
    (1−α)T est entier ; sinon ce n'est pas la moyenne des k pires pertes (fraction de la perte
    suivante).
    """
    name = "cvar"

    def __init__(self, scenarios, alpha: float = 0.95):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha doit être strictement entre 0 et 1.")
        self.scenarios = np.asarray(scenarios, dtype=float)
        if self.scenarios.ndim != 2 or not np.isfinite(self.scenarios).all():
            raise ValueError("scenarios doit être une matrice T × N sans valeur manquante.")
        self.alpha = float(alpha)
        self.last_var = self.last_cvar = float("nan")

    def solve(self, mu, Sigma, *, objective=None, rf=0.0, long_only=True,
              w_max=1.0, risk_aversion=3.0, mu_target=None):
        from scipy.optimize import linprog

        t, n = self.scenarios.shape
        if len(mu) != n or np.shape(Sigma) != (n, n):
            raise ValueError(f"{self.name} : μ {len(mu)}, Σ {np.shape(Sigma)}, mais {n} colonnes "
                             f"de scénarios.")
        if w_max * n < 1.0 - 1e-9:
            raise ValueError(f"{self.name} : plafond w_max={w_max} impossible avec {n} actifs.")
        # variables : w (n), ζ (1), u (t)
        c = np.concatenate([np.zeros(n), [1.0], np.full(t, 1.0 / ((1 - self.alpha) * t))])
        a_ub = np.hstack([-self.scenarios, -np.ones((t, 1)), -np.eye(t)])  # −r·w − ζ − u ≤ 0
        res = linprog(c, A_ub=a_ub, b_ub=np.zeros(t),
                      A_eq=np.concatenate([np.ones(n), np.zeros(1 + t)])[None, :], b_eq=[1.0],
                      bounds=[(0.0, min(w_max, 1.0))] * n + [(None, None)] + [(0.0, None)] * t,
                      method="highs")
        if not res.success:
            raise RuntimeError(f"{self.name} : programme linéaire non résolu ({res.message}).")
        self.last_var, self.last_cvar = float(res.x[n]), float(res.fun)
        return np.clip(res.x[:n], 0.0, None) / np.clip(res.x[:n], 0.0, None).sum()


__all__ = [
    "portfolio_stats", "Optimizer",
    "AnalyticLagrangian", "CVXPYOptimizer", "ScipyOptimizer",
    "DifferentialEvolutionOptimizer",
    "EqualWeightOptimizer", "RandomWeightOptimizer", "InverseVolatilityOptimizer",
    "RiskParityOptimizer", "MaxDiversificationOptimizer", "HRPOptimizer", "hrp_order", "CVaROptimizer",
]
