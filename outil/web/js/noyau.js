/* Formats, état des réglages et jeu de résultats affiché. */
export const $ = (q, r = document) => r.querySelector(q);
export const $$ = (q, r = document) => Array.from(r.querySelectorAll(q));

const NB = "\u00a0";
export const nf = (x, n = 2) => Math.abs(x).toLocaleString("fr-FR", { minimumFractionDigits: n, maximumFractionDigits: n }).replace(/\u202f/g, NB);
export const num = (x, n = 2) => (+x.toFixed(n) < 0 ? "−" : "") + nf(x, n);
export const sig = (x, n = 2) => (+x.toFixed(n) < 0 ? "−" : +x.toFixed(n) > 0 ? "+" : "") + nf(x, n);
export const pct = (x, n = 1) => num(x, n) + NB + "%";
/** Un pourcentage avec juste ce qu'il faut de décimales : 10 %, 0,1 %, 12,5 %. */
export const pctCourt = x => (+x.toFixed(3)).toLocaleString("fr-FR") + NB + "%";
export const typo = t => t.replace(/'/g, "’").replace(/ ([:;?!%])/g, NB + "$1");
export const echap = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export const T = s => Date.parse(s + "T00:00Z");
export const dire = (s, o) => new Date(T(s)).toLocaleDateString("fr-FR", { timeZone: "UTC", ...o });
export const jour = s => dire(s, { day: "numeric", month: "short", year: "numeric" });
export const borne = (x, a, b) => Math.max(a, Math.min(b, x));
export function proche(A, t) {
  let a = 0, b = A.length - 1;
  while (b - a > 1) { const m = (a + b) >> 1; if (A[m] < t) a = m; else b = m; }
  return t - A[a] < A[b] - t ? a : b;
}
/** Rang de la dernière date au plus tard à `t`. */
export function avant(A, t) { let a = 0; while (a < A.length - 1 && A[a + 1] <= t) a++; return a; }

export const NOMS = ["1/N", "Variance minimale", "Parité de risque", "Diversification maximale", "Moyenne-variance", "Sharpe maximal"];
const SECTEURS = { "Communication Services": "Communication", "Consumer Discretionary": "Conso. cyclique", "Consumer Staples": "Conso. courante", "Energy": "Énergie", "Financials": "Finance", "Health Care": "Santé", "Industrials": "Industrie", "Information Technology": "Technologie", "Materials": "Matériaux", "Real Estate": "Immobilier", "Utilities": "Services publics" };
export const secteur = s => SECTEURS[s] ?? s;
const PERIODES = { daily: "jours de bourse", weekly: "semaines", monthly: "mois" };
export const periodes = f => PERIODES[f];
const RENDEMENTS = { "moyenne": "la moyenne passée", "james-stein": "James-Stein", "ewma": "une moyenne récente (EWMA)" };
const RISQUES = { "ledoit-wolf": "Ledoit-Wolf", "empirique": "la covariance empirique", "glissante": "une fenêtre glissante", "ewma": "le risque récent (EWMA)" };

/* m méthode, c plafond, f frais, k décision, p paire, per période, pf portefeuille, hor durée, bloc */
const DEPART = { m: 3, c: 0.1, f: 10, k: 90, p: "2|0", per: "covid", pf: "1/N", hor: 252, bloc: 21 };
export const S = { ...DEPART };
try { Object.assign(S, JSON.parse(sessionStorage.getItem("portfolio_check") ?? "{}")); } catch { /* réglages abîmés : ceux du départ */ }
const abonnes = [];
export function suivre(f) { abonnes.push(f); }
export function changer(x) {
  Object.assign(S, x);
  try { sessionStorage.setItem("portfolio_check", JSON.stringify(S)); } catch { /* stockage refusé : sans effet sur l'affichage */ }
  abonnes.forEach(f => f(Object.keys(x)));
}

export let J = null; // jeu affiché : fourni avec l'outil, ou calculé sur cette machine
export let A = null; // analyses fournies : crises et comparaisons
export function poserAnalyses(a) { A = a; }
export function poserJeu(d) {
  const M = d.meta;
  J = { ...d, M, TD: M.dates.map(T), TR: M.decisions.map(T), T0: T(M.debut), T1: T(M.fin), perso: M.origine !== "fournis" };
  if (!M.plafonds.includes(S.c)) S.c = M.plafonds[0];
  if (!M.frais.includes(S.f)) S.f = M.frais[0];
  if (!(S.m >= 0 && S.m < NOMS.length)) S.m = DEPART.m;
  S.k = borne(Number.isInteger(S.k) ? S.k : DEPART.k, 0, J.TR.length - 1);
}
export const run = (m = S.m) => J.runs[`${m}|${S.c}|${S.f}`];
export const poids = (m = S.m) => J.poids[`${m}|${S.c}`];
export const IC = t => [t.gap - 1.96 * t.se, t.gap + 1.96 * t.se];

/* La règle est p < 0,05. L'écart détectable (80 % de chances) est une autre information. */
export const concluant = t => t.p_value < 0.05;
export const verdict = t => concluant(t) ? "On peut conclure" : "On ne peut pas conclure";
export function essais() { // rappel des comparaisons faites sur le même jeu
  const { nombre, concluants } = J.M.tests;
  if (!concluants) return `Aucune des ${nombre} comparaisons n’est concluante.`;
  return `${concluants} comparaison${concluants > 1 ? "s" : ""} sur ${nombre} passe${concluants > 1 ? "nt" : ""} le seuil : avec plusieurs essais, le hasard suffit parfois.`;
}
export function anneesUtiles(t) { // si l'écart observé était le vrai (erreur en 1/√T)
  const x = t.n / 252 * (t.mde / Math.abs(t.gap)) ** 2, u = 10 ** Math.floor(Math.log10(x) - 1);
  return nf(Math.round(x / u) * u, 0);
}

export function reglagesEcrits() {
  const r = J.M.reglages, n = periodes(r.frequence);
  let t = `${J.M.titres_debut} actions du S&P 500 au début, ${J.M.titres_fin} à la fin${J.M.restreint ? ", choisies parmi les cours enregistrés" : ""} ; rendement estimé par ${RENDEMENTS[r.rendement]}, risque par ${RISQUES[r.risque]} ; ${r.fenetre} ${n} étudiées avant chaque décision, une décision toutes les ${r.pas}, taux sans risque ${pctCourt(r.rf * 100)}.`;
  if (n !== "semaines") t = t.replace("étudiées", "étudiés").replace("toutes les", "tous les");
  if (!J.perso) t += " Estimer le rendement autrement suffit à faire passer Sharpe maximal de 0,83 à 0,36 (README).";
  return typo(t);
}
/** Toujours visible : d'où viennent les chiffres, et qu'ils sont flatteurs. */
export const source = () => `${J.perso ? "Calcul personnalisé" : "Résultats précalculés"}, niveaux optimistes.`;
export const sourceComplete = () => `${source()} Seules les actions présentes au S&P 500 aujourd’hui sont étudiées. Cours\u00a0: ${J.M.snapshot}.`;

export const REDUIT = matchMedia("(prefers-reduced-motion: reduce)");
/** Passe d'un état à l'autre en douceur ; d'un coup si l'utilisateur préfère moins d'animations. */
export function glisser(de, vers, ms, f) {
  if (REDUIT.matches || document.hidden || de.length !== vers.length) { f(vers); return () => {}; }
  const t0 = performance.now(); let id;
  const pas = t => {
    const u = borne((t - t0) / ms, 0, 1), e = 1 - (1 - u) ** 4;
    f(u === 1 ? vers : de.map((a, i) => a + (vers[i] - a) * e));
    if (u < 1) id = requestAnimationFrame(pas);
  };
  id = requestAnimationFrame(pas);
  return () => cancelAnimationFrame(id);
}

/** `off` : raison pour laquelle un choix est impossible. Il reste atteignable, pour qu'on puisse la lire. */
export function radios(el, nom, options, valeur, cb, refuser) {
  el.innerHTML = options.map(([v, t, off]) => `<label class="opt"${off ? ` title="${off}"` : ""}><input type="radio" name="${nom}" value="${v}"${String(v) === String(valeur) ? " checked" : ""}${off ? ' aria-disabled="true"' : ""}><span>${t}</span></label>`).join("");
  el.onchange = e => {
    const off = options.find(o => String(o[0]) === e.target.value)?.[2];
    if (!off) { valeur = e.target.value; return cb(valeur); }
    $$("input", el).forEach(i => { i.checked = i.value === String(valeur); });
    refuser?.(off);
  };
}
