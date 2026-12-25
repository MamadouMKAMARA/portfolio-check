/* Contenu des quatre pages. `dessiner(changés)` ne redessine que ce qui dépend du changement. */
import { $, A, IC, J, NOMS, S, T, anneesUtiles, borne, changer, concluant, essais, glisser, jour, nf, num, pct, pctCourt, periodes, poids, proche, radios, reglagesEcrits, run, secteur, sig, source, sourceComplete, typo, verdict } from "./noyau.js";
import * as G from "./graphiques.js";

export const PAGES = { ensemble: "Vue d’ensemble", simulation: "Simulation", crises: "Crises", conclure: "Peut-on conclure ?" };
const DIT = ["le même poids pour chaque action. C’est la référence", "le moins de volatilité possible", "chaque action porte autant de risque", "des actions qui bougent peu ensemble", "un compromis entre rendement estimé et risque", "le meilleur rendement estimé par unité de risque"];
const SIMPLES = { "1/N": "le même poids pour chaque action", "Inverse volatilité": "plus de poids aux actions calmes", "Moitié la moins volatile": "seulement les actions les plus calmes" };
/** Une phrase par page : ce qu'on regarde, sans jargon. */
function intro() {
  const r = J.M.reglages, n = periodes(r.frequence), f = n === "semaines" ? "e" : "";
  return { ensemble: `${NOMS[S.m]}\u00a0: ${DIT[S.m]}.${S.m ? " 1/N, la référence\u00a0: le même poids pour chaque action." : ""}`,
    simulation: `À chaque décision, la méthode étudie les ${r.fenetre} ${n} passé${f}s, choisit les poids et les garde ${r.pas} ${n}, sans jamais voir la suite.`,
    crises: S.pf === "1/N" ? "Ce que ce portefeuille aurait pu perdre. 1/N\u00a0: le même poids pour chaque action." : "Ce que ce portefeuille aurait pu perdre. Ses poids cherchent à limiter les pires pertes.",
    conclure: `Vraie différence, ou hasard\u00a0? ${S.p.split("|").map(i => A.conclure.noms[i]).map(x => `${x}\u00a0: ${SIMPLES[x]}.`).join(" ")}` }[page()];
}
export const page = () => document.body.dataset.page;

const EPISODES = [["tout", "Toute la période", null, null, ""], ["haut", "Hausse de 2017", "2016-06-01", "2018-01-31", "Marché calme et porteur."], ["covid", "Covid de 2020", "2019-06-01", "2021-06-30", "Krach rapide, puis reprise."], ["taux", "Baisse de 2022", "2021-06-01", "2023-06-30", "Hausse des taux, baisse lente."], ["2008", "Crise de 2008", "2007-06-01", "2009-12-31", ""]];
const DUREES = { 1: "1 jour", 5: "1 semaine", 21: "1 mois", 63: "3 mois", 126: "6 mois", 252: "1 an" };

/* période choisie : dates réelles, et décisions qui s'y trouvent */
const jouable = e => !e[2] || (T(e[2]) >= J.T0 - 7 * 864e5 && T(e[3]) <= J.T1 + 7 * 864e5 && J.TR.filter(t => t >= T(e[2]) && t <= T(e[3])).length > 1);
function episode() {
  const e = EPISODES.find(x => x[0] === S.per && jouable(x)) ?? EPISODES[0], a = e[2] ? T(e[2]) : J.T0, b = e[2] ? T(e[3]) : J.T1;
  return { nom: e[0], note: e[4], a, b, k0: Math.max(0, J.TR.findIndex(t => t >= a)), k1: J.TR.findLastIndex(t => t <= b) };
}

const barres = (el, L) => { el.innerHTML = L.map(([t, v]) => `<li><span>${t}</span><i style="width:${borne(v / S.c * 100, 0, 100)}%"></i><b>${pct(v * 100)}</b></li>`).join(""); };
const auPlafond = p => `${p.n[S.k]} actions, ${p.plaf[S.k] || "aucune"} au poids maximal.`;

/* ---------- réglages communs ---------- */
export function reglagesPages() {
  $("#s-methode").innerHTML = NOMS.map((n, i) => `<option value="${i}">${n}</option>`).join("");
  radios($("#r-plafond"), "plafond", J.M.plafonds.map(c => [c, pctCourt(c * 100)]), S.c, v => changer({ c: +v }));
  radios($("#r-frais"), "frais", J.M.frais.map(f => [f, pctCourt(f / 100)]), S.f, v => changer({ f: +v }));
  const debut = J.M.debut.slice(0, 4), fin = J.M.fin.slice(0, 4);
  radios($("#r-periode"), "per", EPISODES.map(e => [e[0], e[1], jouable(e) ? "" : `${e[1]}\u00a0: indisponible, les résultats vont de ${debut} à ${fin}.`]), episode().nom, v => changer({ per: v }), raison => { $("#per-note").textContent = raison; });
  $("#carte1").setAttribute("aria-valuemax", J.TR.length - 1); $("#source").textContent = source(); $("#fixes").textContent = reglagesEcrits();
  $("#t-carte").textContent = `Valeur et baisses depuis ${debut}`;
}
export function reglagesAnalyses() {
  const C = A.crises, noms = { "CVaR minimale": "Pires pertes limitées" };
  if (!C.portefeuilles.includes(S.pf)) S.pf = C.portefeuilles[0];
  if (!C.horizons.includes(S.hor)) S.hor = C.horizons.at(-1);
  if (!C.blocs.includes(S.bloc)) S.bloc = C.blocs[0];
  if (!A.conclure.paires[S.p]) S.p = Object.keys(A.conclure.paires)[0];
  radios($("#r-pf"), "pf", C.portefeuilles.map(p => [p, noms[p] ?? p]), S.pf, v => changer({ pf: v }));
  radios($("#r-hor"), "hor", C.horizons.map(h => [h, DUREES[h] ?? `${h} jours`]), S.hor, v => changer({ hor: +v }));
  radios($("#r-bloc"), "bloc", C.blocs.map(h => [h, DUREES[h] ?? `${h} jours`]), S.bloc, v => changer({ bloc: +v }));
  const N = A.conclure.noms;
  $("#s-paire").innerHTML = Object.keys(A.conclure.paires).map(k => { const [a, b] = k.split("|"); return `<option value="${k}">${N[a]} contre ${b === "0" ? "1/N" : N[b].toLowerCase()}</option>`; }).join("");
  $("#s-paire").value = S.p;
  const liste = (id, L) => { $(id).innerHTML = L.map(l => `<li>${typo(l)}</li>`).join(""); }, Q = A.conclure;
  liste("#lim-c", [
    "Une crise absente de ces cours, comme 2008, n'apparaît pas. Le ± ne mesure que le hasard du tirage.",
    `${C.titres} actions cotées sans interruption, de ${C.debut.slice(0, 4)} à ${C.fin.slice(0, 4)} : les faillites manquent, donc les pertes sont sous-estimées.`,
    "Crises choisies après coup, poids rétablis chaque mois. Chocs : calcul simplifié, qui sous-estime les pertes extrêmes."]);
  liste("#limites", [
    "Test simplifié : l'incertitude réelle est plus grande.",
    "Sharpe arithmétique, sans taux sans risque : à ne pas comparer à ceux du README.",
    "Plus petit écart détectable : sans doute 13 à 19 % trop bas.",
    "Poids refaits chaque jour, sans frais. Actions choisies en connaissant la suite.",
    `${Q.titres} actions, du ${jour(Q.debut)} au ${jour(Q.fin)}. AMCR et SW exclues : cours douteux.`]);
  $("#k-vol").max = C.vols.length - 1; $("#k-cor").max = C.corrs.length - 1;
}

/* ---------- vue d'ensemble ---------- */
let etat = null, stop = () => {};
function ensemble(neuf, choix) {
  const r = run(), z = run(0);
  if (choix) {
    $("#chiffres").innerHTML = [["Pire baisse", r.mdd, z.mdd, pct], ["Volatilité", r.vol, z.vol, pct], ["Rendement par an", r.cagr, z.cagr, pct], ["Sharpe (gain par risque pris)", r.sharpe, z.sharpe, num]].map(([n, a, b, f]) => `<div><dt>${n}</dt><dd><b>${f(a)}</b>${S.m ? `<small>1/N : ${f(b)}</small>` : ""}</dd></div>`).join("");
    $("#leg1").innerHTML = `<span><i style="background:var(--terre)"></i>Valeur, ${NOMS[S.m]}</span><span><i style="background:var(--e3)"></i>Ses baisses</span>${S.m ? '<span><i class="l"></i>1/N</span>' : ""}`;
    ecart(r.test); G.bandes(); tableau();
    const v = [...r.nav, ...r.dd], n = r.nav.length, f = V => { etat = V; G.carte("carte1", J.T0, J.T1, V.slice(0, n), V.slice(n), z); G.sonde("carte1"); };
    stop(); if (neuf || !etat) f(v); else stop = glisser(etat, v, 360, f);
  } else G.sonde("carte1");
  const p = poids();
  $("#s-date").textContent = `Poids du ${jour(J.M.decisions[S.k])}`;
  barres($("#titres"), p.top[S.k]); $("#t-plus").textContent = auPlafond(p);
}
function ecart(t) {
  const s = $("#passe"), sans = !t; s.classList.toggle("vide", sans); $("#v-plus").hidden = sans;
  if (!S.m) { $("#verdict").textContent = "1/N est la référence"; $("#v-essais").textContent = "Choisir une autre méthode pour mesurer un écart."; return; }
  if (sans) { $("#verdict").textContent = "Écart non mesurable"; $("#v-essais").textContent = "Les deux portefeuilles sont trop proches, ou la période trop courte."; return; }
  const [a, b] = IC(t); G.passe(t); $("#verdict").textContent = verdict(t);
  $("#v-essais").textContent = essais();
  $("#v-detail").textContent = `Écart de Sharpe entre ${sig(a)} et ${sig(b)}, à 95\u00a0% (p\u00a0=\u00a0${nf(t.p_value)}). Calcul arithmétique, un peu différent du Sharpe affiché plus haut.`;
}
function tableau() {
  $("#tableau").innerHTML = `<table><thead><tr>${["Méthode", "Sharpe", "Rendement par an", "Volatilité", "Pire baisse", "Part échangée", "Replis"].map(t => `<th scope="col">${t}</th>`).join("")}</tr></thead><tbody>${NOMS.map((n, i) => { const r = run(i); return `<tr${i === S.m ? ' aria-current="true"' : ""}><th scope="row">${n}</th><td>${num(r.sharpe)}</td><td>${pct(r.cagr)}</td><td>${pct(r.vol)}</td><td>${pct(r.mdd)}</td><td>${r.rot === null ? "–" : pct(r.rot * 100, 0)}</td><td>${r.replis}</td></tr>`; }).join("")}</tbody></table><p class="note">Part échangée\u00a0: à chaque décision. Repli\u00a0: décision impossible, remplacée par 1/N.</p>`;
}

/* ---------- simulation ---------- */
let lecture = null;
const ICONES = { pause: "M1 1h4v12H1zM9 1h4v12H9z", lire: "M2 0l12 7l-12 7z" };
function bouton() { $("#jouer").innerHTML = `<svg viewBox="0 0 14 14" aria-hidden="true"><path d="${ICONES[lecture ? "pause" : "lire"]}"/></svg>${lecture ? "Pause" : "Rejouer"}`; }
export function arreter() { if (lecture) { clearInterval(lecture); lecture = null; bouton(); } }
function lire() {
  if (lecture) return arreter();
  const { k0, k1, nom } = episode(); if (S.k >= k1) changer({ k: k0 });
  lecture = setInterval(() => { if (S.k >= episode().k1) arreter(); else changer({ k: S.k + 1 }); }, nom === "tout" ? 110 : 420); bouton();
}
function simulation(choix) {
  const e = episode();
  if (choix) {
    if (S.k < e.k0 || S.k > e.k1) S.k = e.nom === "covid" ? borne(proche(J.TR, T("2020-03-20")), e.k0, e.k1) : e.k0;
    $("#per-note").textContent = `${e.note} ${e.nom === "tout" ? "" : "Valeur ramenée à 1 au début."}`.trim();
    const r = run(); G.carte("carte2", e.a, e.b, r.nav, r.dd, run(0));
  }
  const p = poids(), k = S.k, d = $("#date"), D = J.M.decisions;
  d.min = e.k0; d.max = e.k1; d.value = k; d.setAttribute("aria-valuetext", jour(D[k])); $("#date-t").textContent = jour(D[k]); G.sonde("carte2");
  const L = J.M.secteurs.map((s, i) => [secteur(s), p.sect[i][k], k ? p.sect[i][k] - p.sect[i][k - 1] : null]).sort((a, b) => b[1] - a[1]), max = Math.max(.6, L[0][1]);
  $("#sect-note").textContent = k ? `Variation, en points, depuis la décision du ${jour(D[k - 1])}.` : "Première décision.";
  $("#sect").innerHTML = L.map(([n, v, x]) => `<li><span>${n}</span><i style="width:${v / max * 100}%"></i><b>${pct(v * 100, 0)}</b><em>${x === null ? "" : Math.abs(x * 100) < .5 ? "=" : sig(x * 100, 0)}</em></li>`).join("");
  $("#pos-note").textContent = auPlafond(p); barres($("#titres2"), p.top[k]);
}

/* ---------- crises ---------- */
const LIGNES = { "VaR 5 %": "Perte dépassée une fois sur vingt (VaR 5 %)", "CVaR 5 %": "Perte moyenne dans ces cas (CVaR 5 %)", "Perte maximale médiane": "Pire baisse en cours de route, cas médian" };
const CRISES = { "Crise financière 2008": "Crise de 2008", "COVID-19 2020": "Covid de 2020", "Resserrement 2022": "Baisse de 2022" };
const ENSEMBLE = ["comme avant", "un peu plus", "nettement plus", "beaucoup plus", "toutes ensemble"];
function crises() {
  const C = A.crises, o = C.simulation[`${S.pf}|${S.hor}|${S.bloc}`]; G.histogramme(o);
  $("#sim-t").innerHTML = `<thead><tr><th scope="col">En\u00a0% de la somme de départ</th><th scope="col">Résultat</th></tr></thead><tbody>${Object.entries(LIGNES).map(([k, n]) => `<tr><th scope="row">${typo(n)}</th><td><b>${pct(-o.lignes[k][0])}</b> ±\u00a0${nf(o.lignes[k][1], 1)}</td></tr>`).join("")}</tbody>`;
  $("#rejeux").innerHTML = C.crises[S.pf].map(c => c.rejouee ? `<div class="crise"><div><b>${CRISES[c.nom] ?? c.nom}</b><b>${pct(-Math.abs(c.baisse))}</b></div><i style="width:${Math.min(100, Math.abs(c.baisse) / 45 * 100)}%;background:${G.teinte(-Math.abs(c.baisse) / 100)}"></i><p class="note">Du ${jour(c.debut)} au ${jour(c.fin)}, pire jour ${pct(c.pire_jour)}.</p></div>` : `<div class="crise"><b>${CRISES[c.nom] ?? c.nom}</b><p class="note">Non rejouée\u00a0: les cours commencent en 2012.</p></div>`).join("");
  choc();
}
function choc() {
  const C = A.crises, v = C.vols[$("#k-vol").value], c = C.corrs[$("#k-cor").value];
  $("#k-vol-t").textContent = "×" + v.toLocaleString("fr-FR"); $("#k-cor-t").textContent = ENSEMBLE[$("#k-cor").value];
  G.choc(C.chocs[`${S.pf}|${v}|${c}`]);
}

/* ---------- peut-on conclure ? ---------- */
let I = null, stop2 = () => {};
function conclure(neuf) {
  const C = A.conclure, [i, j] = S.p.split("|"), p = { ...C.paires[S.p], A: C.noms[i], B: C.noms[j] }, [lo, hi] = IC(p);
  const a = p.sa / Math.sqrt(252), b = p.sb / Math.sqrt(252), v = s => (1 + s * s / 2) / p.n, cov = (p.rho + a * b * p.rho ** 2 / 2) / p.n;
  const vers = [(p.sa + p.sb) / 2, p.gap, Math.sqrt((v(a) + v(b) + 2 * cov) / 4 * 252), p.se], deux = lo < 0 && hi > 0;
  $("#s-paire").value = S.p; $("#c-verdict").textContent = verdict(p) + ".";
  $("#faits").innerHTML = [["Écart mesuré", sig(p.gap, 3), `entre ${sig(lo)} et ${sig(hi)} à 95\u00a0% (p\u00a0=\u00a0${nf(p.p_value)})`], ["Plus petit écart détectable", nf(p.mde), "serait vu 8 fois sur 10"], ...(concluant(p) ? [] : [["Durée nécessaire", `${anneesUtiles(p)}\u00a0ans`, "de cours environ, pour voir un écart aussi petit"]])].map(([n, x, d]) => `<div><dt>${n}</dt><dd><b>${x}</b> ${d}</dd></div>`).join("");
  $("#ile").setAttribute("aria-label", `Écart mesuré ${sig(p.gap, 3)}, de ${sig(lo)} à ${sig(hi)} à 95 % : zéro est ${deux ? "dedans" : "dehors"}`);
  stop2(); const f = V => { I = V; G.ile(V, p); }; if (neuf || !I) f(vers); else stop2 = glisser(I, vers, 420, f);
}

/* ---------- rapport ---------- */
export function rapport() {
  const r = run(), z = run(0), t = r.test, nom = NOMS[S.m], ligne = (n, k, f) => `| ${n} | ${f(r[k])} | ${f(z[k])} |`, rot = x => x === null ? "–" : pct(x * 100, 0);
  return `# Rapport Portfolio Check

${sourceComplete()}
Empreinte SHA-256 des cours : \`${J.M.sha}\`
Période mesurée : ${J.M.debut} → ${J.M.fin}, ${J.TR.length} décisions

## Réglages

- Méthode : ${nom}
- Poids maximal par action : ${pctCourt(S.c * 100)}
- Frais par échange : ${pctCourt(S.f / 100)}
- ${reglagesEcrits()}

## Résultats hors échantillon

| Mesure | ${nom} | 1/N |
|---|---:|---:|
${[ligne("Sharpe (géométrique)", "sharpe", num), ligne("Rendement par an", "cagr", pct), ligne("Volatilité", "vol", pct), ligne("Pire baisse", "mdd", pct), ligne("Part échangée par décision", "rot", rot), ligne("Replis sur 1/N", "replis", String)].join("\n")}

## Écart avec 1/N

${t ? `${verdict(t)}. Écart de Sharpe arithmétique ${sig(t.gap)}, de ${sig(IC(t)[0])} à ${sig(IC(t)[1])} à 95 % (p = ${nf(t.p_value)}). ${essais()}` : S.m ? "Écart non mesurable." : "1/N est la référence."}

Description du passé, ni prévision ni conseil.
`;
}

/* ---------- mise à jour ---------- */
export function dessiner(changes) {
  const neuf = !changes, choix = neuf || changes.some(q => "mcf".includes(q));
  $("#s-methode").value = S.m; $("#intro").textContent = intro();
  if (page() === "ensemble") ensemble(neuf, choix);
  else if (page() === "simulation") simulation(choix || changes.includes("per"));
  else if (page() === "crises") crises();
  else conclure(neuf);
}
export function brancher() {
  bouton();
  $("#s-methode").onchange = e => changer({ m: +e.target.value });
  $("#s-paire").onchange = e => changer({ p: e.target.value });
  $("#jouer").onclick = lire;
  $("#date").oninput = e => { arreter(); changer({ k: +e.target.value }); };
  $("#k-vol").oninput = $("#k-cor").oninput = choc;
  const suivi = (id, seulementAppuye) => {
    const s = $("#" + id), aller = e => { let k = G.viser(id, e.clientX); if (id === "carte2") { const { k0, k1 } = episode(); k = borne(k, k0, k1); } if (k !== S.k) changer({ k }); };
    s.addEventListener("pointermove", e => { if (e.buttons || (!seulementAppuye && e.pointerType === "mouse")) aller(e); });
    s.addEventListener("pointerdown", e => { arreter(); aller(e); });
  };
  suivi("carte1", false); suivi("carte2", true);
  $("#carte1").addEventListener("keydown", e => {
    const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 12, PageDown: -12, Home: -Infinity, End: Infinity }[e.key];
    if (d) { e.preventDefault(); changer({ k: borne(S.k + d, 0, J.TR.length - 1) }); }
  });
  const b = $("#bandes"); b.addEventListener("click", e => { const l = e.target.closest(".ligne"); if (l) changer({ m: +l.dataset.m }); });
  b.addEventListener("keydown", e => { const l = e.target.closest(".ligne"); if (l && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); const m = l.dataset.m; changer({ m: +m }); $(`.ligne[data-m="${m}"]`).focus(); } });
  $("#ile").addEventListener("pointermove", G.relever); $("#ile").addEventListener("pointerleave", () => { $("#releve").innerHTML = ""; });
}
