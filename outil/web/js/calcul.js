/* Calcul personnalisé : panneau, refus, suivi et annulation. Les règles qui comptent sont en Python. */
import { $, $$, J, S, T, echap, nf, pct, pctCourt, periodes, typo } from "./noyau.js";

let local = null;        // état du serveur local, ou null si l'outil est ouvert en version publiée
let minuteur = null, retour = () => {};
const PPY = { daily: 252, weekly: 52, monthly: 12 };

export async function lireJson(url, options) {
  const r = await fetch(url, options);
  if (!(r.headers.get("Content-Type") ?? "").includes("json")) throw new Error(`Réponse inattendue (${r.status})`);
  return { code: r.status, corps: await r.json() };
}
const api = (methode, chemin, corps) => lireJson(chemin, { method: methode, headers: { "X-Outil": "1", ...(corps ? { "Content-Type": "application/json" } : {}) }, body: corps && JSON.stringify(corps) });

/* ---------- messages au-dessus des résultats ---------- */
const actions = {};
export function dire(html, boutons = [], jauge = false) {
  $("#message").innerHTML = html ? `<div class="msg"><p>${html}</p>${boutons.map(([t], i) => `<button class="bt" type="button" data-i="${i}">${t}</button>`).join("")}${jauge ? '<div class="jauge"><i id="av-b"></i></div>' : ""}</div>` : "";
  boutons.forEach(([, f], i) => { actions[i] = f; });
}
$("#message").addEventListener("click", e => { const b = e.target.closest("[data-i]"); if (b) actions[b.dataset.i](); });
const effacer = () => { if (J.perso) rappel(); else dire(""); };
/** Un calcul personnalisé affiché se voit toujours, et se quitte d'un clic. */
export function rappel() { dire("<b>Résultats du calcul personnalisé.</b> Crises et Peut-on conclure ? gardent les résultats fournis.".replace(/ ([?:])/g, "\u00a0$1"), [["Revenir aux résultats fournis", () => retour(null)]]); }

/* ---------- panneau ---------- */
const F = $("#form"), champ = n => F.elements[n], nombre = n => champ(n).value.trim() === "" ? NaN : +champ(n).value;
function lire() {
  return { debut: champ("debut").value, fin: champ("fin").value, univers: champ("univers").value, frequence: champ("frequence").value, rendement: champ("rendement").value, risque: champ("risque").value,
    titres: nombre("titres"), fenetre: nombre("fenetre"), pas: nombre("pas"), rf: nombre("rf") / 100, plafond: nombre("plafond") / 100, frais: nombre("frais") * 100 };
}
function remplir(r) {
  for (const n of ["debut", "fin", "univers", "frequence", "rendement", "risque", "titres", "fenetre", "pas"]) champ(n).value = r[n];
  champ("rf").value = +(r.rf * 100).toFixed(3); champ("plafond").value = +(r.plafond * 100).toFixed(3); champ("frais").value = +(r.frais / 100).toFixed(4);
}
const CHAMPS = { dates: ["debut", "fin"] };
function montrerErreurs(E) {
  $$("[aria-invalid]", F).forEach(c => { c.removeAttribute("aria-invalid"); c.removeAttribute("aria-describedby"); });
  $$(".err", F).forEach(e => { e.hidden = true; e.textContent = ""; });
  for (const [n, texte] of Object.entries(E)) {
    const place = $("#e-" + n) ?? $("#e-general"); place.hidden = false; place.textContent = typo(texte);
    for (const c of CHAMPS[n] ?? [n]) if (champ(c)) { champ(c).setAttribute("aria-invalid", "true"); champ(c).setAttribute("aria-describedby", place.id); }
  }
}
/** Mêmes règles que `outil/calculs.py`, pour répondre pendant la saisie. */
function verifier() {
  const r = lire(), E = {}, bas = local?.debut ?? "2012-01-03", haut = local?.fin ?? "2025-12-30", j = d => d.split("-").reverse().join("/");
  if (!r.debut || !r.fin) E.dates = "Donner un début et une fin."; else if (r.fin <= r.debut) E.dates = "La fin doit venir après le début."; else if (r.debut < bas || r.fin > haut) E.dates = `Les cours enregistrés vont du ${j(bas)} au ${j(haut)}.`;
  const entre = (n, a, b, t, entier) => { if (!(r[n] >= a - 1e-9 && r[n] <= b + 1e-9) || (entier && !Number.isInteger(r[n]))) E[n] = t; };
  entre("titres", 10, 120, "Choisir entre 10 et 120 actions.", true); entre("fenetre", 12, 756, "Étudier entre 12 et 756 périodes.", true); entre("pas", 1, 60, "Décider toutes les 1 à 60 périodes.", true);
  entre("rf", 0, .08, "Choisir un taux entre 0 et 8 %."); entre("plafond", .02, 1, "Choisir un poids maximal entre 2 et 100 %."); entre("frais", 0, 50, "Choisir des frais entre 0 et 0,5 %.");
  if (r.univers === "tous") delete E.titres;
  else if (!E.titres && !E.plafond && r.titres * r.plafond <= 1.2 + 1e-9) E.titres = `${r.titres} actions à ${pctCourt(r.plafond * 100)} au plus : tout revient presque à 1/N. Ajouter des actions ou relever le poids maximal.`;
  const nom = periodes(r.frequence), n = E.dates ? 0 : Math.floor((T(r.fin) - T(r.debut)) / 864e5 / 365.25 * PPY[r.frequence]);
  if (!E.dates && !E.fenetre && r.fenetre >= n) E.fenetre = `Il n’y a que ${nf(n, 0)} ${nom} : aucune décision possible. Raccourcir le passé étudié.`;
  montrerErreurs(E); champ("titres").disabled = r.univers === "tous";
  $("#a-fenetre").textContent = E.dates || E.fenetre || E.pas ? "" : `En ${nom}. Environ ${nf(Math.floor((n - r.fenetre) / r.pas), 0)} décisions sur la période.${r.fenetre > n / 2 ? " C’est peu : le résultat sera fragile.".replace(" :", "\u00a0:") : ""}`;
  $("#a-risque").textContent = r.risque === "empirique" && r.fenetre < r.titres ? "Moins de périodes que d’actions\u00a0: estimation instable. Préférer Ledoit-Wolf." : "";
  return !Object.keys(E).length;
}
export function ouvrir() {
  const ok = local?.cours;
  $("#p-intro").textContent = ok ? "Le calcul se fait sur cet ordinateur. Il prend de quelques secondes à quelques minutes." : local ? "Les cours ne sont pas sur cet ordinateur. Ils ne sont pas distribués avec le code\u00a0: le calcul est indisponible, les résultats fournis restent affichés." : "Cette version publiée montre les résultats fournis. Pour calculer, installer l’outil et avoir les cours sur son ordinateur.";
  $("#b-lancer").disabled = !ok || Boolean(minuteur); $("#b-lancer").textContent = minuteur ? "Calcul déjà en cours" : "Lancer le calcul";
  verifier(); $("#panneau").showModal();
}
async function lancer(e) {
  e.preventDefault(); const b = $("#b-lancer");
  if (!verifier()) { F.querySelector("[aria-invalid]").focus(); return; }
  b.disabled = true;
  try {
    const { code, corps } = await api("POST", "api/calcul", lire());
    if (code === 400) { montrerErreurs(corps.erreurs); (F.querySelector("[aria-invalid]") ?? b).focus(); }
    else if (code === 409 && corps.raison === "cours") { local.cours = false; $("#panneau").close(); ouvrir(); }
    else if (code === 202 || code === 409) { $("#panneau").close(); scrollTo(0, 0); suivreCalcul(); }
    else throw new Error(corps.raison);
  } catch { montrerErreurs({ general: "L’outil ne répond plus. Vérifier qu’il tourne encore, puis réessayer. La saisie est gardée." }); }
  b.disabled = Boolean(minuteur);
}

/* ---------- suivi ---------- */
let rates = 0;
function suivreCalcul() {
  clearInterval(minuteur); rates = 0;
  dire('<b>Calcul en cours</b>, <span id="av">préparation des cours</span>. Les résultats précédents restent affichés.', [["Annuler", annuler]], true);
  $("#av-b").style.transform = "scaleX(0)";
  minuteur = setInterval(interroger, 700);
}
const finir = () => { clearInterval(minuteur); minuteur = null; };
async function interroger() {
  const tour = minuteur; let r;
  try { r = (await api("GET", "api/calcul")).corps; rates = 0; } catch { r = null; rates++; }
  if (tour !== minuteur) return; // annulé ou relancé entre-temps
  if (!r) {
    if (rates >= 4) { finir(); dire("<b>L’outil ne répond plus.</b> Vérifier qu’il tourne encore. Les résultats affichés restent valables.", [["Réessayer", suivreCalcul], ["Fermer", effacer]]); }
    return;
  }
  if (r.etat === "en_cours") {
    if (r.total) { $("#av").textContent = pct(r.fait / r.total * 100, 0); $("#av-b").style.transform = `scaleX(${r.fait / r.total})`; }
    return;
  }
  finir(); if (r.reglages) remplir(r.reglages);
  if (r.etat === "fini") return afficher();
  if (r.etat === "vide") return dire("<b>Aucune décision sur cette période.</b> Le passé étudié la couvre entièrement\u00a0: il ne reste rien à mesurer.", [["Modifier les réglages", ouvrir], ["Fermer", effacer]]);
  if (r.etat === "echec") return dire(`<b>Le calcul a échoué.</b> ${echap(r.raison)} Les réglages sont gardés.`, [["Modifier les réglages", ouvrir], ["Fermer", effacer]]);
  effacer();
}
async function afficher() {
  try { const { code, corps } = await api("GET", "api/resultat"); if (code !== 200) throw new Error(corps.raison); retour(corps); }
  catch { dire("<b>Le résultat n’a pas pu être lu.</b>", [["Réessayer", afficher], ["Fermer", effacer]]); }
}
async function annuler() {
  finir(); effacer();
  try { await api("DELETE", "api/calcul"); } catch { /* serveur arrêté : le calcul l'est aussi */ }
}

/** `poser(jeu)` affiche un jeu calculé ; `poser(null)` revient aux résultats fournis. */
export async function brancher(poser) {
  retour = poser; remplir(J.M.reglages);
  $("#b-regl").onclick = ouvrir; $("#b-fermer").onclick = () => $("#panneau").close();
  F.addEventListener("input", verifier); F.addEventListener("submit", lancer);
  $("#panneau").addEventListener("click", e => { if (e.target === e.currentTarget) e.currentTarget.close(); });
  try { const { code, corps } = await api("GET", "api/etat"); local = code === 200 ? corps : null; } catch { local = null; }
  if (local?.calcul.etat === "en_cours") suivreCalcul();
  else if (local?.calcul.etat === "fini") { remplir(local.calcul.reglages); dire("<b>Un calcul personnalisé est prêt.</b>", [["L’afficher", afficher], ["L’effacer", annuler]]); }
}
