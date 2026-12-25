/* Démarrage : charge les résultats, choisit la page, montre les états de chargement et d'erreur. */
import { $, $$, J, changer, poserAnalyses, poserJeu, S, suivre } from "./noyau.js";
import { mesurer } from "./graphiques.js";
import * as P from "./pages.js";
import * as C from "./calcul.js";

let pret = false, fourni = null;

function router(focus) {
  const demande = location.hash.slice(1), p = P.PAGES[demande] ? demande : "ensemble";
  P.arreter(); document.body.dataset.page = p; $("#titre").textContent = P.PAGES[p]; document.title = `${P.PAGES[p]}, Portfolio Check`;
  $$("[data-p]").forEach(e => { e.hidden = !pret || e.dataset.p !== p; });
  $("#regl-m").hidden = $(".act").hidden = p === "crises" || p === "conclure"; $("#regl-c").hidden = p !== "crises"; $("#regl-p").hidden = p !== "conclure";
  $$("nav a").forEach(a => { if (a.hash === "#" + p) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  if (pret) P.dessiner(); else if (!$("#etat .plein")) $("#etat").innerHTML = squelette(p);
  if (focus) { scrollTo(0, 0); $("#titre").focus({ preventScroll: true }); }
}
function squelette(p) {
  const l = (w, h) => `<b style="width:${w};height:${h}rem"></b>`, c = h => `<div class="c">${l("38%", 1.2)}${l("100%", h)}</div>`;
  return `<div class="os" role="status" aria-label="Chargement des résultats">${p === "ensemble" ? `<div class="c">${l("100%", 3)}</div>` : ""}<div class="gr g2"><div class="pile">${c(20)}${c(9)}</div><div class="pile cote">${c(7)}${c(14)}</div></div></div>`;
}
const actif = oui => { $$(".tete select, .tete button, .tete input").forEach(e => { e.disabled = !oui; }); document.body.toggleAttribute("aria-busy", !oui); };

async function charger() {
  pret = false; actif(false); $("#etat").innerHTML = ""; router(false);
  try {
    const [r, a] = await Promise.all(["donnees/resultats.json", "donnees/analyses.json"].map(async u => { const { code, corps } = await C.lireJson(u); if (code !== 200) throw new Error(u); return corps; }));
    if (!r.runs || !r.poids || !a.crises || !a.conclure) throw new Error("contenu incomplet");
    fourni = r; poserAnalyses(a); poserJeu(r);
  } catch (e) {
    console.error(e);
    $("#etat").innerHTML = `<div class="c plein" role="alert"><h2>Les résultats n’ont pas pu être lus</h2><p>Un fichier de résultats est absent ou abîmé, ou l’outil a été arrêté. Les réglages sont gardés.</p><code>outil/web/donnees/</code><div><button class="bt fort" type="button" id="encore">Réessayer</button></div></div>`;
    $("#encore").onclick = charger; $("#encore").focus(); document.body.removeAttribute("aria-busy"); return;
  }
  actif(true); pret = true; $("#etat").innerHTML = ""; P.reglagesAnalyses(); P.reglagesPages(); router(false);
  if (!charger.fait) { charger.fait = true; C.brancher(poser); }
}
function poser(jeu) {
  poserJeu(jeu ?? fourni); changer({ m: S.m }); P.reglagesPages(); P.dessiner();
  if (J.perso) C.rappel(); else C.dire("");
}

suivre(c => { if (pret) P.dessiner(c); });
P.brancher();
$("#saut").onclick = e => { e.preventDefault(); $("#titre").focus(); };
const lexique = $("#lexique");
$("#b-lexique").onclick = () => lexique.showModal(); $("#b-lex-fermer").onclick = () => lexique.close();
lexique.addEventListener("click", e => { if (e.target === lexique) lexique.close(); });
$("#b-export").onclick = () => {
  const a = document.createElement("a"), b = $("#b-export"); a.href = URL.createObjectURL(new Blob([P.rapport()], { type: "text/markdown" }));
  a.download = `rapport_portfolio_check_${new Date().toISOString().slice(0, 10)}.md`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  b.textContent = "Rapport exporté"; setTimeout(() => { b.textContent = "Exporter le rapport"; }, 1800);
};
addEventListener("hashchange", () => router(true));
let vu = "", image = 0;
const taille = () => { const t = `${innerWidth}x${innerWidth > 700 ? innerHeight : 0}`; if (t !== vu) { vu = t; cancelAnimationFrame(image); image = requestAnimationFrame(() => { mesurer(); if (pret) P.dessiner(); }); } };
addEventListener("resize", taille); mesurer(); vu = `${innerWidth}x${innerWidth > 700 ? innerHeight : 0}`;
document.fonts.ready.then(charger);
