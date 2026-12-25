/* Graphiques SVG. Chaque fonction redessine tout : les données sont petites. */
import { $, A, IC, J, NOMS, S, T, avant, borne, dire, jour, nf, num, pct, proche, run, sig } from "./noyau.js";

/* K : agrandissement des grands écrans. H : hauteur de la fenêtre à cette échelle. */
let K = 1, H = 900;
/** Couleurs de la charte, lues dans `style.css` : un seul endroit à changer. */
export const C = {};
export function mesurer() {
  const s = getComputedStyle(document.documentElement);
  K = parseFloat(s.fontSize) / 16; H = innerHeight / K;
  for (const n of ["nuit", "terre", "ocre", "ile", "grille", "e1", "e2", "e3", "e4", "e5"]) C[n] = s.getPropertyValue("--" + n).trim();
  FONDS = [[0, C.e1], [.05, C.e2], [.1, C.e3], [.2, C.e4], [.3, C.e5]];
}
const tel = () => innerWidth <= 700;
export const hauteurs = { carte1: () => tel() ? 400 : borne(H - 636, 280, 560), carte2: () => tel() ? 360 : borne(H - 740, 280, 520) };
function toile(s, h) {
  const w = Math.max(120, s.clientWidth / K); // jamais nulle, même pendant un redimensionnement
  s.setAttribute("viewBox", `0 0 ${w} ${h}`); s.setAttribute("height", h * K);
  return w;
}
let FONDS = [];
export const teinte = v => FONDS.filter(f => -v >= f[0]).at(-1)?.[1] ?? C.e1;

const memoire = {};
/** Valeur au-dessus de la ligne d'eau, pertes en dessous, même axe du temps. */
export function carte(id, t0, t1, nav, dd, ref) {
  const s = $("#" + id), h = hauteurs[id](), w = toile(s, h), g = 40, d = 6, { TD } = J;
  const i0 = Math.max(0, TD.findIndex(t => t >= t0)), i1 = TD.findLastIndex(t => t <= t1), part = X => X.slice(i0, i1 + 1);
  const tt = part(TD), P = part(dd), Q = part(ref.dd), plein = t1 - t0 >= J.T1 - J.T0;
  const n = part(nav).map((v, _, a) => v / (plein ? 1 : a[0])), z = part(ref.nav).map((v, _, a) => v / (plein ? 1 : a[0]));
  const haut = Math.max(...n, ...z) * 1.04, bas = Math.min(plein ? 1 : Infinity, ...n, ...z) * (plein ? 1 : .96);
  const creux = Math.max(.44, -Math.min(...P, ...Q) * 1.08), eau = Math.round((h - 24) * .56), fond = h - 26;
  const X = t => g + (t - tt[0]) / (tt.at(-1) - tt[0] || 1) * (w - g - d);
  const Yv = v => eau - Math.log(Math.max(v, bas) / bas) / Math.log(haut / bas) * (eau - 12), Yd = v => eau - v / creux * (fond - eau);
  const L = (V, f) => V.map((v, i) => X(tt[i]).toFixed(1) + " " + f(v).toFixed(1)).join("L"), cote = (V, f) => `M${X(tt[0])} ${eau}L${L(V, f)}L${X(tt.at(-1))} ${eau}Z`;
  const paliers = (haut / bas > 2.6 ? [.25, .5, 1, 2, 4, 8, 16, 32] : [.6, .8, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.4]).filter(v => v < haut && v > bas * 1.02);
  const an = [], a0 = new Date(tt[0]).getUTCFullYear(), a1 = new Date(tt.at(-1)).getUTCFullYear();
  if (a1 - a0 > 4) {
    const pas = Math.ceil((a1 - a0 + 1) * 46 / (w - g));
    for (let a = a0; a <= a1; a += pas) { const x = X(T(a + "-07-01")); if (x > g + 10 && x < w - 16) an.push([x, a]); }
  } else for (let a = a0; a <= a1; a++) for (const m of [0, 3, 6, 9]) {
    const t = Date.UTC(a, m, 1);
    if (t >= tt[0] && t <= tt.at(-1) - 20 * 864e5 && (w > 560 || m % 6 === 0)) an.push([X(t) + 14, dire(new Date(t).toISOString().slice(0, 10), { month: "short" }) + (m ? "" : " " + a)]);
  }
  const sondes = [];
  P.map((v, i) => [v, i]).filter(q => q[0] < -.1).sort((a, b) => a[0] - b[0]).forEach(q => { if (sondes.length < 8 && sondes.every(r => Math.abs(X(tt[r[1]]) - X(tt[q[1]])) > 54)) sondes.push(q); });
  const cran = creux > .6 ? .2 : .1, prof = []; for (let p = cran; p < creux; p += cran) prof.push(p);
  s.innerHTML = paliers.map(v => `<path d="M${g} ${Yv(v)}H${w - d}" stroke="${C.grille}"/><text x="${g - 8}" y="${Yv(v) + 5}" text-anchor="end">×${v.toLocaleString("fr-FR")}</text>`).join("") +
    `<path d="${cote(n, Yv)}" fill="${C.terre}"/><path d="M${L(n, Yv)}" fill="none" stroke="${C.ocre}" stroke-width="2" stroke-linejoin="round"/>` +
    FONDS.map(([p, c], i) => `<clipPath id="${id}f${i}"><rect x="0" y="${Yd(-p)}" width="${w}" height="${Math.max(0, Yd(-(FONDS[i + 1]?.[0] ?? 1)) - Yd(-p))}"/></clipPath><path d="${cote(P, Yd)}" fill="${c}" clip-path="url(#${id}f${i})"/>`).join("") +
    `<path d="M${L(P, Yd)}" fill="none" stroke="${C.e4}" stroke-width="1.3" stroke-linejoin="round"/>` +
    (S.m ? `<path d="M${L(z, Yv)}" fill="none" stroke="${C.nuit}" stroke-width="1.5" stroke-dasharray="5 3"/><path d="M${L(Q, Yd)}" fill="none" stroke="${C.nuit}" stroke-width="${plein ? 1 : 1.5}" stroke-dasharray="${plein ? "3 3" : "5 3"}" opacity="${plein ? .7 : 1}"/>` : "") +
    `<path d="M${g} ${eau}H${w - d}" stroke="${C.nuit}" stroke-width="1.5"/><text x="${g - 8}" y="${eau + 5}" text-anchor="end">0 %</text>` +
    prof.map(p => `<text x="${g - 8}" y="${Yd(-p) + 5}" text-anchor="end" class="eau">−${Math.round(p * 100)}</text>`).join("") + `<text x="${g + 8}" y="${fond - 3}" class="eau fin">baisse depuis le plus haut, en %</text>` +
    sondes.map(([v, i]) => `<text x="${borne(X(tt[i]), g + 14, w - 20)}" y="${Yd(v) + 17}" text-anchor="middle" class="eau halo">−${Math.round(-v * 100)}</text>`).join("") +
    an.map(a => `<text x="${a[0]}" y="${h - 4}" text-anchor="middle">${a[1]}</text>`).join("") + `<g class="sonde"></g>`;
  s.setAttribute("aria-label", `Date sur la carte. ${NOMS[S.m]} : valeur ×${nf(n.at(-1), 2)} à la fin, ${S.m ? `1/N ×${nf(z.at(-1), 2)}, ` : ""}plus forte baisse ${pct(Math.min(...P) * 100)}`);
  memoire[id] = { X, Yv, Yd, tt, n, P, i0, g, d, w };
}
/** Décision la plus proche du pointeur, sur la carte `id`. */
export function viser(id, clientX) {
  const m = memoire[id], x = (clientX - $("#" + id).getBoundingClientRect().left) / K;
  return proche(J.TR, m.tt[0] + borne((x - m.g) / (m.w - m.g - m.d), 0, 1) * (m.tt.at(-1) - m.tt[0]));
}
export function sonde(id) {
  const m = memoire[id]; if (!m) return;
  const j = borne(avant(J.TD, J.TR[S.k]) - m.i0, 0, m.tt.length - 1), x = m.X(m.tt[j]), y = m.Yd(m.P[j]);
  const s = $("#" + id); s.setAttribute("aria-valuenow", S.k); s.setAttribute("aria-valuetext", `${jour(J.M.decisions[S.k])}, baisse ${pct(m.P[j] * 100)}`);
  $(`#${id} .sonde`).innerHTML = `<path d="M${x} 6V${y}" stroke="${C.nuit}" stroke-width="1.5"/><path d="M${x - 5} ${y - 12}h10l3 12h-16z" fill="${C.nuit}"/><circle cx="${x}" cy="${m.Yv(m.n[j])}" r="6" fill="${C.terre}" stroke="${C.nuit}" stroke-width="2.5"/>`;
}

export function bandes() {
  const s = $("#bandes"), r = tel() ? 40 : 28, hb = r - 6, g = tel() ? 0 : 198, h = 6 * r + 20, w = toile(s, h), { TD } = J, X = t => g + (t - TD[0]) / (TD.at(-1) - TD[0]) * (w - g);
  const an = [], a0 = new Date(TD[0]).getUTCFullYear(), a1 = new Date(TD.at(-1)).getUTCFullYear(), saut = Math.ceil((a1 - a0 + 1) * 44 / (w - g));
  for (let a = a0; a <= a1; a += saut) { const x = X(T(a + "-07-01")); if (x > g + 10 && x < w - 16) an.push(`<text x="${x}" y="${h - 2}" text-anchor="middle">${a}</text>`); }
  s.innerHTML = NOMS.map((nom, m) => {
    const y = m * r, V = run(m).dd, L = [], on = m === S.m, lt = tel() ? nom.length * 7.8 + 16 : g - 8; let i0 = 0;
    for (let i = 1; i <= V.length; i++) if (i === V.length || teinte(V[i]) !== teinte(V[i0])) { L.push(`<rect x="${X(TD[i0]).toFixed(1)}" y="${y}" width="${(X(TD[Math.min(i, V.length - 1)]) - X(TD[i0]) + .4).toFixed(1)}" height="${hb}" fill="${teinte(V[i0])}"/>`); i0 = i; }
    return `<g class="ligne" data-m="${m}" tabindex="0" role="button" aria-pressed="${on}" aria-label="${nom}, pire baisse ${pct(run(m).mdd)}"><rect x="0" y="${y}" width="${w}" height="${hb}" fill="#fff"/>${L.join("")}<rect class="fond" x="${g + 1}" y="${y + 1}" width="${Math.max(0, w - g - 2)}" height="${hb - 2}" fill="none" stroke="${on ? C.nuit : "none"}" stroke-width="2.5"/><rect x="0" y="${y}" width="${lt}" height="${hb}" rx="${tel() ? 0 : 6}" fill="${on ? C.terre : "#fff"}"/><text x="8" y="${y + hb / 2 + 5}" class="${on ? "nom gras" : "nom"}">${nom}</text></g>`;
  }).join("") + an.join("");
}

export function passe(t) {
  const s = $("#passe"), w = toile(s, 72), max = Math.max(.62, ...IC(t).map(v => Math.abs(v) * 1.08)), x = v => w / 2 + v / max * w / 2;
  const zone = (k, c) => `<rect x="${x(t.gap - k * t.se)}" y="24" width="${x(k * t.se) - x(-k * t.se)}" height="22" rx="11" fill="${c}"/>`, g = t.gap < 0;
  s.innerHTML = zone(1.96, C.e1) + zone(1.282, C.e2) + zone(.674, C.e3) + `<path d="M${x(0)} 14V54" stroke="${C.nuit}" stroke-width="2"/><text x="${x(0)}" y="69" text-anchor="middle">aucun écart</text><circle cx="${x(t.gap)}" cy="35" r="6.5" fill="${C.terre}" stroke="${C.nuit}" stroke-width="2.5"/><text x="${x(t.gap) + (g ? -9 : 9)}" y="17" text-anchor="${g ? "end" : "start"}" class="fort">${sig(t.gap)}</text>`;
}

export function histogramme(o) {
  const s = $("#histo"), h = tel() ? 230 : borne(H - 640, 230, 380), w = toile(s, h), bas = h - 30, va = o.lignes["VaR 5 %"][0], B = A.crises.classes, mx = Math.max(...o.histo);
  const i0 = o.histo.findIndex(v => v > 4), i1 = o.histo.findLastIndex(v => v > 4) + 1, X = v => 6 + (v - B[i0]) / (B[i1] - B[i0]) * (w - 12), large = B[i1] - B[i0], pas = large > 60 ? (w < 460 ? 40 : 20) : large > 24 ? 10 : 5, tk = [];
  for (let v = Math.ceil(B[i0] / pas) * pas; v <= B[i1]; v += pas) tk.push(v);
  s.innerHTML = o.histo.slice(i0, i1).map((v, i) => { const a = B[i0 + i], y = bas - v / mx * (bas - 42); return `<rect x="${X(a) + 1}" y="${y}" width="${Math.max(1, X(a + 2) - X(a) - 2)}" height="${bas - y}" fill="${a >= va ? C.e5 : a >= 0 ? C.e3 : C.terre}" rx="2"><title>${v} scénarios entre ${num(-a, 0)} et ${num(-a - 2, 0)} %</title></rect>`; }).join("") +
    `<path d="M0 ${bas}H${w}" stroke="${C.nuit}" stroke-width="1.5"/>` + tk.map(v => `<text x="${borne(X(v), 16, w - 20)}" y="${bas + 18}" text-anchor="middle">${v === 0 ? "0" : (v > 0 ? "−" : "+") + Math.abs(v)}</text>`).join("") +
    `<path d="M${X(va)} 18V${bas}" stroke="${C.nuit}" stroke-width="1.5" stroke-dasharray="6 4"/><text x="${X(va) - 8}" y="28" text-anchor="end" class="gras">${w < 460 ? `1 cas sur 20 : ${pct(-va)} ou pire` : `1 cas sur 20 perd plus de ${pct(va)}`}</text>`;
  s.setAttribute("aria-label", `Répartition des résultats, en % du capital : une fois sur vingt, la perte dépasse ${pct(va)}`);
}

export function choc([sans, avec]) {
  const s = $("#choc"), w = toile(s, 96), max = Math.max(60, avec);
  s.innerHTML = [["Sans choc", sans], ["Avec le choc", avec]].map(([n, v], i) => { const y = 16 + i * 46, L = v / max * (w - 64); return `<text x="0" y="${y - 4}">${n}</text><rect x="0" y="${y + 2}" width="${L}" height="16" rx="3" fill="${teinte(-v / 100)}"/><text x="${L + 8}" y="${y + 15}" class="fort">${pct(-v)}</text>`; }).join("");
  s.setAttribute("aria-label", `Perte dépassée une fois sur vingt en un mois : ${pct(sans)} sans choc, ${pct(avec)} avec`);
}

let relief = null;
/** L'île : hauteur d'un contour = intervalle sur l'écart ; largeur = intervalle sur la moyenne des deux Sharpe. */
export function ile([m, g, sm, sg], p) {
  const s = $("#ile"), petit = s.clientWidth / K < 620, h = petit ? 420 : borne(H - 330, 480, 700), w = toile(s, h);
  const x = v => 58 + (v - .1) / 1.7 * (w - 78), y = v => h * .5 - v / .36 * (h * .5 - 34), E = [[95, 1.96, C.e1], [80, 1.282, C.e2], [50, .674, C.e3]];
  relief = b => -(b - h * .5) / (h * .5 - 34) * .36;
  s.innerHTML = `<rect width="${w}" height="${h}" fill="${C.terre}"/>` + [-.3, -.2, -.1, .1, .2, .3].map(v => `<path d="M58 ${y(v)}H${w}" stroke="${C.ile}"/><text x="50" y="${y(v) + 5}" text-anchor="end">${sig(v, 1)}</text>`).join("") + [.5, 1, 1.5].map(v => `<path d="M${x(v)} 0V${h - 26}" stroke="${C.ile}"/><text x="${x(v)}" y="${h - 9}" text-anchor="middle">${nf(v, 1)}</text>`).join("") +
    E.map(([, k, c]) => `<ellipse cx="${x(m)}" cy="${y(g)}" rx="${x(m + k * sm) - x(m)}" ry="${y(g - k * sg) - y(g)}" fill="${c}" stroke="${C.nuit}"/>`).join("") + (sg > .05 ? E.map(([q, k]) => `<text x="${x(m) + (x(m + k * sm) - x(m)) * .814}" y="${y(g) - (y(g - k * sg) - y(g)) * .581 + 5}" text-anchor="middle" class="eau halo">${q} %</text>`).join("") : "") +
    `<path d="M58 ${y(0)}H${w}" stroke="${C.nuit}" stroke-width="2.5"/><text x="50" y="${y(0) + 5}" text-anchor="end">0</text><text x="72" y="${y(.3) + 26}" class="rive">${p.A} devant</text><text x="72" y="${y(-.3) + (petit ? 20 : -14)}" class="rive">${p.B} devant</text><circle cx="${x(m)}" cy="${y(g)}" r="8" fill="${C.terre}" stroke="${C.nuit}" stroke-width="3"/>` +
    (petit ? "" : `<path d="M${x(m)} ${y(g) + 9}V${h - 86}" stroke="${C.nuit}" stroke-width="1.5"/><text x="${x(m)}" y="${h - 68}" text-anchor="middle" class="fort">écart mesuré ${sig(p.gap, 3)}</text><text x="${w - 14}" y="24" text-anchor="end" class="eau">hauteur d’un contour : intervalle sur l’écart</text>`) +
    `<text x="${w - 14}" y="${h - 32}" text-anchor="end" class="eau">moyenne des deux Sharpe</text><text x="66" y="24" class="eau">écart de Sharpe</text><g id="releve"></g>`;
}
export function relever(e) {
  const q = $("#ile").getBoundingClientRect(), a = (e.clientX - q.left) / K, b = (e.clientY - q.top) / K, g = a > q.width / K - 160;
  $("#releve").innerHTML = `<circle cx="${a}" cy="${b}" r="4" fill="${C.nuit}"/><text x="${a + (g ? -12 : 12)}" y="${b - 10}" text-anchor="${g ? "end" : "start"}" class="halo gras">écart ${sig(relief(b))}</text>`;
}
