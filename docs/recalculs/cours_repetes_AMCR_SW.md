# Cours répétés avant la cotation américaine (AMCR, SW)

**Problème.** Dans `yfinance_2026-12-23`, deux titres ont un prix souvent recopié d'une séance à l'autre :
AMCR (43 % de rendements nuls) et SW (59 %). Les 154 autres : 4 % au plus. Leur volatilité paraît trop basse,
donc les stratégies de risque peuvent les surpondérer. Le contrôle des absences (B-047) ne voit rien : le prix
n'est pas absent. Seul l'univers μ (`StratifiedBySector(100)`) les contient.

**Décision (2026-12-23)** : ignorer leurs prix d'avant la cotation américaine.

| Titre | Première séance gardée | Source |
|---|---|---|
| AMCR | 2019-06-11 | [rapport annuel 2019 d'Amcor, SEC](https://www.sec.gov/Archives/edgar/data/1748790/000174879019000003/amcor-2019form10xkxjune302.htm) : fusion avec Bemis achevée, actions échangées au NYSE |
| SW | 2024-07-08 | [avis de la Bourse de Londres](https://www.lse.co.uk/rns/SWR/completion-of-listing-tlsqq1xg5cc4hw8.html) : cotation au NYSE annoncée pour ce jour. Les prix du snapshot changent à chaque séance ensuite |

**Règles**
- Le masque s'applique dans `scripts/recalcul_readme.py`, à la lecture. Le snapshot brut ne change pas.
- Il s'applique **avant** les deux nettoyages : « avant » et « après » B-039 reçoivent les mêmes prix.
- Pas de regard vers le futur : la date de cotation est connue le jour même. Le titre entre dans l'univers
  comme tout titre introduit plus tard. « Avant » l'écarte entièrement (plus de 5 % de manquants).
- Nouveau contrôle après masque : arrêt si un titre a plus de **25 %** de rendements nuls dans une fenêtre
  d'estimation (252 séances). Seuil choisi au-dessus du pire cas sain (NWS). `--seuil-prix-repetes`.
- La sortie Markdown cite les prix ignorés et le contrôle.

**Réussite.** Tests rouges puis verts ; prix réels acceptés avec le masque, refusés sans lui ; suite verte ;
moteur et golden inchangés.

## Résultat (2026-12-23)

4 tests sur 5 rouges avant, 5 verts après. Sur `yfinance_2026-12-23` : 1 778 prix d'AMCR et 3 146 de SW ignorés ;
pire titre restant NWS, 19 % d'une fenêtre. Sans le masque, le script refuse : AMCR 95 %, SW 85 %.
