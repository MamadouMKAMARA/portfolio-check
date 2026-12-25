# Charte de l'interface — Portfolio Check

> Charte de l'interface construite dans `outil/`. Direction retenue : la Carte des fonds (2026-12-25).

## Base commune
- **Premier écran** : réglages, valeur contre 1/N, pertes, chiffres clés, poids à une date et verdict, sans clic préalable.
- **Honnêteté** : le verdict suit p < 0,05. Le plus petit écart détectable est une autre information (80 % de chances de le
  voir) ; il n'est jamais présenté comme la ligne de décision. Aucun vert ni rouge pour un écart non concluant.
- **Sharpe** : celui du tableau est géométrique, celui du test arithmétique. L'écran le dit à côté du chiffre.
- **Provenance** : snapshot, « résultats précalculés » et biais de survie toujours visibles. Seuls les réglages réellement
  calculés sont des commandes ; les autres sont écrits en texte.
- **Mots** : un mot par idée, partout le même ; lexique accessible depuis chaque page.
- **Texte** : une phrase par idée, casse normale, 14 px au minimum, chiffres alignés, virgule décimale, vrai signe moins.
- **Graphiques** : un axe par graphique ; 1/N garde toujours la même couleur ; le tableau des mêmes chiffres est disponible.
- **Mouvement** : 150 à 420 ms, seulement en réponse à un geste ; rien si `prefers-reduced-motion`.
- **Accès** : tout au clavier, focus visible, contraste d'au moins 4,5:1, commandes tactiles d'environ 40 px ou plus.
- **Refusé** : grille de cartes identiques, dégradés, icônes décoratives, titres en capitales, fond noir et accent néon,
  crème avec serif et terracotta.

## Carte des fonds, version outil
- **Idée** : une perte est une profondeur. Terre jaune au-dessus de la ligne d'eau (valeur), fonds bleus en dessous (pertes).
- **Structure** : menu à gauche, réglages à droite du titre, une ligne de chiffres, grand graphique à gauche, détail à droite.
  Tablette : menu réduit aux icônes nommées. Téléphone : menu en bas.
- **Pages** : Vue d'ensemble, Simulation, Crises, Peut-on conclure ?
- **Police** : Ysabeau Office (OFL), italique pour ce qui touche à l'eau.
- **Couleurs** : bleu nuit `#13293D` (menu, texte, choix actif), jaune `#F1DC82` (terre, onglet actif), blanc (cartes), fond `#EAF1F5`,
  profondeurs `#D3E8F1` `#85B6D2` `#5A9FCA` `#22699F` `#0C3B66`. Plus de magenta : 1/N est un trait bleu nuit en pointillé.
- **Cartes** : blanches, coins de 14 px, sans ombre ni contour, de tailles différentes selon leur contenu.
- **Écart assumé** : le fond le plus clair (moins de 5 %) est sous 2:1 ; un trait le double.

Directions écartées : Mètre ruban (idée venue d'une photo d'objet) et Multipiste (trop d'informations).

## Technique retenue
Pages HTML, CSS et JS sans étape de compilation, avec deux sources pour le même format de données :
1. **un fichier de résultats précalculés**, publiable sans les cours (c'est déjà ce que font les maquettes) ;
2. **une petite API Python** locale (bibliothèque standard) au-dessus du paquet, pour qui possède les cours et veut changer
   tous les réglages.
Raison : Streamlit impose sa mise en page et recharge la page à chaque geste, ce qui interdit ces trois interactions.
