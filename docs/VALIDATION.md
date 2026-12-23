# Validation

## Résultats (2026-12-14) — surface Sentinel-2 vs réserve officielle ABH Tensift

`python -m damwatch.validation.surface_vs_reserve` : pour chaque date Sentinel-2 d'août à novembre 2026 où
≥ 95 % de la retenue est observée sans nuage, surface en eau (10 m) comparée à la réserve publiée le même jour.

| Retenue | Méthode | Dates | Pearson r | p | Spearman ρ |
|---|---|---|---|---|---|
| Lalla Takerkoust (4,4 km², réserve 31 → 42 Mm³) | **SWIR (B11) + Otsu** | 18 | **0,80** | 7·10⁻⁵ | **0,88** |
| | MNDWI + Otsu | 18 | −0,09 | 0,73 | 0,20 |
| Yacoub El Mansour (2,5 km², réserve 43 → 49 Mm³) | SWIR (B11) + Otsu | 4 | −0,12 | 0,88 | −0,20 |

![Validation Tensift](figures/validation_tensift.png)

**Ce que ça montre**
- Sur Lalla Takerkoust, la surface mesurée sur la bande SWIR suit la réserve officielle, y compris les deux
  remplissages (septembre et mi-novembre) : r = 0,80 sur 18 dates indépendantes.
- Le MNDWI échoue sur cette retenue en été : l'eau, très sombre (eutrophisation), a un vert aussi faible que
  son SWIR, donc un MNDWI proche de 0. Le seuillage direct du SWIR, que l'eau absorbe quelle que soit sa
  couleur, n'a pas ce défaut. Même mécanisme que l'échec du U-Net sur Mansour Eddahbi en 2024.
- Yacoub El Mansour ne permet pas de conclure : 4 dates seulement passent le filtre nuages / ombres de relief,
  la réserve varie peu (±7 %) et, dans une gorge encaissée, le volume change surtout la hauteur d'eau, pas la
  surface. La surface est un bon indicateur pour les retenues de plaine ou à pentes douces, moins pour les
  retenues de gorge.
- Exiger ≥ 95 % de retenue observée est nécessaire : à 90 %, une date partiellement couverte fait chuter r
  de 0,80 à 0,64 sur Lalla Takerkoust.

**Conséquences pour la série mensuelle (méthode v2, 2026-12-14)**
- La surface principale est désormais celle du **SWIR + Otsu** ; la surface MNDWI est conservée
  (`water_km2_mndwi`). Sur des mois de contrôle de 4 retenues claires, les deux méthodes diffèrent de moins
  de 1,3 km² ; sur une eau sombre (Ahmed El Hansali 2022-07), le SWIR donne 4,3 km² là où le MNDWI tombait à 1,0.
- En cherchant la cause d'une chute aberrante (Al Massira 2021-12 : 1,2 km² entre 26,7 et 24,1), un **bug de
  données** est apparu : le catalogue contient pour certaines dates deux versions de chaque tuile (traitement
  d'origine 03.00 et retraitement 04.00 avec décalage +1000). Les mosaïquer ensemble faussait toute la scène.
  Le pipeline ne garde plus qu'une version par tuile (la plus récente) ; recalculé, ce mois donne 27,3 km².
  Toute la série est recalculée avec ces deux corrections.

**Correction de l'eau éclaircie (méthode v3, 2026-12-23)**
- Le contrôle de la série complète a montré des creux isolés du SWIR, presque tous entre mai et août, là où le
  MNDWI restait cohérent avec les mois voisins. Cause probable : le **reflet du soleil sur l'eau** (soleil haut),
  ou une brume. Sur quatre mois relus, l'eau vue par le seul MNDWI a un B11 médian de 0,14 à 0,20, au-dessus du
  seuil de 0,12.
- Règle : si le MNDWI voit plus de 1,1 fois la surface du SWIR, le masque est l'union des deux
  (`bright_water = true`). L'erreur inverse, l'eau sombre que le MNDWI rate, ne déclenche pas la règle.
- Exemples (SWIR → corrigé, médiane des mois voisins) : Youssef Ben Tachfine 2022-08 0,13 → 3,41 km² (3,38) ;
  SMBA 2025-05 14,4 → 30,1 (26,6) ; Mansour Eddahbi 2025-06 7,8 → 27,1 (22,5) ; Idriss 1er 2021-12 8,1 → 34,9 (33,9).
- **Limite** : cette règle n'est pas validée par les réserves officielles. Elle ne se déclenche sur aucune des
  22 dates de validation (août à novembre), dont les scores sont donc inchangés. Elle repose sur la cohérence
  avec les mois voisins, et l'union peut surestimer un peu la surface.

---

# Sources de validation — état des lieux (2026-12-12)

Objectif : comparer la surface en eau mesurée par satellite à des données indépendantes.

## Données officielles marocaines

| Source | Contenu | Barrages DamWatch couverts | Exploitable |
|---|---|---|---|
| data.gov.ma — « Situation journalière des principaux grands barrages » | **N'existe pas en open data** : la page est une *demande* de citoyens, sans jeu de données | — | Non |
| data.gov.ma — ABH Tensift, `situation-journaliere-des-barrages-dans-le-bassin-du-tensift` | Réserve (Mm³) et taux de remplissage **journaliers**, 5 barrages (Yacoub El Mansour, Lalla Takerkoust, Sd M. Ben Slimane El Jazouli, Abou El Abbas Sebti, Moulay Abderrahmane), fichiers mensuels depuis août 2026 | Aucun des 10 | Oui, mais sur une période courte : possibilité d'ajouter Lalla Takerkoust / Yacoub El Mansour comme barrages de validation |
| data.gov.ma — ABH Souss-Massa, barrage Youssef Ben Tachfine | Pluie journalière 1967-2025 (pas de niveau ni de volume) | Youssef Ben Tachfine | Comme variable explicative (pluie → remplissage), pas comme vérité terrain |
| Plateforme « Maa dialna » (ministère de l'Équipement et de l'Eau) | Taux de remplissage quotidiens par barrage, repris par la presse | Tous | À étudier : pas d'API documentée trouvée |
| Presse (Le Matin, Le360, SNRTnews, Hespress) | Taux ponctuels par barrage à certaines dates | Plusieurs | Collecte manuelle d'une dizaine de points de contrôle possible |

## Données satellitaires indépendantes (altimétrie radar = niveau d'eau, pas de surface)

| Source | Contenu | Accès |
|---|---|---|
| DAHITI (TU Munich) | Séries de niveau d'eau par altimétrie pour de grands lacs et retenues | API gratuite, **inscription requise** |
| Hydroweb (Theia / CNES) | Niveaux d'eau des lacs et réservoirs | **Compte requis** |

Le niveau et la surface sont liés par la courbe hauteur–surface du barrage : une corrélation forte entre les deux
séries valide la mesure de surface sans dépendre d'un taux de remplissage officiel.

## Vérité terrain pour la segmentation (semaine 3)

- **Sen1Floods11** : masques d'eau Sentinel-2 annotés à la main (446 tuiles 512×512, licence CC BY 4.0),
  accessibles publiquement sur Google Cloud Storage → évaluation indépendante de l'Otsu et du U-Net.
- Jeu marocain : une vingtaine de tuiles des 10 retenues, labels Otsu corrigés et vérifiés visuellement.
