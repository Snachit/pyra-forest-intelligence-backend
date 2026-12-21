# PYRA : l'analyse exploratoire (EDA) en R, expliquée simplement

*Ce document explique toute l'analyse faite en R : ce que fait chaque script, chaque fonction utilisée, les résultats obtenus et ce qu'ils veulent dire. Il est écrit pour quelqu'un qui débute en R et en statistiques.*

**Temps de lecture : environ 1 h.** Pour l'essentiel, lisez les sections **1**, **4.7**, **5.2**, **6.3** et **8**.

---

## Sommaire

1. À quoi sert une analyse exploratoire ?
2. Où sont les fichiers R
3. Les bases de R à connaître pour lire le code
4. Analyse univariée (une variable à la fois)
   - 4.1 Importer et inspecter les données
   - 4.2 Statistiques descriptives
   - 4.3 Les variables qualitatives (catégories)
   - 4.4 La forme des distributions (asymétrie)
   - 4.5 Étudier un groupe particulier
   - 4.6 Les valeurs manquantes
   - 4.7 Les valeurs aberrantes et la transformation logarithmique
   - 4.8 Les graphiques
5. Analyse bivariée (deux variables à la fois)
   - 5.1 Numérique × numérique : la corrélation de Spearman
   - 5.2 La météo face à la surface brûlée
   - 5.3 Numérique × qualitative : les boîtes à moustaches
   - 5.4 Qualitative × qualitative : les tableaux de contingence
6. Analyse multivariée (plusieurs variables ensemble)
   - 6.1 Le choix des variables
   - 6.2 La matrice de corrélation
   - 6.3 La multicolinéarité : VIF et `alias()`
   - 6.4 Le notebook complet : ce qui a été vérifié et ajouté
7. Ce que l'EDA a changé pour le modèle
8. Les pièges d'interprétation (à connaître pour la soutenance)
9. Questions probables du jury sur l'EDA, avec réponses
10. Mémo des fonctions R utilisées

---

## 1. À quoi sert une analyse exploratoire ?

L'**analyse exploratoire des données** (EDA, *Exploratory Data Analysis*) consiste à **regarder les données avant de construire un modèle**. C'est comme inspecter une voiture d'occasion avant de l'acheter : on vérifie l'état, on repère les défauts, on comprend ce qu'on a entre les mains.

Elle répond à quatre questions :
1. **Qu'y a-t-il dans le fichier ?** Combien de lignes, de colonnes, de quels types ?
2. **Les données sont-elles propres ?** Valeurs manquantes, doublons, valeurs impossibles ?
3. **Comment chaque variable est-elle répartie ?** Valeurs typiques, valeurs extrêmes, forme ?
4. **Quelles variables sont liées entre elles**, et en particulier à la **cible** (`burn_area_hectares`, la surface brûlée) ?

On l'a faite en **trois niveaux** :

| Niveau | Question | Exemple |
|---|---|---|
| **Univarié** | comment une variable est-elle répartie ? | « la plupart des feux sont petits, quelques-uns sont gigantesques » |
| **Bivarié** | deux variables sont-elles liées ? | « le vent est-il lié à la surface brûlée ? » |
| **Multivarié** | plusieurs variables se répètent-elles entre elles ? | « `month` et `day_of_year` disent-ils la même chose ? » |

---

## 2. Où sont les fichiers R

Le dossier `EDA/` du projet (à côté du backend) contient :

```
EDA/
├── univariate analysis/
│   ├── scripts/
│   │   ├── 01_import_and_inspect.R      importer, inspecter, statistiques descriptives
│   │   ├── 02_distribution_analysis.R   catégories, forme des distributions
│   │   ├── 03_missing_values.R          valeurs manquantes
│   │   ├── 04_outlier_analysis.R        valeurs aberrantes, transformation log
│   │   ├── 04_outlier_notes.md          notes explicatives sur les valeurs aberrantes
│   │   └── 05_visualization.R           tous les graphiques univariés
│   ├── PYRA_analysis.Rmd / .html / .pdf rapport univarié
│   └── results/                         tableaux, graphiques, données nettoyées
├── Bivariate analysis/
│   ├── 02_bivariate_analysis.R          le script bivarié
│   ├── Wildfire_Bivariate_Analysis_FR.Rmd / .html / .pdf   rapport bivarié en français
│   └── outputs/bivariate/               corrélations, graphiques, tableaux
└── Multivariate analysis/
    └── .Rhistory                        l'historique des commandes multivariées
```

Le code multivarié n'existait que dans l'historique de RStudio (`.Rhistory`). Il a été **reconstitué** dans `eda/r/03_multivariate_analysis.R` (dossier du backend), en gardant la dernière version de chaque bloc, sans changer aucun résultat.

**Un fichier `.Rmd` (R Markdown)** mélange du texte et du code R. Quand on clique sur *Knit* dans RStudio, le code s'exécute et produit un rapport HTML ou PDF avec les résultats et les graphiques.

---

## 3. Les bases de R à connaître pour lire le code

| Notion | Explication | Exemple |
|---|---|---|
| `<-` | affectation : « mettre dans » | `x <- 5` |
| **vecteur** | une liste de valeurs du même type | `c("season", "country")` |
| `c()` | crée un vecteur en combinant des valeurs | `c(1, 2, 3)` |
| **data.frame** | un tableau : lignes = observations, colonnes = variables | `wildfire_data` |
| `df$col` | une colonne d'un tableau | `wildfire_data$burn_area_hectares` |
| `df[, c("a","b")]` | sélectionner des colonnes | `donnees[, predictors]` |
| `df[condition, ]` | sélectionner des lignes | `wildfire_data[wildfire_data$severity == "Extreme", ]` |
| **facteur** (`factor`) | une variable qualitative avec des catégories connues | `as.factor(season)` |
| `function(x) ...` | une petite fonction écrite sur place | `function(x) sum(is.na(x))` |
| `sapply()` | applique une fonction à **chaque colonne** et renvoie un vecteur | `sapply(df, is.numeric)` |
| `lapply()` | pareil, mais renvoie une liste | `lapply(df[vars], as.factor)` |
| `do.call(rbind, liste)` | empile une liste de petits tableaux en un seul | résumé de plusieurs variables |
| `for (v in vars) { ... }` | une boucle sur chaque variable | graphiques en série |

**Les bibliothèques (packages) utilisées :**
- **R de base** (sans package) : la partie univariée (`hist`, `boxplot`, `qqnorm`, `barplot`…) ;
- **ggplot2** : les graphiques de la partie bivariée ;
- **dplyr** et **tidyr** : la manipulation de tableaux ;
- **car** : le calcul du VIF (partie multivariée).

---

## 4. Analyse univariée (une variable à la fois)

### 4.1 Importer et inspecter les données (`01_import_and_inspect.R`)

**Ce que fait le script :** il lit la documentation fournie avec les données (`Dataset_infos.md`), affiche les 5 premières lignes, puis charge tout le fichier et le décrit.

| Fonction | Ce qu'elle fait | Résultat |
|---|---|---|
| `readLines()` | lit un fichier texte ligne par ligne | affiche la description du jeu de données |
| `read.csv(..., nrows = 5)` | lit seulement 5 lignes, pour un aperçu rapide | |
| `read.csv(..., stringsAsFactors = FALSE)` | lit tout le fichier ; le texte reste du texte | `wildfire_data` |
| `dim()` | nombre de lignes et de colonnes | **9 277 × 39** |
| `nrow()` / `ncol()` | nombre d'observations / de variables | 9 277 / 39 |
| `names()` | le nom des colonnes | les 39 noms |
| `str()` | la structure : type de chaque colonne et exemples de valeurs | |
| `head()` | les 6 premières lignes | |
| `summary()` | un résumé de chaque colonne : min, quartiles, médiane, moyenne, max | |

**Résultat :** 9 277 feux (une ligne = un feu) décrits par 39 variables.

### 4.2 Statistiques descriptives

Le script calcule, pour **chaque variable numérique**, les mesures suivantes :

| Mesure | Fonction R | Sens simple |
|---|---|---|
| Moyenne | `mean()` | la somme divisée par le nombre de valeurs |
| Médiane | `median()` | la valeur du milieu : 50 % en dessous, 50 % au-dessus |
| Écart-type | `sd()` | de combien les valeurs s'écartent de la moyenne en général |
| Variance | `var()` | l'écart-type au carré |
| Minimum / maximum | `min()` / `max()` | la plus petite / la plus grande valeur |
| Quartiles Q1 / Q3 | `quantile(x, 0.25)` / `quantile(x, 0.75)` | 25 % / 75 % des valeurs sont en dessous |
| Écart interquartile | `IQR()` | Q3 − Q1 : la largeur des 50 % du milieu |
| Asymétrie (*skewness*) | formule écrite à la main | voir section 4.4 |

`sapply()` applique chaque fonction à toutes les colonnes numériques d'un coup ; `round(..., 2)` arrondit ; `write.csv()` enregistre le tableau dans `results/tables/descriptive_statistics.csv`.

**Les résultats importants :**

| Variable | Min | Médiane | Moyenne | Max |
|---|---:|---:|---:|---:|
| `burn_area_hectares` (cible) | 3,9 | **7 790** | **91 184** | **39 125 447** |
| `fire_radiative_power_mw` | 10 | 474 | 1 196 | 99 831 |
| `fire_duration_days` | 1 | 4 | 8,4 | 120 |
| `air_temp_celsius` | 20 | 29,8 | 30,2 | 45 |
| `relative_humidity_pct` | 5 | 19,8 | 19,9 | 35 |
| `wind_speed_kmh` | 5 | 32,5 | 32,6 | 60 |
| `drought_index` | 0,2 | 0,6 | 0,6 | 1,0 |

**Comment lire ce tableau :**
- Pour la surface brûlée, la **moyenne (91 184 ha) est 12 fois plus grande que la médiane (7 790 ha)**. Cela veut dire que quelques feux gigantesques tirent la moyenne vers le haut. Pour décrire un feu « typique », la **médiane** est donc bien plus fiable.
- Pour la météo, moyenne ≈ médiane : la distribution est équilibrée. Mais les bornes sont suspectes, toutes des nombres ronds (humidité exactement entre 5 et 35 %, vent exactement entre 5 et 60 km/h). On y revient en section 8.

### 4.3 Les variables qualitatives (`02_distribution_analysis.R`)

Une **variable qualitative** contient des catégories (du texte), pas des nombres : saison, pays, végétation…

**Les étapes du script :**
1. **Repérer** les colonnes de texte : `sapply(wildfire_data, function(x) is.character(x) || is.factor(x))`.
2. **Compter** chaque catégorie : `table(x)` donne le nombre de feux par catégorie, et `sort(..., decreasing = TRUE)` les range du plus fréquent au moins fréquent.
3. **Trouver** la catégorie dominante (la première) et la plus rare (la dernière).
4. **Calculer les pourcentages** : `prop.table(table(x)) * 100`.
5. **Repérer les catégories rares** (moins de 5 % des feux).

**Résultats :**

| Variable | Nb de catégories | Dominante | Plus rare |
|---|---:|---|---|
| `season` | 4 | Summer : 4 340 (46,8 %) | Spring : 938 |
| `continent` | 7 | North America : 2 287 (24,7 %) | Europe/Asia : 203 |
| `country` | 25 | USA : 1 666 (18,0 %) | Zambia : 171 |
| `climate_zone` | 16 | Tropical : 2 461 (26,5 %) | Tropical Highland : 172 |
| `vegetation_type` | 31 | Savanna : 634 (6,8 %) | Dry Deciduous : 167 |
| `severity` | 4 | Moderate : 3 360 (36,2 %) | Low : 937 |
| `detection_confidence` | 3 | High : 6 013 (64,8 %) | Low : 651 |
| `wind_direction` | 8 | SE : 1 210 (13,0 %) | N : 1 103 |

**Catégories rares (< 5 %) :** 12 des 16 zones climatiques, `Europe/Asia` (2,2 %) et le satellite `Landsat 8/9` (4,0 %). Les catégories rares comptent car un modèle a peu d'exemples pour apprendre leur effet.

**Remarque :** les 8 directions du vent sont presque parfaitement équilibrées (entre 1 103 et 1 210 feux chacune). Dans la nature, les vents dominants rendent certaines directions bien plus fréquentes. C'est un premier signe que la météo est générée artificiellement.

### 4.4 La forme des distributions (asymétrie)

L'**asymétrie** (*skewness*) mesure si une distribution penche d'un côté. Le script la calcule avec la formule :

```r
calculate_skewness <- function(x) {
  mean((x - mean(x))^3) / sd(x)^3
}
```

**Explication :** on regarde l'écart de chaque valeur à la moyenne, **au cube**. Le cube garde le signe : les grandes valeurs à droite donnent un résultat positif, les petites valeurs à gauche un résultat négatif. On divise par l'écart-type au cube pour obtenir un nombre sans unité.

**La règle utilisée :**

| Valeur | Interprétation |
|---|---|
| \|asymétrie\| < 0,5 | symétrique |
| 0,5 à 1 | modérément asymétrique |
| ≥ 1 | fortement asymétrique |
| > 0 | longue queue à **droite** (quelques très grandes valeurs ; moyenne > médiane) |
| < 0 | longue queue à **gauche** |

Les variables 0/1 (`contained`, `human_caused`, `evacuation_orders`, `climate_anomaly_year`) sont exclues : ce sont des oui/non, leur « forme » n'a pas de sens. `setdiff()` les retire de la liste ; `ifelse()` attribue l'étiquette (symétrique, etc.).

**Résultats :**

| Variable | Asymétrie | Forme |
|---|---:|---|
| `burn_area_hectares` | **31,66** | extrêmement asymétrique à droite |
| `co2_emissions_tonnes` | 37,51 | extrêmement asymétrique |
| `people_evacuated` | 29,89 | extrêmement asymétrique |
| `fire_radiative_power_mw` | 13,80 | très asymétrique |
| `fire_duration_days` | 4,12 | fortement asymétrique |
| `air_temp_celsius` | 0,45 | symétrique |
| `relative_humidity_pct` | 0,02 | symétrique |
| `wind_speed_kmh` | −0,01 | symétrique |

**Conclusion :** la surface brûlée a une distribution **extrêmement déséquilibrée** : énormément de petits et moyens feux, et une poignée de feux géants.

### 4.5 Étudier un groupe particulier

Le script étudie deux groupes.

**1. La durée découpée en classes**, avec `cut()` (comme découper des âges en tranches) :

```r
cut(wildfire_data$fire_duration_days,
    breaks = c(0, 1, 7, 30, Inf),
    labels = c("1 day", "2-7 days", "8-30 days", "more than 30 days"))
```

| Durée | Nombre de feux | % |
|---|---:|---:|
| 1 jour | 2 397 | 25,8 % |
| 2 à 7 jours | 4 001 | 43,1 % |
| 8 à 30 jours | 2 399 | 25,9 % |
| plus de 30 jours | 480 | 5,2 % |

**2. Les feux « Extreme »**, comparés à l'ensemble :

| Groupe | Nb de feux | Surface médiane | Durée médiane | Température moyenne |
|---|---:|---:|---:|---:|
| Tous les feux | 9 277 | 7 790 ha | 4 jours | 30,16 °C |
| Feux « Extreme » | 2 332 | **89 197 ha** | **4 jours** | **30,34 °C** |

**Ce que ça révèle :** les feux extrêmes sont 11 fois plus grands, mais **ils ne durent pas plus longtemps** et **il ne fait pas plus chaud**. Dans la réalité, un feu immense dure en général plus longtemps et survient par forte chaleur. C'est un autre signe que les colonnes ont été générées indépendamment les unes des autres.

### 4.6 Les valeurs manquantes (`03_missing_values.R`)

Une **valeur manquante** est une case vide. En R, elle s'écrit `NA` (*Not Available*).

**Ce que fait le script, en 3 temps :**

1. **Chercher les vrais `NA`** : `is.na(x)` dit si chaque valeur manque ; `colSums(is.na(df))` les compte par colonne.
2. **Chercher les manques « cachés »** dans le texte :
   - les textes vides ou faits d'espaces : `trimws(x) == ""` (`trimws()` enlève les espaces au début et à la fin) ;
   - les faux remplissages comme `"unknown"`, `"n/a"`, `"null"`, `"none"`, `"?"` : `tolower(trimws(x)) %in% possible_placeholders` (`%in%` vérifie si une valeur appartient à une liste ; `tolower()` met en minuscules).
3. **Préparer le remplacement** (l'*imputation*), avec une règle claire :

| Type de variable | Remplacer par | Pourquoi |
|---|---|---|
| numérique symétrique (\|asymétrie\| < 0,5) | la **moyenne** | moyenne et médiane sont presque égales |
| numérique asymétrique | la **médiane** | la moyenne est tirée par les valeurs extrêmes |
| qualitative | le **mode** (la catégorie la plus fréquente) : `names(which.max(table(x)))` | on ne peut pas faire la moyenne d'un texte |

`na.rm = TRUE` dit aux fonctions d'**ignorer** les `NA` pendant le calcul.

**Résultat :** **0 valeur manquante, 0 texte vide, 0 faux remplissage.** Aucune valeur n'a dû être remplacée. Le code de remplacement est prêt si de nouvelles données ont des trous.

**À savoir dire :** « Un jeu de données réel avec 9 277 lignes et 39 colonnes, sans aucune case vide, c'est très rare. C'est un indice de plus que les données sont synthétiques. »

### 4.7 Les valeurs aberrantes et la transformation logarithmique (`04_outlier_analysis.R`)

C'est la partie **la plus importante** de l'analyse univariée, car elle a décidé de la façon de traiter la cible.

**Qu'est-ce qu'une valeur aberrante ?** Une valeur très éloignée des autres. Exemple : `10, 15, 20, 25, 30, 35, 40, 5000`. Le 5000 est suspect. **Attention : aberrant ne veut pas dire faux.** Un feu gigantesque peut être réel.

**La méthode IQR (écart interquartile)** :

```
IQR           = Q3 − Q1
limite basse  = Q1 − 1,5 × IQR
limite haute  = Q3 + 1,5 × IQR
```

Toute valeur hors de ces limites est signalée comme **valeur aberrante potentielle**. Le script le fait avec `quantile()`, `IQR()` et un comptage `sum(x < limite_basse | x > limite_haute)`. Il dessine aussi une boîte à moustaches par variable (`boxplot()`, avec `par(mfrow = c(2, 3))` pour mettre 6 graphiques sur une page).

**Résultats :**

| Variable | Valeurs aberrantes | % |
|---|---:|---:|
| `burn_area_hectares` | 1 272 | 13,7 % |
| `fire_radiative_power_mw` | 931 | 10,0 % |
| `fire_duration_days` | 837 | 9,0 % |
| `co2_emissions_tonnes` | 1 313 | 14,2 % |
| `people_evacuated` | 2 110 | 22,7 % |
| `structures_destroyed` | 1 616 | 17,4 % |

**Cas particulier :** pour `structures_destroyed`, Q1 = Q3 = 0 (82,6 % des feux ne détruisent aucun bâtiment), donc IQR = 0 et **toute valeur positive** est signalée. Cette variable se lit mieux comme « dégâts / pas de dégâts ».

Pour la météo, les valeurs aberrantes de température (54 valeurs entre 44,6 et 45 °C) correspondent à une canicule plausible, pas à une erreur.

**Deux techniques ont été comparées.**

**b. Supprimer les lignes aberrantes : testée et rejetée**

| Lignes avant | Supprimées | Après | Données perdues |
|---:|---:|---:|---:|
| 9 277 | 3 694 | 5 583 | **39,8 %** |

- Il ne resterait que **54** des 2 332 feux « Extreme ».
- Le plus grand feu passerait de 39 125 447 ha à 78 285 ha.
- On supprimerait justement **les cas que le modèle doit apprendre**.

**a. Transformer avec `log1p()` : choisie**

`log1p(x)` calcule `log(1 + x)`. Le logarithme **écrase les grandes valeurs** beaucoup plus que les petites : 10 → 2,4 ; 10 000 → 9,2 ; 10 000 000 → 16,1. On ajoute 1 car `log(0)` n'existe pas, alors que `log1p(0) = 0`.

| Variable | Asymétrie avant | après | Aberrantes avant | après |
|---|---:|---:|---:|---:|
| `burn_area_hectares` | 31,66 | **0,12** | 1 272 | **64** |
| `fire_radiative_power_mw` | 13,80 | 0,12 | 931 | 53 |
| `fire_duration_days` | 4,12 | 0,72 | 837 | 26 |
| `co2_emissions_tonnes` | 37,51 | 0,12 | 1 313 | 64 |
| `people_evacuated` | 29,89 | 1,42 | 2 110 | 352 |
| `structures_destroyed` | 17,57 | 3,23 | 1 616 | 1 616 |

**Décision :** on garde **les 9 277 feux** et on ajoute des versions `log_` des 12 variables asymétriques. Le fichier final est `results/data/wildfire_clean.csv`. Ce choix a été repris tel quel dans le pipeline Python : le modèle apprend sur `log(1 + surface)`.

**Le graphique Q-Q (quantile-quantile)** vérifie visuellement l'effet. On compare les valeurs réelles à ce qu'on attendrait d'une distribution normale (en cloche) : **si les points suivent la ligne rouge, la distribution est proche d'une cloche.**

![Q-Q plot de la surface brûlée avant et après log1p](figures_R/02_qqplot_avant_apres_log.png)

*À gauche, avant : les points s'envolent loin de la ligne (les feux géants). À droite, après `log1p` : les points suivent presque parfaitement la ligne.*

### 4.8 Les graphiques (`05_visualization.R`)

Ce script produit **tous les graphiques univariés** en R de base, enregistrés dans `results/plots/` avec `png()` … `dev.off()` (ouvrir un fichier image, dessiner, fermer).

| Graphique | Fonction | Pour quelles variables | Ce qu'il montre |
|---|---|---|---|
| Histogramme | `hist()` | numériques continues | la répartition des valeurs en barres |
| Boîte à moustaches | `boxplot()` | numériques | médiane, quartiles, valeurs aberrantes |
| Diagramme en barres | `barplot()` | numériques discrètes, catégories | combien de feux par valeur ou catégorie |
| Q-Q plot | `qqnorm()` + `qqline()` | numériques | proximité avec une distribution normale |
| Camembert | `pie()` | catégories avec ≤ 8 parts | la part de chaque catégorie |
| Pyramide | deux `barplot()` | sévérité des feux naturels vs humains | comparer deux groupes face à face |
| Nuage géographique | `plot(longitude, latitude)` | coordonnées | où sont les feux sur la carte |
| Feux par année | `barplot()` | `year` | l'évolution dans le temps |

**L'histogramme de la surface brûlée** montre parfaitement le problème : une seule barre visible, car presque tous les feux sont « petits » à côté du plus grand (39 millions d'ha).

![Histogramme de la surface brûlée](figures_R/01_histogramme_surface.png)

**La carte des feux** (latitude en fonction de la longitude) montre que les feux sont regroupés en **42 petits nuages** (un par région, d'environ ±5° autour de son centre), et non répartis sur l'ensemble des continents.

![Répartition géographique des feux](figures_R/03_carte_des_feux.png)

---

## 5. Analyse bivariée (deux variables à la fois)

Script : `Bivariate analysis/02_bivariate_analysis.R` (et sa version rapport en français `Wildfire_Bivariate_Analysis_FR.Rmd`).

**Préparation :**
- `library(ggplot2)`, `library(dplyr)`, `library(tidyr)` chargent les packages ;
- les variables qualitatives sont converties en **facteurs** avec `lapply(..., as.factor)`, pour que R les traite comme des catégories ;
- `dir.create(..., recursive = TRUE)` crée les dossiers de sortie : `numerical/`, `mixed/`, `categorical/`.

On étudie **trois types de relations** :

| Type | Méthode | Graphique |
|---|---|---|
| numérique × numérique | corrélation de Spearman | carte de chaleur, nuages de points |
| numérique × qualitative | comparaison des distributions par groupe | boîtes à moustaches |
| qualitative × qualitative | tableau de contingence | barres empilées |

### 5.1 Numérique × numérique : la corrélation de Spearman

**La corrélation** mesure si deux variables évoluent ensemble. Elle va de **−1 à +1** :

| Valeur | Sens |
|---|---|
| +1 | quand l'une monte, l'autre monte toujours |
| 0 | aucun lien |
| −1 | quand l'une monte, l'autre descend toujours |

**Pourquoi Spearman et pas Pearson ?**
- **Pearson** mesure un lien en **ligne droite** et est très sensible aux valeurs extrêmes. Un seul feu de 39 millions d'ha suffirait à tout fausser.
- **Spearman** remplace chaque valeur par son **rang** (1er, 2e, 3e…) avant de calculer. Il mesure un lien **monotone** (« plus l'un est grand, plus l'autre l'est aussi », même sans ligne droite) et résiste aux valeurs extrêmes.

**Le code :**

```r
correlation_matrix <- cor(numeric_data, method = "spearman",
                          use = "pairwise.complete.obs")
```

`cor()` calcule la corrélation de **chaque paire** de variables. La matrice est ensuite transformée pour ggplot2 (`as.data.frame(as.table(...))`) et dessinée en carte de chaleur avec `geom_tile()` et `scale_fill_gradient2(low = "blue", mid = "white", high = "red", midpoint = 0)` : rouge = positif, blanc = zéro, bleu = négatif.

![Matrice de corrélation de Spearman](figures_R/04_matrice_correlation.png)

**Corrélation de chaque variable avec la surface brûlée :**

| Variable | Spearman avec `burn_area_hectares` | Lecture |
|---|---:|---|
| `co2_emissions_tonnes` | **0,98** | presque parfait |
| `pm25_emissions_tonnes` | **0,97** | presque parfait |
| `fire_radiative_power_mw` | **0,66** | fort |
| `climate_anomaly_year` | 0,30 | modéré |
| `drought_index` | 0,16 | faible |
| `air_temp_celsius` | 0,007 | **aucun lien** |
| `relative_humidity_pct` | −0,001 | **aucun lien** |
| `wind_speed_kmh` | −0,004 | **aucun lien** |
| `enso_phase` | −0,013 | **aucun lien** |
| `fire_duration_days` | 0,002 | **aucun lien** |

**On voit trois blocs sur la carte de chaleur :**
1. **Un bloc rouge vif** : surface, émissions et puissance du feu. Ces variables sont toutes **des mesures du même feu, prises après coup**. Les émissions sont même *calculées* à partir de la surface (surface × facteur). Ce lien très fort n'est **pas une découverte** : c'est une conséquence mathématique.
2. **Un lien modéré** entre `drought_index` et `climate_anomaly_year` (0,53) : la sécheresse a été fabriquée pour suivre les « années exceptionnelles ».
3. **Tout le reste est blanc** : la météo n'est liée à rien, ni à la surface ni aux autres variables.

**Attention :** *corrélation ne veut pas dire causalité*. Et surtout, *une forte corrélation ne veut pas dire qu'on peut utiliser la variable pour prédire* : les émissions ne sont connues qu'**après** le feu.

### 5.2 La météo face à la surface brûlée

Le script dessine un **nuage de points** pour chaque variable météo (température, humidité, vent, sécheresse, ENSO) face à la surface brûlée :

```r
ggplot(wildfire_data, aes(x = variable, y = log10(burn_area_hectares + 1))) +
  geom_point(alpha = 0.35) +
  geom_smooth(method = "loess")
```

- `log10(surface + 1)` : on met la surface en échelle logarithmique pour que les feux géants n'écrasent pas le graphique.
- `alpha = 0.35` : des points semi-transparents, pour voir où ils s'accumulent.
- `geom_smooth(method = "loess")` : une **courbe de tendance** souple qui suit la moyenne locale des points. Si elle monte, il y a un lien ; si elle est plate, il n'y en a pas.

![Vitesse du vent face à la surface brûlée](figures_R/05_vent_vs_surface.png)

**Résultat :** la courbe bleue est **parfaitement plate**. Avec un vent de 5 km/h ou de 60 km/h, les feux ont la même taille. Il en va de même pour la température et l'humidité.

**Pourquoi c'est important :** dans la réalité, un vent fort et sec fait grandir les feux beaucoup plus vite. Ici, **aucun lien** : c'est l'une des preuves les plus fortes que **la météo a été générée au hasard**. C'est aussi pour cela que l'ajouter au modèle n'a rien apporté.

### 5.3 Numérique × qualitative : les boîtes à moustaches

**Comment lire une boîte à moustaches :**
- le **trait au milieu** de la boîte = la médiane ;
- la **boîte** = les 50 % de feux du milieu (de Q1 à Q3) ;
- les **moustaches** = l'étendue des valeurs « normales » ;
- les **points isolés** = les valeurs aberrantes.

Le script compare la surface brûlée (en log10) selon la **saison**, la **région**, la **végétation** et la **sévérité** (`geom_boxplot()`).

![Surface brûlée selon le type de végétation](figures_R/06_surface_par_vegetation.png)

**Résultats (surface médiane) :**

| Variable | Plus faible | Plus élevée | Lecture |
|---|---|---|---|
| Végétation | Grassland/Fynbos : 3 435 ha | **Eucalyptus Forest : 26 943 ha** | un vrai écart, mais les boîtes se chevauchent beaucoup |
| Continent | Africa : 4 459 ha | Oceania : 17 597 ha | |
| Région | KwaZulu-Natal : 3 435 ha | New South Wales : 31 013 ha | |
| Saison | Spring : 6 608 ha | Summer : 9 252 ha | petit écart, **et les saisons sont fausses** (voir section 8) |
| Sévérité | Low : 366 ha | Extreme : 89 197 ha | **piège** : la sévérité est calculée à partir de la surface |

**Lecture :** les boîtes de végétation sont toutes **à peu près à la même hauteur** et se chevauchent énormément. L'eucalyptus brûle un peu plus en moyenne, mais à l'intérieur d'un même type de végétation, les feux vont de quelques dizaines d'hectares à des millions. **Le paysage n'explique qu'une petite partie de la taille d'un feu.** C'est exactement ce que le modèle a confirmé plus tard (il explique 4,7 % de la variation).

![Surface brûlée selon la sévérité](figures_R/07_surface_par_severite.png)

**Le graphique par sévérité est un piège.** Les boîtes sont parfaitement rangées, presque sans chevauchement : on dirait une découverte. En réalité, la sévérité a été **calculée** à partir de la surface (Low < 1 000 ha, Moderate < 10 000 ha, High < 50 000 ha, Extreme au-delà ou avec une forte puissance). Le graphique montre une règle, pas une relation naturelle.

### 5.4 Qualitative × qualitative : les tableaux de contingence

Un **tableau de contingence** croise deux variables qualitatives et compte les feux dans chaque case.

```r
table_saison_severite <- table(donnees$season, donnees$severity)          # les effectifs
round(prop.table(table_saison_severite, margin = 1), 3)                   # les proportions par ligne
```

- `table(a, b)` : combien de feux pour chaque couple (saison, sévérité) ;
- `prop.table(..., margin = 1)` : transforme les effectifs en **proportions par ligne** (chaque saison fait 100 %), pour comparer des groupes de tailles différentes ;
- le graphique `geom_bar(position = "fill")` empile les proportions pour que chaque barre fasse 100 %.

Trois croisements ont été étudiés : **saison × sévérité**, **végétation × sévérité**, **région × sévérité**.

**Exemple, saison × sévérité (proportions par saison) :**

| Saison | Low | Moderate | High | Extreme |
|---|---:|---:|---:|---:|
| Spring | 12,5 % | 37,1 % | 30,2 % | 20,3 % |
| Summer | 8,6 % | 34,0 % | 28,7 % | **28,6 %** |
| Autumn | 10,5 % | 38,9 % | 28,3 % | 22,3 % |
| Winter | 12,8 % | 36,9 % | 27,0 % | 23,2 % |

**Lecture :** l'été a un peu plus de feux extrêmes (28,6 % contre 20 à 23 %). Mais attention :
- la sévérité est une version découpée de la surface, donc ce tableau dit en fait « l'été a un peu plus de grands feux » ;
- les étiquettes de saison sont fausses pour 1 775 feux de l'hémisphère sud.

---

## 6. Analyse multivariée (plusieurs variables ensemble)

Script : `eda/r/03_multivariate_analysis.R` (reconstitué depuis `.Rhistory`).

### 6.1 Le choix des variables

On a sélectionné la cible et **17 variables explicatives candidates** :

```r
predictors <- c("latitude", "longitude", "region_name", "continent", "climate_zone",
                "enso_phase", "climate_anomaly_year", "air_temp_celsius",
                "relative_humidity_pct", "wind_speed_kmh", "wind_direction",
                "vegetation_type", "year", "month", "day_of_year", "season", "human_caused")
```

Les variables qui décrivent le feu après coup (émissions, durée, évacuations…) ont été **volontairement laissées de côté**.

**Vérifications :** `dim()`, `str()`, `summary()`, `colSums(is.na())` (0 manquant) et `sapply(ml_data, function(x) length(unique(x)))` (le nombre de valeurs différentes par variable).

**La cible** est redessinée en histogramme normal puis en `log10(surface + 1)`, ce qui confirme la transformation logarithmique.

### 6.2 La matrice de corrélation

```r
matrice_cor <- cor(donnees_numeriques, method = "spearman")
round(matrice_cor, 2)
```

**Résultat principal :** `month` et `day_of_year` ont une corrélation de **0,99**. C'est logique : le mois se déduit du jour de l'année (le jour 220 tombe toujours en août). Les deux disent la même chose, il faut donc **n'en garder qu'une**.

### 6.3 La multicolinéarité : VIF et `alias()`

**La multicolinéarité**, c'est quand des variables explicatives **se répètent entre elles**. Pour un modèle linéaire, c'est un problème : si deux variables disent la même chose, le modèle ne sait pas à laquelle attribuer l'effet, et ses coefficients deviennent instables ou impossibles à calculer.

**Le VIF (*Variance Inflation Factor*, facteur d'inflation de la variance)** mesure cela pour chaque variable :
1. on essaie de prédire cette variable à partir de **toutes les autres** ;
2. on obtient un R² (la part expliquée par les autres) ;
3. **VIF = 1 / (1 − R²)**.

| VIF | Interprétation |
|---|---|
| 1 | la variable est indépendante des autres |
| 5 | à surveiller |
| > 10 | forte multicolinéarité : la variable est presque une copie des autres |

**Étape 1 : un modèle avec toutes les variables**

```r
library(car)
modele_vif <- lm(burn_area_hectares ~ ..., data = ml_data)    # lm() = régression linéaire
car::vif(modele_vif)                                           # ÉCHOUE
```

`car::vif()` **échoue** : R indique que certains coefficients ne peuvent pas être estimés (*aliased coefficients*).

**Étape 2 : comprendre pourquoi avec `alias()`**

```r
alias(modele_vif)$Complete
```

`alias()` liste les **dépendances linéaires exactes**, c'est-à-dire les variables qu'on peut reconstruire **exactement** à partir des autres. Résultat : **chaque région appartient à un seul continent, une seule zone climatique et un seul type de végétation.** Si on connaît la région, on connaît déjà le continent : la colonne « continent » n'apporte aucune information nouvelle, et le modèle ne peut pas séparer leurs effets.

**Étape 3 : retirer `continent` et recommencer**

```r
variables_vif_corrigees <- setdiff(variables_vif, "continent")
alias(modele_vif_corrige)$Complete     # region_name et climate_zone restent liés
```

Même sans le continent, **la zone climatique ET le type de végétation restent des copies exactes de la région**. Les catégories géographiques sont **imbriquées** comme des poupées russes : la région contient le pays, le continent, le climat et la végétation. Il n'existe que 37 paysages différents pour 42 régions. Et même en retirant la région, 15 types de végétation se déduisent encore exactement du couple continent + climat.

**Étape 4 : le VIF des variables numériques seules**

| Variable | VIF |
|---|---:|
| longitude | 1,01 |
| enso_phase | 1,00 |
| climate_anomaly_year | 1,07 |
| air_temp_celsius | 1,01 |
| relative_humidity_pct | 1,00 |
| wind_speed_kmh | 1,00 |
| year | 1,06 |
| month | 1,01 |

Tous les VIF sont proches de 1 : **pas de multicolinéarité entre ces variables numériques**. Deux précisions apportées lors de la relecture :
- `latitude` a servi de variable à prédire dans ce calcul (`lm(latitude ~ .)`), elle n'a donc pas de VIF dans le tableau ;
- `day_of_year` n'était pas dans la liste. Avec `month` **et** `day_of_year` ensemble, les deux VIF montent à **environ 103** : c'est le doublon trouvé en 6.2.

**Attention :** un VIF de 1 dit seulement qu'une variable ne copie pas les autres. Il ne dit **pas** qu'elle est utile pour prédire, ni qu'elle est disponible avant le feu. La météo a un VIF de 1 et n'apporte pourtant rien.

### 6.4 Le notebook complet : ce qui a été vérifié et ajouté

La première version s'arrêtait après le VIF numérique. Le **R Notebook** `Wildfire_Multivariate_Analysis_FR.Rmd` (dossier `EDA/Multivariate analysis/`, rendu en `.nb.html`) refait toute l'analyse et la complète :

| Ajout | Résultat |
|---|---|
| **Un VIF complet qui fonctionne** (une seule variable géographique qualitative : le continent) | longitude GVIF = 44 : elle est redondante avec le continent ; météo, ENSO, année, vent, cause humaine ≈ 1 |
| **Le V de Cramér** (lien entre deux variables qualitatives, de 0 à 1) | la région détermine pays, continent, climat et végétation (V = 1,00) ; continent ↔ végétation 0,98 ; direction du vent et cause humaine ≈ 0 avec tout |
| **L'ACP** (analyse en composantes principales) sur 8 variables numériques | variance répartie presque également (17,9 % ; 14,4 % ; 13,1 %…) : aucune réduction possible, les variables sont presque indépendantes |

**Ce que l'ACP révèle de plus :** dans l'étude de Zaidi (Algérie, 2023), 6 axes gardaient 96,65 % de la variance de 10 variables météo, car de vraies mesures météo sont liées entre elles. Ici, rien n'est lié : c'est un signe de plus que les données sont synthétiques.

---

## 7. Ce que l'EDA a changé pour le modèle

Chaque décision du pipeline Python vient d'un résultat de l'EDA :

| Résultat de l'EDA | Décision dans le modèle |
|---|---|
| Surface extrêmement asymétrique (31,66 → 0,12 avec `log1p`) | le modèle apprend sur `log(1 + surface)` |
| Supprimer les valeurs aberrantes coûterait 40 % des données | on garde tous les feux ; résultats donnés avec et sans les feux de plus d'un million d'ha |
| Émissions et puissance très corrélées à la surface, mais connues après le feu | **exclues** (fuite de données) |
| Sévérité calculée à partir de la surface | **exclue** |
| Météo sans aucun lien avec la surface, valeurs uniformes | exclue du modèle principal ; testée à part : aucun gain |
| `month` ≈ `day_of_year` (0,99, VIF ≈ 103) | une seule variable : le jour de l'année, transformé en sinus et cosinus |
| Saisons fausses dans l'hémisphère sud | `season` non utilisée ; remplacée par un indicateur d'hémisphère |
| Région ⊂ climat ⊂ continent (`alias()`) | régression **Ridge** (linéaire pénalisée) au lieu d'une régression linéaire simple |
| 0 valeur manquante, 0 doublon | pas d'imputation nécessaire |
| La végétation et le continent ne déplacent que légèrement la médiane | s'attendre à un modèle faible : confirmé (R² = 0,047) |

---

## 8. Les pièges d'interprétation (à connaître pour la soutenance)

**1. « La surface dépend de la sévérité. »** Faux : la sévérité est *calculée* à partir de la surface. Le graphique par sévérité montre une règle, pas une découverte.

**2. « Les émissions prédisent très bien la surface (ρ = 0,98). »** C'est vrai mathématiquement, mais inutile : les émissions sont calculées à partir de la surface et ne sont connues qu'après le feu. C'est l'exemple type de la **fuite de données**.

**3. « Les feux sont plus grands en été. »** À nuancer : la variable `season` est fausse pour **1 775 feux de l'hémisphère sud**. Le printemps et l'automne n'y ont pas été inversés (contrairement à l'été et l'hiver), donc les étiquettes ne correspondent pas aux vraies saisons locales.

**4. « Corrélation forte = bonne variable pour le modèle. »** Non. Une variable doit d'abord être **disponible au moment de prédire** (avant le feu), puis avoir un sens scientifique, puis améliorer les prédictions sur des données nouvelles.

**5. « VIF faible = variable utile. »** Non. Le VIF mesure seulement si une variable copie les autres.

**6. Les données sont très probablement synthétiques.** L'EDA en a révélé plusieurs signes :
- 0 valeur manquante sur 361 803 cases ;
- une météo uniforme entre des bornes rondes, sans lien avec rien ;
- 8 directions de vent presque parfaitement équilibrées ;
- des feux extrêmes qui ne durent pas plus longtemps et ne surviennent pas par plus forte chaleur ;
- des feux regroupés en 42 nuages réguliers sur la carte, un par région ;
- un feu plus grand que l'État de Washington.

**7. Ce que les rapports R pourraient améliorer.** Les interprétations des rapports `.Rmd` restent générales (« ce graphique permet de comparer… »). À l'oral, donnez les **chiffres concrets** de ce document : médianes, corrélations, pourcentages.

---

## 9. Questions probables du jury sur l'EDA, avec réponses

1. **Pourquoi avoir transformé la cible avec un logarithme ?** Parce qu'elle est extrêmement asymétrique (31,66). Le logarithme ramène l'asymétrie à 0,12 sans perdre aucune observation, alors que supprimer les valeurs aberrantes aurait coûté 40 % des données et tous les grands feux.
2. **Pourquoi `log1p` et pas `log` ?** `log(0)` n'existe pas ; `log1p(x) = log(1 + x)` fonctionne même pour 0.
3. **Pourquoi Spearman et pas Pearson ?** Spearman travaille sur les rangs : il résiste aux valeurs extrêmes et détecte les liens non linéaires. Avec un feu de 39 millions d'ha, Pearson serait faussé.
4. **Qu'est-ce que la méthode IQR ?** Une valeur est suspecte si elle est sous Q1 − 1,5 × IQR ou au-dessus de Q3 + 1,5 × IQR. Suspecte ne veut pas dire fausse.
5. **Pourquoi ne pas avoir supprimé les valeurs aberrantes ?** Ce sont de vrais grands feux, exactement ce qu'on veut comprendre. Les supprimer ferait passer le plus grand feu de 39 millions à 78 000 ha.
6. **Qu'est-ce que le VIF ?** VIF = 1 / (1 − R²), où R² mesure à quel point une variable est prédite par les autres. Au-delà de 10, la variable est presque une copie des autres.
7. **Que vous a appris `alias()` ?** Que région, zone climatique et continent sont imbriqués : connaître la région suffit à connaître les deux autres. Une régression linéaire classique ne peut pas séparer leurs effets, d'où le choix de Ridge.
8. **La météo influence-t-elle la surface brûlée ?** Pas dans ce fichier : corrélations proches de 0 et courbes de tendance plates. C'est contraire à la réalité et c'est un signe que les données sont générées.
9. **Comment avez-vous traité les valeurs manquantes ?** On a cherché les `NA`, les textes vides et les faux remplissages (« unknown », « n/a »…) : il n'y en avait aucun. Une règle de remplacement (moyenne, médiane ou mode selon le type) était prête.
10. **Quelle est la différence entre corrélation et causalité ?** Deux variables peuvent évoluer ensemble sans que l'une cause l'autre. Ici, les émissions sont corrélées à 0,98 avec la surface parce qu'elles en sont *calculées*, pas parce qu'elles la causent.

---

## 10. Mémo des fonctions R utilisées

| Fonction | Package | Ce qu'elle fait |
|---|---|---|
| `read.csv()` | base | lit un fichier CSV dans un tableau |
| `readLines()` | base | lit un fichier texte ligne par ligne |
| `dim()`, `nrow()`, `ncol()` | base | dimensions du tableau |
| `names()` | base | noms des colonnes |
| `str()` | base | structure et types des colonnes |
| `head()` | base | premières lignes |
| `summary()` | base | résumé statistique de chaque colonne |
| `mean()`, `median()` | base | moyenne, médiane |
| `sd()`, `var()` | base | écart-type, variance |
| `min()`, `max()` | base | minimum, maximum |
| `quantile()` | base | quartiles et percentiles |
| `IQR()` | base | écart interquartile (Q3 − Q1) |
| `is.na()` | base | la valeur est-elle manquante ? |
| `colSums()` | base | somme par colonne |
| `is.numeric()`, `is.character()` | base | quel est le type d'une colonne ? |
| `sapply()`, `lapply()` | base | appliquer une fonction à chaque colonne |
| `table()` | base | compter chaque catégorie / croiser deux variables |
| `prop.table()` | base | transformer des effectifs en proportions |
| `sort()` | base | trier |
| `cut()` | base | découper une variable numérique en classes |
| `ifelse()` | base | « si … alors … sinon … » sur tout un vecteur |
| `setdiff()` | base | les éléments d'une liste absents d'une autre |
| `trimws()`, `tolower()` | base | enlever les espaces, mettre en minuscules |
| `%in%` | base | la valeur appartient-elle à une liste ? |
| `which.max()` | base | la position de la valeur maximale (pour le mode) |
| `log1p()`, `log10()` | base | log(1 + x), logarithme en base 10 |
| `round()` | base | arrondir |
| `do.call(rbind, ...)` | base | empiler des tableaux |
| `write.csv()` | base | enregistrer un tableau en CSV |
| `dir.create()` | base | créer un dossier |
| `as.factor()` | base | transformer en variable qualitative |
| `cor()` | stats | matrice de corrélation (Pearson ou Spearman) |
| `lm()` | stats | régression linéaire |
| `alias()` | stats | trouver les dépendances linéaires exactes |
| `vif()` | car | facteur d'inflation de la variance |
| `hist()`, `boxplot()`, `barplot()`, `pie()` | graphics | histogramme, boîte à moustaches, barres, camembert |
| `qqnorm()`, `qqline()` | stats | graphique Q-Q et sa ligne de référence |
| `png()`, `dev.off()` | grDevices | ouvrir / fermer un fichier image |
| `par(mfrow = c(2, 3))` | graphics | plusieurs graphiques sur une page |
| `ggplot()`, `aes()` | ggplot2 | créer un graphique, définir les axes |
| `geom_point()`, `geom_smooth()` | ggplot2 | nuage de points, courbe de tendance |
| `geom_boxplot()`, `geom_bar()`, `geom_tile()` | ggplot2 | boîtes, barres, carte de chaleur |
| `scale_fill_gradient2()` | ggplot2 | dégradé de couleurs bleu-blanc-rouge |
| `ggsave()` | ggplot2 | enregistrer un graphique ggplot2 |

---

*Voir aussi `guide_equipe_fr.md` (dans ce même dossier) pour la suite du projet : le choix des variables, le modèle, les résultats, l'API et le dashboard.*
