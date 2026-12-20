# PYRA — Forest Intelligence : guide de l'équipe

*Ce document explique tout ce qui a été fait dans le projet, pour que chaque membre de l'équipe puisse le comprendre, en parler et répondre au jury le jour de la soutenance (mercredi 23 décembre 2026).*

**Temps de lecture : environ 1 h 30.** Si vous n'avez que 20 minutes, lisez les sections **1**, **5**, **10** et **17**.

---

## Sommaire

1. Le projet en une page
2. Vocabulaire du machine learning (expliqué simplement)
3. Les données
4. L'analyse exploratoire (EDA) en R
5. La fuite de données et le choix des 6 variables
6. Le nettoyage des données
7. Le découpage dans le temps
8. Les métriques : comment on mesure l'erreur
9. Les modèles et le choix du meilleur
10. Les résultats (à connaître par cœur)
11. Les expériences « et si on trichait ? »
12. Surapprentissage et sous-apprentissage
13. La matrice de confusion
14. L'API (backend FastAPI)
15. Le dashboard (frontend)
16. Docker, tests et reproductibilité
17. Les pièges à éviter à l'oral
18. Les questions probables du jury, avec réponses
19. Proposition de répartition de la présentation
20. Comment lancer la démo
21. Où trouver quoi
22. Glossaire français – anglais

---

## 1. Le projet en une page

**La question.** *« Si un feu de forêt démarre à cet endroit, à cette date, combien d'hectares va-t-il brûler en général ? »*

**Le type de problème.** C'est une **régression** : la réponse est un nombre (des hectares), pas une catégorie.

**Les données.** Un fichier CSV de **9 277 feux** (2001–2026, 42 régions, 25 pays, 39 colonnes). Chaque ligne = un feu qui a eu lieu, avec la surface qu'il a réellement brûlée (`burn_area_hectares`, la **cible**).

**La règle d'or.** On veut prédire **avant** que le feu démarre. Le modèle n'a donc le droit d'utiliser **que des informations connues avant l'allumage**. La plupart des colonnes décrivent le feu *après* (durée, émissions, évacuations…) : les utiliser serait **tricher**. Il reste **6 variables** : jour de l'année, latitude, longitude, continent, zone climatique, type de végétation.

**Ce qui a été construit :**

| Partie | Contenu |
|---|---|
| Audit des données | rôle de chaque colonne, problèmes détectés, origine du fichier |
| EDA | analyse univariée, bivariée et multivariée en R, complétée en Python |
| Pipeline ML (Python) | préparation, 3 modèles comparés (Ridge, Random Forest, XGBoost), choix honnête |
| Évaluation | entraînement sur le passé, test sur le futur, comparaison à une référence simple, test statistique |
| Expériences | ce que donneraient les mauvais choix (triche, découpage aléatoire) |
| API (FastAPI) | un service web qui renvoie une estimation, une fourchette d'incertitude et des avertissements |
| Dashboard (Next.js) | interface : vue d'ensemble, saisons, audit, estimateur sur un globe 3D, fiche du modèle |
| Docker | tout se lance avec une commande, sur PC Intel/AMD et sur Mac Apple Silicon |

**Le résultat.** Le meilleur modèle honnête (**Ridge**) explique **4,7 %** de la variation de la surface brûlée sur les années de test (2023–2026). C'est faible, mais **statistiquement significatif**. Avec les colonnes « tricheuses », le même pipeline afficherait **R² = 0,99**, ce qui paraît parfait mais ne sert à rien en réalité.

**Le message à retenir.** Le jeu de données est très probablement **synthétique** (généré artificiellement). La valeur de PYRA, c'est la **méthode** : pas de fuite de données, test sur le futur, incertitude honnête, code propre et testé. Ce n'est **pas** un outil réel de prévision des incendies.

---

## 2. Vocabulaire du machine learning (expliqué simplement)

| Terme | Explication simple | Dans PYRA |
|---|---|---|
| **Variable / feature** | une information donnée au modèle | latitude, végétation… |
| **Cible / target** | ce qu'on veut prédire | `burn_area_hectares` |
| **Modèle** | une formule avec des nombres ajustables qui transforme les variables en prédiction | Ridge |
| **Entraînement (fit)** | ajuster ces nombres pour que les prédictions collent aux exemples connus | feux de 2001–2020 |
| **Prédiction** | utiliser le modèle entraîné sur de nouvelles entrées | l'estimateur du dashboard |
| **Régression** | prédire un nombre | des hectares |
| **Classification** | prédire une catégorie | (pas notre tâche) |
| **Jeu d'entraînement** | les exemples dont le modèle apprend | 2001–2020 (6 476 feux) |
| **Jeu de validation** | les exemples qui servent à *choisir* le modèle | 2021–2022 (953 feux) |
| **Jeu de test** | les exemples utilisés **une seule fois**, à la fin | 2023–2026 (1 840 feux) |
| **Validation croisée** | répéter entraînement/validation sur plusieurs tranches pour un score plus fiable | 5 tranches dans le temps |
| **Hyperparamètre** | un réglage choisi *avant* l'entraînement qui contrôle la complexité | `alpha` de Ridge, profondeur des arbres |
| **Surapprentissage (overfitting)** | le modèle apprend par cœur, bruit compris : très bon sur ce qu'il a vu, mauvais sur le nouveau | apprendre les réponses d'un ancien examen |
| **Sous-apprentissage (underfitting)** | le modèle ne capte pas le motif : mauvais partout | ne pas réviser |
| **Baseline (référence)** | un prédicteur volontairement simpliste que tout vrai modèle doit battre | « toujours prédire la taille typique » |
| **Fuite de données (data leakage)** | donner au modèle une information qu'il n'aurait pas au moment de prédire | utiliser les émissions d'un feu pour prédire sa surface |

**L'idée la plus importante du projet :** un modèle doit être jugé sur des données qu'il n'a **jamais vues**, dans les **mêmes conditions** que l'usage réel.

---

## 3. Les données

**Fichier :** `Data/wildfire_events.csv`. 9 277 lignes × 39 colonnes, aucune valeur manquante, aucun doublon. Son **empreinte SHA-256** (`c2daba4a…`) est vérifiée à chaque chargement : cela prouve que le fichier original n'a jamais été modifié.

**Une ligne = un feu qui a eu lieu.** Il n'y a aucune ligne « un lieu et un jour **sans** feu ». Donc :
- ✅ on peut estimer **la taille d'un feu, sachant qu'il a démarré** ;
- ❌ on **ne peut pas** prédire **si** un feu va démarrer (pas de probabilité d'incendie).

**Les colonnes par groupe :**

| Groupe | Colonnes |
|---|---|
| Identifiant | `event_id` |
| Temps | `date`, `year`, `month`, `day_of_year`, `season` |
| Lieu | `region_id`, `region_name`, `country`, `continent`, `latitude`, `longitude` |
| Paysage | `climate_zone`, `vegetation_type` |
| Météo | `air_temp_celsius`, `relative_humidity_pct`, `wind_speed_kmh`, `wind_direction` |
| Sécheresse / climat | `drought_index`, `enso_phase`, `climate_anomaly_year` |
| Le feu lui-même | `burn_area_hectares` (**cible**), `burn_area_km2`, `fire_radiative_power_mw`, `severity`, `fire_duration_days`, `contained` |
| Cause et détection | `human_caused`, `detection_satellite`, `detection_confidence` |
| Émissions | CO₂, CO, CH₄, PM2.5, PM10 |
| Conséquences | `structures_threatened`, `structures_destroyed`, `evacuation_orders`, `people_evacuated` |

**Les données sont-elles réelles ? Très probablement pas.** L'enquête sur l'origine (`reports/dataset_provenance.md`) a trouvé :
- aucune source documentée ;
- des lignes rangées comme une boucle (année → région) ;
- des feux datés **après** la date d'enregistrement du fichier ;
- `enso_phase` est une sinusoïde parfaite de l'année, sans rapport avec le vrai indice ENSO de la NOAA ;
- 2 651 détections par des satellites **pas encore lancés** à cette date ;
- `severity` suit une règle exacte sur 100 % des lignes ;
- un feu a brûlé **212 % de la surface de l'État de Washington** (impossible) ;
- la météo est répartie de façon presque parfaitement uniforme entre des bornes rondes.

**Conclusion :** on traite le fichier comme un **jeu de données pédagogique synthétique**. Les méthodes sont réelles ; les conclusions sur les vrais incendies ne le sont pas.

---

## 4. L'analyse exploratoire (EDA) en R

L'EDA a été faite en **R** (dossier `EDA/` du projet, à côté du backend), puis complétée et expliquée en Python dans le dossier `eda/` du backend (6 chapitres + 9 figures).

**Univariée** (une variable à la fois) : statistiques descriptives, valeurs manquantes, valeurs aberrantes (méthode IQR), graphiques Q-Q. Décision : **transformer** la cible avec un logarithme plutôt que supprimer les valeurs extrêmes.

**Bivariée** (deux variables) : corrélations de Spearman, météo vs surface brûlée, surface par région / végétation / saison.

**Multivariée** (plusieurs variables) : matrice de corrélation, VIF (multicolinéarité), analyse `alias()` des dépendances exactes. Le code de cette partie a été reconstitué dans `eda/r/03_multivariate_analysis.R`.

**Ce que l'EDA a montré :**

1. **La cible est extrêmement asymétrique.**
   - Feu médian : 7 790 ha, mais moyenne : 91 184 ha (12 fois plus), à cause de quelques feux géants.
   - Les **1 % plus gros feux représentent 52 %** de toute la surface brûlée.
   - Asymétrie (skewness) : 31,7 → **0,12** après `log(1 + surface)`. Les modèles apprennent donc sur le **logarithme** de la surface.
2. **Les colonnes les plus liées à la surface sont des conséquences du feu.**
   - Corrélation de Spearman avec log(surface) : émissions de CO₂ 0,98 ; évacuations 0,68 ; puissance du feu 0,66 ; structures 0,55.
   - `severity` est *calculée à partir* de la surface.
3. **Les colonnes connues avant le feu ne sont presque pas liées à la surface.**
   - Météo : ρ ≈ 0,007 / −0,001 / −0,004 (pratiquement zéro).
   - Région : explique seulement 5,5 % de la variance.
4. **La sécheresse copie l'indicateur « année exceptionnelle ».** 71 % des feux des années exceptionnelles ont `drought_index` exactement égal à 1,0.
5. **Les colonnes de temps sont redondantes.**
   - `month` et `day_of_year` : ρ = 0,99, VIF ≈ 103.
   - `season` est fausse pour 1 775 feux de l'hémisphère sud.
6. **Région, continent, climat et végétation sont imbriqués** (résultat de `alias()` en R) : chaque région a exactement un continent, un climat et une végétation. Une régression linéaire classique ne peut alors pas donner des coefficients uniques, d'où le choix de **Ridge**.

**Deux lectures à ne pas présenter comme des découvertes :**
- « La surface dépend de la sévérité » : non, la sévérité est *calculée* à partir de la surface.
- « La surface dépend de la saison » : les étiquettes de saison sont fausses pour 1 775 feux.

---

## 5. La fuite de données et le choix des 6 variables

Chaque colonne a dû passer **un seul test** : *« Au moment de prédire, avant l'allumage, est-ce que je connais cette valeur ? »*

```
38 colonnes (toutes sauf la cible)
 ├─ 17 décrivent le feu ou ses dégâts ─────────────────► NON (fuite)
 │     severity, fire_duration_days, fire_radiative_power_mw, contained, burn_area_km2,
 │     5 émissions, evacuation_orders, people_evacuated, structures_threatened,
 │     structures_destroyed, detection_satellite, detection_confidence, human_caused
 ├─  2 sont fausses ou écrites après coup ──────────────► NON
 │     enso_phase (sinusoïde), climate_anomaly_year (étiquette « a posteriori »)
 ├─  5 sont des doublons ou un identifiant ─────────────► NON
 │     month, season, region_name, country, event_id
 ├─  6 ont un moment de mesure inconnu ─────────────────► testées à part (section 11)
 │     température, humidité, vitesse du vent, direction du vent, drought_index, region_id
 ├─  2 servent à découper par année ────────────────────► date, year
 └─  6 sont connues avant le feu ───────────────────────► LES ENTRÉES DU MODÈLE
       day_of_year, latitude, longitude, continent, climate_zone, vegetation_type
```

**Pourquoi pas le vent et la température, qui comptent dans la réalité ?**
1. On ne sait pas s'ils ont été mesurés **avant** ou **pendant** le feu. Pendant = fuite.
2. On les a **quand même testés**, comme s'ils étaient des prévisions : **aucun gain** (erreur 2,038 → 2,041, légèrement pire). Dans ce fichier, la météo n'a aucun lien avec la taille du feu et semble générée au hasard.

Avec de vraies données mesurées avant l'allumage, ce seraient les premières variables à ajouter.

**Où est appliquée cette règle dans le code ?** Dans `src/pyra/domain/feature_policy.py`. Chaque colonne y a un **rôle** et une **raison écrite**. Si quelqu'un essaie de donner `severity` au modèle, le programme **refuse** avec une erreur (`FeaturePolicyViolation`). Une fuite ne peut donc pas arriver par une faute de frappe.

---

## 6. Le nettoyage des données

**Oui, les données ont été nettoyées, mais toujours dans le code, jamais en modifiant le CSV.** Le fichier reste exactement tel qu'il a été téléchargé (vérifié par son empreinte), donc tout le monde peut reproduire les résultats.

**Ce que les contrôles ont trouvé :** aucune valeur manquante, aucun doublon, aucune erreur de type, aucune valeur hors limites. Les problèmes « classiques » étaient absents. Les vrais problèmes étaient d'une autre nature :

| Problème | Ce qu'on a fait |
|---|---|
| 8 feux datés dans le futur (après le 18/12/2026) | supprimés (dans le code) |
| 24 colonnes qui trichent ou sont redondantes | jamais données au modèle |
| Saisons fausses | non utilisées ; remplacées par le sinus/cosinus du jour + un indicateur d'hémisphère |
| `enso_phase` artificielle | non utilisée |
| Cible très asymétrique | apprentissage sur `log(1 + surface)` |
| Catégories en texte | encodage *one-hot* appris sur les années d'entraînement uniquement |
| Échelles numériques différentes | standardisation apprise sur les années d'entraînement uniquement |

**Ce qui a été gardé volontairement :** les 102 feux de plus d'un million d'hectares, y compris l'impossible. Les supprimer cacherait les cas les plus difficiles. À la place, les résultats sont donnés **avec et sans** ces feux.

**Le contrôle automatique** (`src/pyra/data/validation.py`) vérifie à chaque lancement : les 39 colonnes, les types, les valeurs manquantes, les limites (latitude −90..90, etc.), l'unicité des identifiants, la cohérence des dates et l'empreinte du fichier. Résultat sur nos données : **VALIDÉ, 0 erreur, 1 avertissement** (les 8 feux du futur).

---

## 7. Le découpage dans le temps

| Jeu | Années | Feux | Rôle |
|---|---|---:|---|
| Entraînement | 2001–2020 | 6 476 | apprendre et régler |
| Validation | 2021–2022 | 953 | choisir le modèle |
| Test | 2023–2026 | 1 840 | mesure finale, **une seule fois** |

**Pourquoi par année et pas au hasard ?** Dans la réalité, on prédit le **futur** à partir du **passé**. Les feux d'une même région et d'une même année se ressemblent beaucoup : un découpage aléatoire laisse le modèle « tricher » en voyant des feux presque identiques, ce qui gonfle le score. On l'a mesuré (section 11).

**Validation croisée dans le temps** (pour régler les hyperparamètres), 5 tranches :

| Tranche | Entraîner sur | Valider sur |
|---|---|---|
| 1 | 2001–2015 | 2016 |
| 2 | 2001–2016 | 2017 |
| 3 | 2001–2017 | 2018 |
| 4 | 2001–2018 | 2019 |
| 5 | 2001–2019 | 2020 |

La validation est toujours **après** l'entraînement, jamais avant.

**Attention :** les années exceptionnelles (grands incendies) représentent 8 % des feux d'entraînement, 17 % de la validation et **25 % du test**. Le test est donc *plus difficile* que le passé.

---

## 8. Les métriques : comment on mesure l'erreur

| Métrique | Signification | Bonne valeur |
|---|---|---|
| **`rmse_log`** ★ | erreur typique sur l'échelle logarithmique. **Métrique principale.** Une erreur de 2 ≈ « se tromper d'un facteur ~7 » | plus petite |
| **`r2_log`** (R²) | « de combien je fais mieux que toujours deviner la moyenne ? » 0 = pas mieux ; 1 = parfait ; négatif = pire que la moyenne | plus grande |
| `within_factor_2` | part des prédictions entre la moitié et le double de la vraie valeur | plus grande |
| `median_ae_ha` | erreur médiane en hectares | plus petite |
| `mae_ha`, `rmse_ha`, `r2_ha` | erreurs en hectares : données pour information, **jamais** utilisées pour choisir (un seul feu de 39 millions d'ha les domine) | — |

**Pourquoi l'échelle logarithmique ?** Se tromper de 1 000 ha compte beaucoup pour un feu de 500 ha, et presque pas pour un feu de 5 millions d'ha. En logarithme, « deux fois trop grand » coûte pareil dans les deux cas.

**Le test de significativité (bootstrap).** Quand le modèle bat la référence de 0,06, est-ce réel ou de la chance ? On tire au hasard des **couples région-année**, 2 000 fois, et on recalcule la différence. Les 95 % centraux forment l'**intervalle de confiance**. Le modèle n'est « significativement meilleur » que si **tout l'intervalle est sous zéro**. (On tire des région-années et pas des feux isolés, car les feux d'une même région et d'une même année ne sont pas indépendants.)

---

## 9. Les modèles et le choix du meilleur

**Les références (baselines)**, sans machine learning :
- **globale** : prédire la même valeur pour tous les feux (la moyenne en log) ;
- **par région** : prédire la valeur typique de la région du feu.

Surprise : connaître la région **n'aide pas** pour les années suivantes, car les saisons exceptionnelles frappent des régions différentes à chaque fois.

**Les trois modèles :**

1. **Ridge (régression linéaire pénalisée).** Prédiction = valeur de départ + somme pondérée des variables. La **pénalité** (`alpha`) garde les poids petits et stables, et les rend uniques quand des variables sont redondantes (continent ↔ région). Plus `alpha` est grand, plus le modèle est simple.
2. **Random Forest (forêt aléatoire).** 300 arbres de décision ; chaque arbre est une suite de questions oui/non (« la végétation est-elle de l'eucalyptus ? la latitude est-elle < 30 ? »). La forêt fait la **moyenne** des arbres, ce qui réduit leurs erreurs individuelles.
3. **XGBoost (gradient boosting).** Aussi des arbres, mais construits **l'un après l'autre** : chaque nouvel arbre corrige les erreurs des précédents.

**Tout est dans un seul objet** : préparation (sinus/cosinus du jour, standardisation, encodage) + modèle + passage au logarithme et retour aux hectares. Quand on le sauvegarde, la préparation est sauvegardée avec. L'API ne peut donc pas préparer les données autrement qu'à l'entraînement.

**Le réglage (GridSearchCV).** Pour chaque combinaison de réglages (22 au total), on entraîne et on valide sur les 5 tranches dans le temps, et on garde la combinaison avec la **plus petite erreur moyenne de validation**.

**La comparaison sur 2021–2022 (validation) :**

| Modèle | Réglage choisi | `rmse_log` | Différence vs référence [IC 95 %] |
|---|---|---:|---|
| **Ridge ✔** | alpha = 10 | **2,038** | −0,001 [−0,029 ; +0,031] |
| XGBoost | profondeur 2 | 2,043 | +0,004 |
| Random Forest | feuille de 50 | 2,045 | +0,006 |
| Meilleure référence | — | 2,039 | — |

**Pourquoi Ridge :**
- les trois modèles sont statistiquement à égalité ;
- Ridge est le plus simple ;
- chaque effet s'explique un par un.

Le modèle choisi est ensuite réentraîné sur 2001–2022 et sauvegardé dans `models/pyra_v1.joblib`, avec sa **fiche d'identité** (`models/pyra_v1.model_card.json` : limites, entrées, colonnes exclues avec raisons, résultats, versions des bibliothèques).

**Ce que Ridge a appris** (effet multiplicatif sur l'estimation, le reste étant égal) :

| Effet | Facteur |
|---|---:|
| Forêt d'eucalyptus | ×2,46 |
| Océanie | ×1,96 |
| Forêt de conifères | ×1,63 |
| Hémisphère sud | ×1,19 |
| Prairie / fynbos | ×0,62 |

Changer une seule entrée ne fait bouger l'estimation que **peu** : c'est normal, le signal est faible.

---

## 10. Les résultats (à connaître par cœur)

**Le test final sur 2023–2026**, fait une seule fois, sur des années jamais utilisées pour aucune décision :

| Test 2023–2026 | Modèle (Ridge) | Référence |
|---|---:|---:|
| `rmse_log` | **2,051** | 2,114 |
| **R² (log)** | **0,047** | −0,013 |
| Prédictions à ×2 près | 27,6 % | 27,1 % |
| Différence [IC 95 %] | **−0,064 [−0,114 ; −0,021] → significative** | |

> ⚠️ **Notre modèle a un R² de 0,047, PAS de 0,99.** Le 0,99 vient du modèle « tricheur » construit exprès pour la démonstration (section 11). Ne jamais présenter 0,99 comme notre résultat.

**Pourquoi la validation disait « pas de gain » et le test « petit gain » ?**
- Pendant les années de test, les catastrophes ont frappé **les mêmes régions** qu'à l'entraînement (ouest des États-Unis, Australie en 2025), donc « cet endroit a de gros feux » a payé.
- En 2021–2022, elles ont frappé de **nouvelles** régions (Sibérie, Turquie).

Le gain est réel mais **fragile**. Les deux résultats sont rapportés, et **rien n'a été modifié après avoir vu le test**.

**La fourchette d'incertitude.** Sur les années de validation, 80 % des vrais feux sont tombés entre **0,087×** et **18,5×** leur estimation. Exemple pour l'Attique (Grèce) en août : estimation **8 961 ha**, fourchette **784 à 165 676 ha**. Cette largeur est l'incertitude honnête.

---

## 11. Les expériences « et si on trichait ? »

Le dossier `experiments/` **enfreint volontairement les règles** pour mesurer ce dont elles nous protègent. Seules les années de validation sont utilisées.

**A. L'échelle de la fuite** : on ajoute les colonnes interdites une par une.

| Entrées | R² (log) sur 2021–2022 |
|---|---:|
| Les 6 entrées honnêtes | −0,01 |
| + indicateur « année exceptionnelle » (a posteriori) | 0,09 |
| + puissance et durée du feu (pendant le feu) | 0,48 |
| + sévérité, évacuations, structures (après le feu) | 0,78 |
| + émissions | **0,99** |

**C'est la diapositive la plus importante de la soutenance.** Un modèle à 0,99 est facile à construire et inutile : avant le feu, ces informations n'existent pas. C'est comme prédire la note d'un étudiant en lisant la note écrite sur sa copie.

**B. Découpage aléatoire vs découpage dans le temps :**

| Évaluation | R² (log) |
|---|---:|
| Validation croisée **aléatoire** | **+0,09** (paraît bien) |
| Le même modèle sur les **vraies années futures** | **−0,18** (la réalité) |

Le découpage aléatoire choisit aussi un modèle plus complexe. Il ment donc deux fois.

**C. Variables supplémentaires** (`region_id`, sécheresse, météo) : **aucune n'apporte de gain significatif.** La sécheresse s'en approche, mais son intervalle touche zéro, et elle copie l'indicateur « année exceptionnelle ».

---

## 12. Surapprentissage et sous-apprentissage

**L'idée :** comparer l'erreur **d'entraînement** (sur ce que le modèle a vu) et l'erreur **de validation** (sur ce qu'il n'a pas vu).

| Erreur d'entraînement | Erreur de validation | Diagnostic |
|---|---|---|
| basse | beaucoup plus haute | **surapprentissage** |
| haute | à peu près pareille, proche de la référence | **sous-apprentissage / pas de signal** |
| un peu plus basse | proche, et sous la référence | **bon ajustement** |

**Le piège qu'on a découvert.** Même la référence (une constante, qui *ne peut pas* surapprendre) a une erreur de validation 0,22 plus haute que son erreur d'entraînement, car les tranches 2019 et 2020 sont des années de catastrophes. Cette partie de l'écart veut dire « le futur est plus dur que le passé », pas « surapprentissage ». On mesure donc l'**écart excédentaire** :

**écart excédentaire = (validation − entraînement) du modèle − (validation − entraînement) de la référence**

| Réglage | Entraînement | Validation | Écart excédentaire | Verdict |
|---|---:|---:|---:|---|
| XGBoost, profondeur 6 | 1,52 | 2,25 | **+0,51** | fort surapprentissage, rejeté |
| Random Forest, feuille de 10 | 1,73 | 2,18 | +0,23 | surapprentissage, rejeté |
| **Ridge, alpha 10 (choisi)** | 1,95 | 2,16 | **−0,01** | pas de surapprentissage |

**Conclusion :**
- **Le surapprentissage a été évité** : les réglages sont choisis sur l'erreur de validation, ce qui rejette automatiquement ceux qui apprennent par cœur.
- **Les modèles sous-apprennent par manque de signal** : les courbes d'apprentissage sont plates, donc plus de données du même type n'aideraient pas, et des modèles plus gros ne font que surapprendre. Seules de **meilleures variables** aideraient.

Détails : `reports/model_diagnostics.md`.

---

## 13. La matrice de confusion

Une matrice de confusion appartient normalement à la classification. On a regroupé les surfaces en **4 classes de taille** (seuils du fichier lui-même : 1 000, 10 000 et 50 000 ha).

**Années de test** (lignes = vraie classe, colonnes = classe prédite) :

| vrai ↓ / prédit → | Petit | Moyen | Grand | Très grand |
|---|---:|---:|---:|---:|
| Petit | 0 % | 86 % | 14 % | 0 % |
| Moyen | 0 % | 82 % | 18 % | 0 % |
| Grand | 0 % | 74 % | 26 % | 0 % |
| Très grand | 0 % | 65 % | 35 % | 0 % |

**Lecture :**
- le modèle **ne prédit jamais les extrêmes** : il donne une taille *typique* pour un lieu et une saison, pas le destin d'un feu précis ;
- il existe un **léger gradient** : plus le vrai feu est grand, plus il est prédit « Grand » (14 % → 35 %). C'est le petit signal de 4,7 % ;
- classe exacte : 37,4 % (référence 37,3 %) ; à une classe près : **83,4 %** (référence 77,3 %).

---

## 14. L'API (backend FastAPI)

**Rôle :** servir les prédictions sur le web. Le modèle est chargé **une seule fois** au démarrage.

| Endpoint | Rôle |
|---|---|
| `GET /health` | l'API tourne-t-elle, le modèle est-il chargé ? |
| `GET /model/info` | la fiche du modèle : entrées, colonnes exclues avec raisons, résultats |
| `GET /regions` | les 42 régions avec leur paysage et leurs mois de feux |
| `POST /predict` | estimation à partir des 6 valeurs brutes (n'importe quel lieu) |
| `POST /predict/region` | estimation à partir d'une région et d'une date (raccourci) |

**Exemple de requête :**

```json
POST /predict
{"date": "2026-08-10", "latitude": 37.7882, "longitude": 23.1096,
 "continent": "Europe", "climate_zone": "Mediterranean", "vegetation_type": "Maquis/Pine"}
```

**Réponse :** `estimate_hectares` ≈ 8 961, une fourchette à 80 % (784 – 165 676 ha), des avertissements éventuels, la qualité du modèle et ses limites.

**Les protections :**
- **Pydantic** vérifie chaque requête : latitude hors −90..90 → erreur **422** ; il faut soit `date`, soit `day_of_year`, jamais les deux.
- Une catégorie inconnue (`"continent": "Mars"`) → erreur **422** avec la liste des valeurs autorisées.
- Une région inconnue → erreur **404**.
- **Avertissements** si la latitude/longitude sort de la zone d'entraînement, si la combinaison continent / climat / végétation n'existe pas dans les données, ou si le mois est hors de la saison des feux de la région.

**Important à comprendre :** un modèle est une **formule** ; il donne **toujours** un nombre, même pour un lieu absurde (par exemple « Afrique » aux coordonnées du Canada). C'est pour cela qu'on a ajouté les erreurs et les avertissements.

**Swagger :** FastAPI génère automatiquement une page de test sur `http://127.0.0.1:8000/docs`. On peut y essayer chaque endpoint en cliquant sur « Try it out ».

---

## 15. Le dashboard (frontend)

Le dashboard est un **dépôt séparé** (`PYRA — Forest Intelligence`, Next.js 16 + React 19 + Three.js). Il **ne recalcule rien** : il appelle l'API.

| Page | Contenu |
|---|---|
| **Accueil** | page d'atterrissage avec un globe 3D |
| **Overview** | vue d'ensemble des feux |
| **Seasons & history** | saisons et historique |
| **Data audit** | les problèmes des données, l'échelle de la fuite (0,99 vs −0,01), découpage aléatoire vs temporel, variables supplémentaires |
| **Estimator** | choisir une région ou cliquer n'importe où sur le globe, choisir une date et un paysage → estimation, fourchette à 80 %, avertissements, comparaison avec les feux passés de la région la plus proche |
| **Model** | la fiche du modèle : réglages, résultat du test contre la référence, comparaison de validation, matrice de confusion par taille |

**Si l'API ne répond pas**, l'estimateur affiche une estimation de secours (la référence régionale) et **le dit clairement**. Le pied de page indique en permanence l'état du modèle (« Live model »).

Le fichier `docs/integration.md` du dashboard explique en détail comment les deux parties communiquent.

---

## 16. Docker, tests et reproductibilité

**Docker** emballe le code, Python et les bibliothèques dans une **image** qui fonctionne pareil sur toutes les machines.
- **Multi-architecture** : `linux/amd64` (PC Intel/AMD, serveurs) et `linux/arm64` (Mac Apple Silicon). Vérifié : la même requête donne **8 961,3 ha** sur les deux.
- Le CSV n'est **pas** copié dans l'image : il est monté en **lecture seule**.
- L'image tourne avec un utilisateur non-administrateur et a un **contrôle de santé** sur `/health`.
- Le `compose.yaml` du dashboard lance **les deux services** : le dashboard attend que l'API soit en bonne santé.

**110 tests automatiques** (`pytest`). Ils prouvent notamment :
- les données sont trouvées depuis n'importe quel dossier ;
- chaque contrôle détecte des données volontairement cassées ;
- la politique des variables refuse les colonnes tricheuses ;
- les découpages ne se chevauchent jamais ;
- le modèle sauvegardé est déterministe et ignore les valeurs tricheuses ;
- chaque endpoint de l'API répond correctement, erreurs comprises.

**Reproductibilité :**
- graine aléatoire fixe (42) ;
- empreinte du fichier vérifiée ;
- versions des bibliothèques figées ;
- un **journal des exécutions** (`runs/`) qui enregistre pour chaque lancement les réglages, les métriques, la version du code (commit git) et l'empreinte des données.

---

## 17. Les pièges à éviter à l'oral

| ❌ Ne jamais dire | ✅ Dire plutôt |
|---|---|
| « Notre modèle a un R² de 0,99. » | « Un pipeline négligent afficherait 0,99 ; nous avons montré pourquoi c'est faux. Notre modèle honnête obtient 0,047. » |
| « Notre modèle prédit les incendies. » | « Il estime la taille typique d'un feu **s'il démarre**. Il ne prédit pas si un feu va démarrer. » |
| « Les données sont réelles. » | « Elles sont très probablement synthétiques ; nous présentons la méthode, pas des conclusions sur de vrais incendies. » |
| « Le modèle est mauvais / on a échoué. » | « Le résultat est faible mais mesuré correctement ; la faiblesse vient des données, et nous l'avons prouvé. » |
| « On a supprimé les valeurs aberrantes. » | « On les a gardées ; les résultats sont donnés avec et sans les feux de plus d'un million d'hectares. » |
| « On a mélangé les données au hasard pour le test. » | « On a entraîné sur le passé et testé sur le futur. » |
| « La surface dépend de la sévérité. » | « La sévérité est calculée à partir de la surface : c'est une fuite. » |
| « On a utilisé la météo. » | « On l'a testée à part ; elle n'apporte rien dans ce fichier et son moment de mesure est inconnu. » |

**Si vous ne savez pas répondre :** « C'est une bonne question ; je laisse [prénom] qui a travaillé sur cette partie répondre. » Ne jamais inventer un chiffre.

---

## 18. Les questions probables du jury, avec réponses

1. **Pourquoi seulement 6 variables ?** Ce sont les seules connues avant le feu. Les autres décrivent le feu ou ses conséquences ; les utiliser, c'est une fuite : 0,99 sur le papier, inutile en pratique.
2. **Pourquoi pas le vent et la température ?** Leur moment de mesure n'est pas documenté, donc ce pourrait être une fuite. On les a quand même testés : aucun gain, car dans ce fichier la météo n'a aucun lien avec la taille du feu.
3. **Un modèle aussi faible, n'est-ce pas un échec ?** Non, c'est un résultat mesuré correctement. Un score élevé obtenu par fuite serait le vrai échec.
4. **Pourquoi le logarithme ?** Les surfaces vont de 4 ha à 39 millions d'ha. Le logarithme rend les erreurs relatives et empêche quelques feux géants de tout dominer.
5. **Pourquoi pas un découpage aléatoire ?** Les feux d'une même région et d'une même année se ressemblent : le hasard laisse le modèle tricher. Mesuré : +0,09 en aléatoire contre −0,18 sur le vrai futur.
6. **Comment avez-vous évité le surapprentissage ?** Les réglages sont choisis sur des tranches de validation *après* les années d'entraînement. Les réglages complexes qui apprenaient par cœur (écart excédentaire jusqu'à +0,51) ont été rejetés automatiquement.
7. **Le modèle sous-apprend-il ?** Oui, par manque de signal : les courbes d'apprentissage sont plates et les modèles plus complexes surapprennent. Il faudrait de meilleures variables, pas un modèle plus gros.
8. **Pourquoi Ridge et pas XGBoost ?** Statistiquement, ils sont à égalité. Ridge est plus simple et ses effets s'expliquent un par un ; sa pénalité gère aussi les catégories imbriquées trouvées par `alias()`.
9. **C'est quoi le bootstrap ?** On retire au hasard des couples région-année 2 000 fois pour voir de combien la différence peut varier par hasard. Le modèle n'est meilleur que si tout l'intervalle à 95 % est sous zéro.
10. **Pourquoi la validation et le test ne disent-ils pas la même chose ?** Au test, les catastrophes ont frappé les mêmes régions qu'à l'entraînement ; en validation, de nouvelles régions. Le gain en dépend : il est fragile, et on rapporte les deux.
11. **Une matrice de confusion pour une régression ?** On a groupé les surfaces en 4 classes de taille. Le modèle ne prédit jamais les extrêmes : il donne des tailles typiques.
12. **Peut-il prédire l'apparition d'un feu ?** Non : il n'y a aucun exemple « sans feu » dans les données.
13. **Les données sont-elles réelles ?** Très probablement synthétiques : règles exactes, valeurs impossibles, dates futures, satellites pas encore lancés.
14. **Que signifie la fourchette ?** Sur des années que le modèle n'avait pas vues, 80 % des vrais feux sont tombés entre 0,09× et 18,5× leur estimation.
15. **Pourquoi le modèle répond-il pour un lieu absurde ?** C'est une formule : elle donne toujours un nombre. C'est pour cela que l'API refuse les catégories inconnues et avertit en cas d'extrapolation.
16. **Pourquoi FastAPI et Docker ?** FastAPI valide les entrées (Pydantic) et se documente seul (Swagger). Docker fait tourner le tout pareil partout, sur processeurs Intel et Apple.
17. **Comment évitez-vous les différences entre entraînement et production ?** La préparation des données est sauvegardée *dans* le modèle : l'API exécute exactement les mêmes étapes.
18. **Qu'est-ce que vous feriez avec plus de temps ?** De vraies données (NASA FIRMS pour les feux, météo ERA5 mesurée la veille de l'allumage), des exemples « sans feu » pour prédire l'apparition, MLflow pour suivre les expériences, des tests automatiques sur GitHub.

---

## 19. Proposition de répartition de la présentation

*À adapter selon qui a fait quoi dans l'équipe.*

| Partie | Durée | Contenu | Présentateur |
|---|---|---|---|
| 1. Contexte et question | 2 min | les feux de forêt, la question, régression conditionnelle | ……… |
| 2. Données et EDA (R) | 4 min | le fichier, l'asymétrie, les corrélations, les signes de données synthétiques | ……… |
| 3. Fuite de données | 3 min | l'entonnoir 38 → 6, **l'échelle de la fuite (0,99 → −0,01)** | ……… |
| 4. Méthode et modèles | 4 min | découpage dans le temps, référence, Ridge / RF / XGBoost, choix, surapprentissage | ……… |
| 5. Résultats | 3 min | test 2023–2026, R² 0,047 significatif, matrice de confusion, limites | ……… |
| 6. Démo | 3 min | dashboard : estimateur sur le globe ; Swagger : une prédiction et une erreur `"Mars"` | ……… |
| 7. Conclusion | 1 min | ce qu'on a appris, la suite avec de vraies données | ……… |

**Chacun doit au minimum savoir expliquer :** la règle « connu avant le feu », pourquoi 0,99 est faux, pourquoi on teste sur le futur, et ce que veut dire R² = 0,047.

---

## 20. Comment lancer la démo

**Avec Docker (recommandé)**, depuis le dossier du dashboard, Docker Desktop lancé :

```bash
docker compose up --build -d      # construit et lance l'API et le dashboard
docker compose ps                 # les deux doivent être "(healthy)"
open http://localhost:3000        # le dashboard
open http://localhost:8000/docs   # Swagger (l'API)
docker compose down               # tout arrêter
```

**Sans Docker**, deux terminaux :

```bash
# 1. l'API, depuis le dossier du backend
.venv/bin/uvicorn pyra.api.main:app --reload --app-dir src     # http://localhost:8000

# 2. le dashboard, depuis son dossier
npm run dev                                                     # http://localhost:3000
```

**Scénario de démo conseillé (3 minutes) :**
1. Page **Data audit** : montrer l'échelle de la fuite (0,99 vs −0,01).
2. Page **Estimator** : choisir *Rif Mountains (Maroc)*, 15 août → environ **5 444 ha**, fourchette 476 – 100 657 ha.
3. Cliquer sur le globe au Canada, puis mettre le continent sur « Africa » → l'estimation s'affiche avec l'étiquette **Extrapolation** et l'**avertissement** « combinaison inexistante dans les données ».
4. **Swagger** : `POST /predict` avec `"continent": "Mars"` → **erreur 422** avec la liste des continents autorisés. Puis `POST /predict/region` avec `{"region_id": "aus_nsw", "date": "2027-05-15"}` → **avertissement** : aucun feu jamais enregistré en mai dans cette région. (Le dashboard, lui, affiche la saison des feux sous le champ date.)
5. Page **Model** : le résultat du test contre la référence.

**Lancer le pipeline ML complet** (depuis le dossier du backend) :

```bash
.venv/bin/python -m pyra.data.loader                  # charger et valider les données
.venv/bin/python -m pyra.training.train               # régler, choisir, sauvegarder (~12 s)
.venv/bin/python -m pyra.evaluation.final_evaluation  # évaluation sur 2023–2026
.venv/bin/python -m pyra.evaluation.diagnostics       # surapprentissage / sous-apprentissage
.venv/bin/python experiments/run_experiments.py       # fuite, découpage, variables en plus
.venv/bin/python -m pytest -q                         # les 110 tests
```

---

## 21. Où trouver quoi

| Besoin | Fichier |
|---|---|
| Ce guide | `docs/equipe_fr/guide_equipe_fr.md` |
| L'analyse R expliquée | `docs/equipe_fr/analyse_R_fr.md` |
| Version anglaise complète, avec chaque fonction expliquée | `docs/complete_project_guide.md` |
| Version courte (anglais) | `docs/study_guide.md` |
| Audit des données | `reports/dataset_audit.md` |
| Origine des données | `reports/dataset_provenance.md` |
| EDA expliquée + figures | `eda/` |
| Choix du modèle | `reports/model_selection.md` |
| Résultats du test final | `reports/final_evaluation.md` |
| Expériences (fuite, découpage) | `reports/experiments.md` |
| Surapprentissage / sous-apprentissage | `reports/model_diagnostics.md` |
| Comment tester | `docs/how_to_test.md` |
| Fonctionnement d'une prédiction | `docs/how_the_model_works.md` |
| Journal de chaque étape | `docs/build_log.md` |
| Lien dashboard ↔ API | `docs/integration.md` (dépôt du dashboard) |

**Organisation du code** (`src/pyra/`) :

| Dossier | Rôle |
|---|---|
| `config.py` | réglages : chemins, années, graine aléatoire |
| `domain/` | **les règles** : quelle colonne a le droit d'être utilisée et pourquoi |
| `data/` | lire et valider le CSV |
| `features/` | sinus/cosinus du jour, hémisphère, standardisation, encodage |
| `training/` | découpage, références, modèles, réglage, sauvegarde |
| `evaluation/` | métriques, bootstrap, test final, diagnostics, matrice de confusion, figures |
| `persistence/` | sauvegarder / charger le modèle et sa fiche |
| `tracking/` | journal des exécutions |
| `inference/` | faire une prédiction avec contrôles et avertissements |
| `api/` | le service web FastAPI |

---

## 22. Glossaire français – anglais

| Français | Anglais | Sens |
|---|---|---|
| variable explicative | feature | une information d'entrée |
| cible | target | ce qu'on prédit |
| fuite de données | data leakage | utiliser une information non disponible au moment de prédire |
| surapprentissage | overfitting | apprendre par cœur, mauvais sur le nouveau |
| sous-apprentissage | underfitting | ne pas capter le motif |
| jeu d'entraînement / de validation / de test | train / validation / test set | voir section 7 |
| validation croisée | cross-validation | répéter entraînement/validation sur plusieurs tranches |
| hyperparamètre | hyperparameter | réglage de complexité choisi avant l'entraînement |
| référence | baseline | prédicteur simpliste à battre |
| intervalle de confiance | confidence interval | plage plausible d'une valeur, ici à 95 % |
| coefficient de détermination | R² | part de la variation expliquée |
| encodage one-hot | one-hot encoding | une colonne 0/1 par catégorie |
| standardisation | standardisation / scaling | moyenne 0, écart-type 1 |
| fiche du modèle | model card | la « carte d'identité » du modèle |
| point d'accès | endpoint | une adresse de l'API |
