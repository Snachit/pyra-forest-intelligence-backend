# Fiche oral : l'analyse multivariée en 5 points

*À lire avant la soutenance et à expliquer au professeur. Détails et code : `Wildfire_Multivariate_Analysis_FR.nb.html`.*

---

## L'objectif, en une phrase

> « L'analyse multivariée étudie **plusieurs variables explicatives ensemble** pour savoir lesquelles **disent la même chose**, avant de choisir les variables du modèle. »

**Méthodes :** corrélation de Spearman, VIF et `alias()` (multicolinéarité), V de Cramér (variables qualitatives), ACP (structure globale).

---

## Les 5 points à expliquer

### 1. `month` et `day_of_year` sont des doublons

- **Résultat :** corrélation de Spearman **0,99** ; VIF **≈ 103** quand les deux sont dans le modèle.
- **Sens :** le jour 220 tombe toujours en août, donc le mois n'apporte rien de plus.
- **Décision :** on garde **une seule** variable, le jour de l'année, transformée en sinus et cosinus pour représenter le cycle des saisons.

### 2. Les variables géographiques sont imbriquées

- **Résultat :** `car::vif()` **refuse de calculer** (*aliased coefficients*). `alias()` montre **51 coefficients non estimables**. Le V de Cramér entre la région et le pays, le continent, le climat et la végétation vaut **1,00**.
- **Sens :** chaque région a **un seul** continent, un seul climat et une seule végétation (37 paysages pour 42 régions). Connaître la région, c'est connaître tout le reste. Retirer le continent ne suffit pas : climat et végétation restent des copies.
- **Décision :** une régression linéaire classique ne peut pas séparer ces effets. On utilise une **régression Ridge**, stable face aux variables redondantes. La région n'est pas une entrée du modèle principal.

### 3. La longitude et le continent sont redondants

- **Résultat :** dans le VIF qui fonctionne (une seule variable géographique qualitative), la **longitude a un GVIF de 44**.
- **Sens :** un continent correspond à une zone de longitudes, donc chacune se devine à partir de l'autre.

### 4. La météo n'est liée à rien

- **Résultat :** température, humidité et vent ont un **VIF ≈ 1** et des corrélations **≈ 0** avec toutes les autres variables (température ↔ humidité : −0,01). Direction du vent et cause humaine : V de Cramér **≈ 0**.
- **Sens :** dans la réalité, l'air chaud est souvent plus sec ; ici, aucun lien. C'est un signe que les données sont **synthétiques**.
- **Attention :** un VIF faible ne rend pas une variable utile. Il dit seulement qu'elle ne copie pas les autres.

### 5. L'ACP ne trouve aucune structure

- **Résultat :** sur 8 variables numériques, la variance est répartie presque également : **17,9 % ; 14,4 % ; 13,1 % ; 12,6 %…** (12,5 % serait le cas de variables totalement indépendantes).
- **Sens :** **aucune réduction de dimension n'est possible**. Comparaison : dans l'étude de Zaidi (Algérie, 2023), 6 axes gardaient 96,65 % de la variance de vraies mesures météo, qui sont liées entre elles.

---

## La conclusion à dire

> « L'analyse multivariée a montré trois choses. **Un doublon temporel** (mois et jour de l'année), qu'on a réduit à une seule variable. **Des variables géographiques imbriquées**, qui imposent une régression Ridge plutôt qu'une régression linéaire classique. Et **une météo indépendante de tout**, ce qui confirme que le jeu de données est très probablement synthétique. Ces résultats ont directement guidé le choix des 6 variables du modèle. »

---

## Les définitions à savoir dire en une phrase

| Terme | Définition |
|---|---|
| **Spearman** | corrélation calculée sur les rangs, de −1 à +1 ; résiste aux valeurs extrêmes |
| **Multicolinéarité** | des variables explicatives qui disent la même chose |
| **VIF** | 1 / (1 − R²), où R² mesure à quel point une variable est prédite par les autres ; > 10 = forte redondance |
| **GVIF** | le VIF pour une variable qualitative à plusieurs catégories ; on compare GVIF^(1/(2·Df)) |
| **`alias()`** | liste les variables qui sont des copies **exactes** d'autres variables |
| **V de Cramér** | lien entre deux variables qualitatives, de 0 (aucun) à 1 (l'une détermine l'autre) ; calculé à partir du khi-deux |
| **ACP** | trouve des axes qui résument les variables numériques ; utile seulement si peu d'axes gardent beaucoup de variance |

---

## 5 questions probables, avec réponses courtes

1. **Pourquoi le VIF a-t-il échoué au début ?** Parce que des variables étaient des copies exactes d'autres (région → continent, climat, végétation). `alias()` l'a montré.
2. **Pourquoi ne pas simplement retirer le continent ?** On l'a fait : le climat et la végétation restaient des copies de la région. Les variables sont imbriquées à plusieurs niveaux.
3. **Pourquoi Spearman et pas Pearson ?** La surface brûlée a des valeurs extrêmes (jusqu'à 39 millions d'ha). Spearman travaille sur les rangs et n'est pas faussé par elles.
4. **À quoi sert l'ACP ici, si elle ne réduit rien ?** Le fait qu'elle ne réduise rien est le résultat : les variables sont presque indépendantes, ce qui est inhabituel pour de vraies données météo.
5. **Qu'est-ce que l'analyse multivariée a changé dans le modèle ?** Une seule variable de date (jour de l'année), la régression Ridge pour gérer les variables géographiques redondantes, et pas d'ACP.
