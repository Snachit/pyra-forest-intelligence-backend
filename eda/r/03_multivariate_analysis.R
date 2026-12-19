# ==========================================================================
# PYRA - Analyse multivariee
#
# Script reconstitue a partir de "EDA/Multivariate analysis/.Rhistory".
# L'historique contenait plusieurs essais successifs de chaque bloc ; seule la
# DERNIERE version de chaque bloc est conservee ici, dans l'ordre d'execution.
# Aucun resultat n'a ete modifie : c'est le code tel qu'il a ete lance.
#
# Execution : depuis le dossier qui contient Data/wildfire_events.csv
#   Rscript 03_multivariate_analysis.R
# ==========================================================================

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================
donnees <- read.csv("Data/wildfire_events.csv")

# ==========================================
# 2. SELECTION DES VARIABLES
# ==========================================
cible <- "burn_area_hectares"

predictors <- c(
  "latitude", "longitude", "region_name", "continent", "climate_zone",
  "enso_phase", "climate_anomaly_year", "air_temp_celsius",
  "relative_humidity_pct", "wind_speed_kmh", "wind_direction",
  "vegetation_type", "year", "month", "day_of_year", "season", "human_caused"
)

ml_data <- donnees[, c(cible, predictors)]

# ==========================================
# 3. VERIFICATION DES DONNEES
# ==========================================
dim(ml_data)
str(ml_data)
summary(ml_data)
colSums(is.na(ml_data))
sapply(ml_data, function(x) length(unique(x)))

# ==========================================
# 4. ANALYSE DE LA VARIABLE CIBLE
# ==========================================
hist(ml_data$burn_area_hectares,
     main = "Distribution de la superficie brulee",
     xlab = "Superficie brulee (hectares)", col = "lightblue", breaks = 30)

hist(log10(ml_data$burn_area_hectares + 1),
     main = "Distribution logarithmique de la superficie brulee",
     xlab = "log10(Superficie brulee + 1)", col = "lightgreen", breaks = 30)

# ==========================================
# 5. PREPARATION DE L'ANALYSE MULTIVARIEE
# ==========================================
variables_numeriques <- c(
  "latitude", "longitude", "enso_phase", "climate_anomaly_year",
  "air_temp_celsius", "relative_humidity_pct", "wind_speed_kmh",
  "year", "month", "day_of_year"
)

variables_qualitatives <- c(
  "region_name", "continent", "climate_zone", "wind_direction",
  "vegetation_type", "season", "human_caused"
)

ml_data[variables_qualitatives] <- lapply(ml_data[variables_qualitatives], as.factor)
donnees_numeriques <- ml_data[, variables_numeriques]

# ==========================================
# 6. MATRICE DE CORRELATION (Spearman)
# ==========================================
matrice_cor <- cor(donnees_numeriques, method = "spearman")
round(matrice_cor, 2)          # month ~ day_of_year : 0.99

# ==========================================
# 7. MULTICOLLINEARITE : VIF et dependances exactes
# ==========================================
if (!requireNamespace("car", quietly = TRUE)) install.packages("car")
library(car)

variables_vif <- c(
  "latitude", "longitude", "enso_phase", "climate_anomaly_year",
  "air_temp_celsius", "relative_humidity_pct", "wind_speed_kmh",
  "year", "month", "region_name", "continent", "climate_zone",
  "wind_direction", "vegetation_type", "season", "human_caused"
)

modele_vif <- lm(reformulate(variables_vif, response = "burn_area_hectares"), data = ml_data)

# car::vif() echoue : certains coefficients ne sont pas estimables.
# alias() montre pourquoi : dependances lineaires exactes entre categories
# (chaque region appartient a un seul continent / une seule zone climatique).
coefficients_aliases <- alias(modele_vif)
coefficients_aliases$Complete

# Essai sans continent
variables_vif_corrigees <- setdiff(variables_vif, "continent")
modele_vif_corrige <- lm(reformulate(variables_vif_corrigees, response = "burn_area_hectares"),
                         data = ml_data)

aliases_restants <- alias(modele_vif_corrige)
if (is.null(aliases_restants$Complete)) {
  print("Aucune dependance lineaire exacte detectee.")
} else {
  print(aliases_restants$Complete)   # region_name et climate_zone restent lies
}

# ==========================================
# 8. VIF des variables numeriques seules
# ==========================================
# Remarque (ajoutee lors de la relecture, voir eda/04_relationships_and_leakage.md) :
#  - latitude sert de reponse du modele auxiliaire, donc elle n'a pas de VIF ici ;
#  - day_of_year n'est pas dans cette liste. Avec month ET day_of_year, les deux
#    VIF valent environ 103 (eda/make_figures.py les recalcule).
variables_vif_num <- c(
  "latitude", "longitude", "enso_phase", "climate_anomaly_year",
  "air_temp_celsius", "relative_humidity_pct", "wind_speed_kmh", "year", "month"
)

donnees_vif_num <- ml_data[, variables_vif_num]
modele_vif_num <- lm(latitude ~ ., data = donnees_vif_num)
resultats_vif_num <- car::vif(modele_vif_num)
round(resultats_vif_num, 2)
