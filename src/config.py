"""
config.py
---------
One place for every path and constant the project uses, so nothing is
"hard-coded" in the middle of the modelling code.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_JSON = DATA_DIR / "raw" / "shampoo_formulations.json"
BASF_CSV = DATA_DIR / "BASF_Surfactants_Information.csv"
REFERENCE_CSV = DATA_DIR / "ingredient_reference.csv"
COSTS_CSV = DATA_DIR / "ingredient_costs.csv"

MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TEMPLATE_DIR = ROOT / "templates"

MODEL_BUNDLE = MODELS_DIR / "shampoo_models.joblib"

# ---------------------------------------------------------- ingredients
# The 18 BASF ingredients used in the dataset (Chitre et al., Sci. Data 2024).
# Every formulation = 2 surfactants + 1 polymer + 1 thickener + water.
SURFACTANTS = [
    "Texapon SB 3 KC", "Plantapon ACG 50", "Plantapon LC 7", "Plantacare 818",
    "Plantacare 2000", "Dehyton MC", "Dehyton PK 45", "Dehyton ML",
    "Dehyton AB 30", "Plantapon Amino SCG-L", "Plantapon Amino KG-L",
    "Dehyquart A-CA",
]
POLYMERS = ["Luviquat Excellence", "Dehyquart CC6", "Dehyquart CC7 Benz", "Salcare Super 7"]
THICKENERS = ["Arlypon F", "Arlypon TT"]
INGREDIENTS = SURFACTANTS + POLYMERS + THICKENERS

# -------------------------------------------------------------- targets
# Viscosity is a curve (it changes with shear rate). We model the value at one
# fixed, practically meaningful shear rate so there is one clear number.
VISCOSITY_SHEAR_RATE = 10.0          # 1/s
VISCOSITY_FLOOR = 0.1                # mPa.s, guards against negative sensor readings

RANDOM_STATE = 42
N_CV_FOLDS = 5
