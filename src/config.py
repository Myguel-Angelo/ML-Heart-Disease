from pathlib import Path

# Caminhos relativos
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data"/ "raw" / "heart_disease_balanceado.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Reproducibilidade
SEED = 42
N_SPLITS = 5

# Dados
TARGET = "HeartDiseaseorAttack"

# Cenário A:
SCENARIO_A_DROP = ["HighBP", "HighChol", "CholCheck", "Stroke", "Diabetes"]

# Cenário B:
SEX_FEMALE = 0
AGE_MIN_CODE = 7  # Age 7 = 50 a 54 anos (ver dicionário de dados)
SCENARIO_B_TEST_FRAC = 0.30

# Métricas da CV
SCORING = ["accuracy", "precision", "recall", "f1"]
