"""Configurações do projeto: caminhos, semente e constantes."""
from pathlib import Path

# Caminhos (relativos à raiz do projeto)
RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "raw" / "heart_disease_balanceado.csv"
PASTA_RESULTADOS = RAIZ / "resultados"
PASTA_FIGURAS = PASTA_RESULTADOS / "figuras"
PASTA_TABELAS = PASTA_RESULTADOS / "tabelas"

# Reprodutibilidade
SEMENTE = 42
N_FOLDS = 5

# Dados
ALVO = "HeartDiseaseorAttack"  # 1 = já teve doença coronariana ou infarto

# Classificação: probabilidade de doença >= LIMIAR vira classe 1 (doente)
LIMIAR = 0.5

# Cenário B: mulheres com 50 anos ou mais (ver dicionário de dados)
SEXO_FEMININO = 0     # Sex: 0 = feminino, 1 = masculino
IDADE_MIN = 7         # Age 7 = 50 a 54 anos
FRACAO_TESTE_B = 0.30 # 30% do grupo vira o teste fixo
