# ML-Heart-Disease

Trabalho final de Introdução à Inteligência Artificial (UFMA, 2026.2): comparação entre **KNN** (baseline) e **XGBoost** (algoritmo sorteado) no dataset *Heart Disease Health Indicators* (BRFSS 2015, versão balanceada), com o **Cenário B** (generalização para mulheres com 50 anos ou mais).

## Estrutura

```
data/raw/heart_disease_balanceado.csv   # dataset (baixar do Google Classroom)
src/config.py                           # caminhos, semente, limiar, constantes
src/data.py                             # leitura, separação X/y, máscara do grupo
src/models.py                           # KNN (com StandardScaler) e XGBoost
src/evaluate.py                         # validação cruzada, métricas, ROC, matrizes
src/run_explore.py                      # exploração inicial
src/run_common.py                       # parte comum: CV KNN x XGBoost
src/run_false_negatives.py              # falsos negativos: perfil, subgrupos, casos difíceis, limiar
src/run_scenario_b.py                   # Cenário B: modelos A e B e por que diferem
resultados/                             # tabelas e figuras geradas (fora do git)
```

## Como executar

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.run_explore
python -m src.run_common
python -m src.run_false_negatives
python -m src.run_scenario_b
```

Execute sempre da raiz do projeto (por causa dos imports `src.*`).

## Decisões principais

- Semente fixa (`SEMENTE = 42`) e `StratifiedKFold` de 5 folds: os dois algoritmos usam exatamente as mesmas partições. O laço da validação cruzada está explícito em `validacao_cruzada` (`src/evaluate.py`): cada modelo é treinado uma vez por fold.
- KNN com `StandardScaler` (distância sensível à escala); XGBoost sem escalonamento (árvores não dependem dela).
- Probabilidade de doença `>= 0.5` (`LIMIAR`) vira classe 1, em todos os scripts.
- Cenário B: grupo = `Sex = 0` e `Age >= 7` (50 anos ou mais), 30% do grupo como teste fixo. Gera também a curva ROC dos modelos A e B de cada algoritmo.
