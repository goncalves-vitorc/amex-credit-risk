# Amex Credit Risk — Regras do Projeto

Competição: **American Express - Default Prediction**

## Escopo e Ambiente

- Trabalhar **exclusivamente** dentro de `amex-credit-risk/` (não alterar nada fora desta pasta).
- **Local:** Mac Intel com 16 GB de RAM. Desenvolver e validar usando amostras reduzidas em Parquet em `data/`.
- **Nuvem (Kaggle):** execução completa e submissão via kernel `vitorgoncalves/amex-credit-risk-baseline` (`kernel-metadata.json`).

## Amostragem e Validação (Prevenção de Data Leakage)

- **Sempre** fazer amostragem, split de treino/validação e cross-validation agrupando por `customer_ID` — **nunca** por linha.
- Preferir `StratifiedGroupKFold` ou `GroupKFold` (por `customer_ID`) para preservar a distribuição da variável alvo (`target`) entre folds sem vazar clientes entre treino e validação.
- Garantir que todas as agregações e features temporais de um cliente permaneçam contidas no mesmo fold/amostra.

## Memória e Desempenho (16 GB RAM)

- Priorizar **Polars** (preferindo `scan_parquet`/execução *lazy* e leitura seletiva de colunas) ou **Pandas** com arquivos **Parquet**.
- Usar tipos numéricos otimizados (`float32`, `int8`, `int16`, `category`/categóricos) sempre que possível para reduzir consumo de RAM.
- Evitar manter múltiplas cópias completas do dataset em memória; liberar objetos intermediários quando necessário e processar por lotes/partições ao lidar com o dataset completo.

## Métrica Oficial

- Avaliação pela métrica oficial da competição: média simples entre **Normalized Gini** e **Default Rate captured at 4%**:
  `score = 0.5 * (normalized_gini + default_rate_captured_at_4_pct)`
- Centralizar a implementação dessa métrica em `src/` e reutilizá-la de forma consistente em toda validação local e experimentos.

## Estrutura Modular (`src/`)

- Manter a lógica reutilizável organizada em módulos dentro de `src/` para facilitar a migração entre desenvolvimento local e execução na nuvem do Kaggle, por exemplo:
  - `src/config.py`: caminhos de dados e parâmetros (local vs. Kaggle).
  - `src/data.py`: carregamento, otimização de tipos e amostragem por `customer_ID`.
  - `src/features.py`: engenharia de features e agregações por cliente.
  - `src/metrics.py`: métrica oficial Amex (Normalized Gini + Default Rate @ 4%).
  - `src/validation.py`: geração de folds agrupados por `customer_ID`.
  - `src/train.py`: treinamento, avaliação e geração de submissão.
- Manter notebooks (como `notebook.ipynb`) enxutos, importando os módulos de `src/` sempre que possível.
