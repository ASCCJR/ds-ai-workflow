<p align="center">
  <img src="assets/banner.png" alt="DS-AI Workflow — Human + AI Data Science Architecture" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?style=flat-square&logo=astral&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/Notebooks-Jupytext%20py%3Apercent-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupytext">
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest">
  <a href="https://github.com/ASCCJR/ds-ai-workflow/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ASCCJR/ds-ai-workflow/ci.yml?style=flat-square&label=CI" alt="CI"></a>
</p>

<h3 align="center">Template para projetos de Ciência de Dados, EDA e Machine Learning com fluxo híbrido Humano + IA</h3>

<p align="center">
  Notebooks visuais e organizados para leitura humana • Código limpo, testável e auditável em texto para agentes de IA • Arquitetura Medalhão leve com fronteira explícita anti-leakage.
</p>

---

## O problema que este template resolve

Em projetos de Ciência de Dados assistidos por IA, existe um atrito clássico:

- **Para humanos**, notebooks `.ipynb` são ótimos: narrativa clara, células organizadas e gráficos visuais.
- **Para agentes de IA**, editar `.ipynb` diretamente é lento e propenso a erros (JSON com escapes, metadados ruidosos e imagens em base64 que consomem milhares de tokens), além de interpretar valores exatos a partir de imagens de gráficos ser impreciso.
- **Em projetos de ML**, manter lógica de ETL e treino solta em notebooks gera duplicação, estado oculto e risco alto de *data leakage*.

O **DS-AI Workflow** resolve esses três pontos com uma arquitetura enxuta e pronta para uso.

---

## Arquitetura do fluxo

```mermaid
flowchart LR
    B["data/bronze/<br/>Bruto imutável"] --> S["data/silver/<br/>Limpo e tipado (Parquet)<br/>(linha a linha, sem stats globais)"]
    S --> G["data/gold/<br/>Tabela analítica / point-in-time"]
    G --> SP["src/ds_workflow/features.py<br/>Split treino/val + Pipeline<br/>(fit SOMENTE no treino)"]
    SP --> TR["src/ds_workflow/train.py"]
    TR --> EXP["experiments/runs.jsonl<br/>Histórico estruturado"]

    S -.->|"EDA"| NB["notebooks/ (.py ↔ .ipynb)<br/>Pareados via Jupytext"]
    EXP -.->|"Avaliação"| NB
    NB --> VIZ["src/ds_workflow/viz.py<br/>Gráfico + Descrição + Tabela"]
    VIZ --> AUD["scripts/read_outputs.py<br/>Auditoria limpa pela IA<br/>(sem JSON/base64)"]
```

---

## Por que cada decisão existe

| Decisão | Motivação prática |
| :--- | :--- |
| **Jupytext (`py:percent` ↔ `.ipynb`)** | A IA edita apenas `.py` (diff limpo no Git, zero erro de JSON); o humano visualiza e apresenta o `.ipynb` com gráficos. |
| **Visualizações auditáveis em texto (`src/ds_workflow/viz.py`)** | Cada helper gera **gráfico + resumo calculado + tabela** da mesma agregação na mesma célula — o humano lê o gráfico e a IA audita os números exatos. |
| **`scripts/read_outputs.py`** | Lê saídas de `.ipynb` sem carregar JSON nem base64, limpa ANSI do Colab, mostra contexto por célula e sinaliza `[AVISO]` se um gráfico não tiver descrição em texto. |
| **`scripts/profile_data.py`** | Perfila CSV/Parquet pelo terminal em segundos (`shape`, nulos, duplicatas, alertas de coluna constante/ID e balanço do alvo) antes mesmo de abrir notebook. |
| **Medalhão leve + fronteira anti-leakage** | `bronze/` é imutável; `silver/` faz só limpeza determinística linha a linha; `gold/` faz agregações *point-in-time*. Imputação, scaling e encoding ficam no `Pipeline` (`fit` apenas no treino). |
| **`src/` testável + `notebooks/` finos** | Lógica reutilizável vai em `src/ds_workflow/` coberta por `pytest`; notebooks só importam de `src/`, geram figuras e contam a narrativa das etapas do CRISP-DM. |
| **`experiments/runs.jsonl` + guards de rigor** | 1 linha JSON por experimento com `split_role` (`cv`/`validation`/`held_out`) e orçamento de `held_out`, checagem de *group leakage*, comparação pareada com IC (`compare_paired_scores`) e teste de permutação de rótulos. |
| **`uv` + `pyproject.toml`** | Ambiente reproduzível em segundos no Windows, Linux e macOS, sem depender de Python global no `PATH`. |

---

## Escopo honesto (quando simplificar)

Este template foi desenhado para **evitar over-engineering**:

- **Dataset simples (1 único CSV limpo)?** Pule `etl.py` (`silver/` e `gold/` ficam vazias) e leia direto de `data/bronze/` no `01_eda.py` e no treino.
- **Dados tabulares que cabem no PC?** Execute localmente com `uv` (mais rápido e sem fricção de filesystem remoto). Deixe o Google Colab para cargas que realmente precisem de GPU.
- **Projeto cresceu para dezenas de experimentos em equipe?** Substitua `experiments/runs.jsonl` por MLflow ou Weights & Biases mantendo o restante da estrutura intacto.

---

## Estrutura do repositório

```text
ds-ai-workflow/
├── assets/
│   └── banner.png                          # Capa do README
├── .github/
│   └── workflows/
│       └── ci.yml                          # GitHub Actions CI (uv sync, ruff e pytest)
├── .agents/
│   ├── rules/
│   │   └── ds-workflow.md                  # Regras curtas (anti-leakage, Medalhão, src/ vs notebooks/)
│   └── skills/
│       └── jupytext-notebooks/
│           ├── SKILL.md                    # Procedimento Jupytext + visualizações auditáveis + Colab/uv
│           └── scripts/
│               ├── read_outputs.py         # Auditoria limpa de saídas de .ipynb
│               └── profile_data.py         # Perfilamento rápido de CSV/Parquet
├── data/
│   ├── bronze/                             # Dados brutos imutáveis (.gitignore)
│   ├── silver/                             # Dados limpos em Parquet (.gitignore)
│   └── gold/                               # Tabela analítica/modelagem em Parquet (.gitignore)
├── experiments/                            # Histórico de rodadas (`runs.jsonl`) e predições
├── notebooks/
│   ├── 01_eda.py / 01_eda.ipynb            # EDA fina pareada via Jupytext
│   └── 02_evaluation.py / 02_evaluation.ipynb
├── src/
│   └── ds_workflow/
│       ├── etl.py                          # Template determinístico Bronze -> Silver -> Gold
│       ├── features.py                     # ColumnTransformer anti-leakage
│       ├── train.py                        # Treino base, métricas centralizadas e null check de permutação
│       ├── experiments.py                  # `runs.jsonl`, budget de `held_out`, group leakage e IC pareado
│       └── viz.py                          # Visualizações auditáveis (gráfico + resumo + tabela)
├── tests/
│   └── test_workflow.py                    # Testes de determinismo, anti-leakage (quebra deliberada) e scripts
├── AGENTS.md                               # Ponteiro universal para agentes de IA (Antigravity, Codex, Cursor, etc.)
├── pyproject.toml
├── .python-version
├── .gitattributes                          # Padroniza LF entre Windows local e Colab/Linux
├── .env.example
└── .gitignore
```

---

## Como começar

### 1. Instalar dependências e validar o ambiente

```bash
uv sync
uv run pytest -v
```

### 2. Fluxo no dia a dia

```bash
# 1) Perfilar um dataset novo em data/bronze/ sem abrir notebook
uv run .agents/skills/jupytext-notebooks/scripts/profile_data.py data/bronze/seu_arquivo.csv --target seu_alvo

# 2) Sincronizar alterações entre .py e .ipynb (preservando outputs existentes)
uv run jupytext --sync notebooks/01_eda.py

# 3) Executar um notebook localmente em kernel limpo
uv run jupytext --from py:percent --to notebook --set-kernel python3 --execute notebooks/01_eda.py

# 4) Auditar outputs, tracebacks e detectar gráficos sem descrição textual
uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/01_eda.ipynb
```

### 3. Exemplo de visualização auditável em texto (gráfico + resumo + tabela)

Em `notebooks/01_eda.py`, uma única chamada de `src/ds_workflow/viz.py` gera o gráfico visual **e** a descrição calculada + tabela no mesmo output:

```python
from ds_workflow.viz import plot_rate_by_category

_ = plot_rate_by_category(df, category_col="contract_type", target_col="churn")
```

Quando a IA roda `read_outputs.py`, ela não vê o base64 da imagem — vê apenas o essencial:

```text
=== Célula 3 [exec: 2] | Tipo de contrato vs. Churn :: _ = plot_rate_by_category( ===
[Mídia: image/png]
**Descrição calculada (contract_type vs. churn):** Em `n=800` registros válidos ...
contract_type    n  eventos  taxa_%
       Mensal  416      168   40.38
        Anual  224       31   13.84
       Bienal  160        9    5.62
```

---

## Cases reais: refatorações ponta a ponta com o DS-AI Workflow

Dois projetos públicos foram migrados de notebooks monolíticos exploratórios para esta arquitetura — cobrindo tanto **Machine Learning supervisionado (anti-leakage + OOF/ROI)** quanto **EDA pesada com Arquitetura Medalhão real (Bronze → Silver → Gold)**:

### 1. Machine Learning e ROI — [One Bank Churn Prediction](https://github.com/ASCCJR/One_Bank_Churn_Prediction) ([PR #2](https://github.com/ASCCJR/One_Bank_Churn_Prediction/pull/2))

| Dimensão | Protótipo inicial (v1) | Após adoção do DS-AI Workflow (v2) |
| :--- | :--- | :--- |
| **Estrutura** | 1 notebook monolítico (1,36 MB, 94 células) | Pacote `src/` modular + 2 notebooks finos pareados (`py:percent` ↔ `.ipynb`) |
| **Auditoria pela IA (`read_outputs.py`)** | 18 gráficos sem descrição textual | **0 gráficos sem texto** (visualizações auditáveis via `viz.py`) |
| **Pré-processamento & SMOTE** | Sem `StandardScaler` + SMOTE fixo em todos os modelos | `StandardScaler` + benchmark com vs. sem SMOTE em `runs.jsonl` (`LogisticRegression` +3,8 p.p. em AUC; **XGBoost sem SMOTE** liderou com **0,8746 ROC-AUC / 0,7245 PR-AUC** no teste) |
| **Escolha de limiar e ROI** | Régua fixa `0.30` avaliada no teste | Otimização **OOF no treino** (`thr = 0.06`, ótimo de Bayes) + ROI na mesma base contábil (**+R$ 776,3k** irrestrito · **+R$ 622,8k / 892,8% ROI** em capacidade restrita) |
| **Reprodutibilidade & qualidade** | `requirements.txt` manual, zero testes | `pyproject.toml` + `uv` (Python 3.12), `pytest` (**5/5**) e `ruff` (**0 erros**) |

### 2. EDA e Arquitetura Medalhão — [Online Retail EDA](https://github.com/ASCCJR/Online_Retail_EDA) ([PR #1](https://github.com/ASCCJR/Online_Retail_EDA/pull/1))

| Dimensão | Protótipo inicial (v1) | Após adoção do DS-AI Workflow (v2) |
| :--- | :--- | :--- |
| **Estrutura e performance** | 1 notebook monolítico (2,56 MB, 99 células) lendo `.xlsx` via URL (~50 s) | **Bronze → Silver → 6 tabelas Gold em Parquet** via `calamine` (notebooks carregam 531k linhas em **< 0,2 s**) |
| **Qualidade de dados (`Silver`)** | Sem `drop_duplicates()`; filtro de `StockCode` ineficaz; 25% das vendas sem `CustomerID` descartadas | Remove **5.268 duplicatas**, **3.037 não-produtos** (`M`/`POST`/`DOT`/`D`/`BANK CHARGES`) e **1.058 `preço ≤ 0`**; preserva **£1,51M** de clientes convidados para receita global |
| **Integridade financeira e RFM** | Monetary bruto (incluía estornos de £245k minutos após a compra) + 24,5% em `"Outros"` | **Receita Bruta (£10,25M) vs. Estornos (-£475,9k) vs. Líquida (£9,77M)** + **RFM Líquido** determinístico (10 contas 100% estornadas excluídas; **Campeões: 29,8% geram 75,0% da receita**) |
| **Cobertura e auditoria (`read_outputs.py`)** | 19 gráficos sem texto; cancelamento por país e Market Basket pendentes | **0 gráficos sem texto**, todas as 6 perguntas respondidas (incluindo **Market Basket com lift até 22,9×**), `pytest` (**4/4**, 0 warnings) e `ruff` (**0 erros**) |

> O ganho mais visível do fluxo Humano + IA nos dois cases foi a **velocidade e precisão de auditoria**: em vez de inspecionar JSONs de 1,36–2,56 MB cheios de base64, o agente leu todos os outputs em texto limpo via `read_outputs.py`, diagnosticou pontos reais de engenharia/negócio e executou a migração com testes e visualizações sincronizados.
