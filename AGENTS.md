# AGENTS.md — DS-AI Workflow

Este repositório segue a arquitetura **DS-AI Workflow** (fluxo híbrido Humano + IA para Ciência de Dados, EDA e ML).

## Regras e Skills obrigatórias
Antes de editar código ou notebooks, leia:
- **Regras do projeto (Medalhão leve, anti-leakage, rigor experimental):** [`.agents/rules/ds-workflow.md`](.agents/rules/ds-workflow.md)
- **Fluxo de notebooks (Jupytext `py:percent`, visualizações auditáveis em texto, `read_outputs.py`, `profile_data.py`):** [`.agents/skills/jupytext-notebooks/SKILL.md`](.agents/skills/jupytext-notebooks/SKILL.md)

## Diretrizes rápidas
- **Nunca edite `.ipynb` diretamente** quando existir `.py` pareado: edite o `.py` e sincronize com `uv run jupytext --sync <arquivo.py>`.
- **Leia saídas de notebooks em texto limpo** usando `uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py <arquivo.ipynb>` (evite ler JSON/base64 bruto).
- **Lógica reutilizável** vai em `src/ds_workflow/` coberta por testes em `tests/`; notebooks em `notebooks/` permanecem finos.

## Comandos padrão (`uv`)

```bash
uv sync
uv run ruff check
uv run pytest -v
```
