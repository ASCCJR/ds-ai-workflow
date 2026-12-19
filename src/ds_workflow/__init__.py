"""DS-AI Workflow: pacote base para projetos de Ciência de Dados com fluxo Humano + IA."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

__all__ = ["DATA_DIR", "EXPERIMENTS_DIR", "PROJECT_ROOT"]
