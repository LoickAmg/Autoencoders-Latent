"""
utils.py — Utilitaires partagés : device detection, logging, téléchargement.
"""
import logging
import torch
from pathlib import Path

# ── Logging ──────────────────────────────────────────────────────────────────
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Retourne un logger formaté avec horodatage."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ── Device ───────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    """
    Détecte automatiquement le meilleur device disponible.
    Priorité : CUDA > MPS (Apple Silicon) > CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Dossiers ─────────────────────────────────────────────────────────────────
def ensure_dirs(*paths: str) -> None:
    """Crée les dossiers passés en argument s'ils n'existent pas."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


# ── CSV helpers ───────────────────────────────────────────────────────────────
import pandas as pd

def save_results(data: dict, filepath: str = "results.csv") -> None:
    """Sauvegarde un dictionnaire {topic: content} dans un CSV."""
    df = pd.DataFrame(data.items(), columns=["Topic", "Content"])
    df.to_csv(filepath, index=False, encoding="utf-8")
    logging.getLogger(__name__).info("Résultats sauvegardés → %s", filepath)
