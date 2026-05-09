"""
text_autoencoder.py — Autoencodeur RNN textuel + clustering de l'espace latent.
Source : Autoencodeurs_RNN.ipynb + Analyse_Evolution.ipynb

Flux :
  Phrase (tokens) → Embedding → Encodeur RNN → Vecteur latent z → Décodeur RNN → Mots reconstruits
  Le vecteur z est ensuite utilisé pour clustériser des phrases par thème.
"""
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

from src.utils import get_device, get_logger

os.environ["OMP_NUM_THREADS"] = "1"  # Évite le memory leak KMeans sur Windows
logger = get_logger(__name__)


class TextAutoencoder(nn.Module):
    """
    Autoencodeur RNN pour phrases symboliques.

    Architecture :
        Embedding → RNN Encodeur → espace latent z → RNN Décodeur → Linear(vocab)

    Args:
        vocab_size: Taille du vocabulaire.
        embed_dim: Dimension des embeddings de mots.
        latent_dim: Dimension de l'espace latent (vecteur de compression).
    """

    def __init__(self, vocab_size: int, embed_dim: int, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim

        # Couche 1 : mots → vecteurs denses
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Couche 2 : ENCODEUR — lit la séquence, produit le vecteur latent (hidden state final)
        self.encoder_rnn = nn.RNN(embed_dim, latent_dim, batch_first=True)

        # Couche 3 : DÉCODEUR — reconstruit à partir de z répété
        self.decoder_rnn = nn.RNN(latent_dim, embed_dim, batch_first=True)
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Passe avant : encode et décode la séquence.

        Args:
            x: Tensor (batch, seq_len) d'identifiants de tokens.

        Returns:
            Tuple (logits, embeddings_latents) où logits a la shape (batch, seq_len, vocab_size)
            et embeddings_latents a la shape (batch, latent_dim).
        """
        embedded = self.embedding(x)                             # (B, L, embed_dim)
        _, hidden = self.encoder_rnn(embedded)                   # hidden : (1, B, latent_dim)

        # On répète z pour chaque pas de temps du décodeur
        repeated = hidden.permute(1, 0, 2).repeat(1, x.size(1), 1)  # (B, L, latent_dim)
        decoded, _ = self.decoder_rnn(repeated)                  # (B, L, embed_dim)
        logits = self.fc_out(decoded)                            # (B, L, vocab_size)

        return logits, hidden.squeeze(0)                         # embeddings : (B, latent_dim)


# ══════════════════════════════════════════════════════════════════════════════
# Clustering de l'espace latent
# ══════════════════════════════════════════════════════════════════════════════

class LatentSpaceClustering:
    """
    Extrait les représentations latentes d'un TextAutoencoder et les clustérise.

    Args:
        vocab_size: Taille du vocabulaire.
        embed_dim: Dimension des embeddings.
        device: Device PyTorch (auto-détecté si None).
    """

    def __init__(self, vocab_size: int = 1000, embed_dim: int = 16, device: Optional[torch.device] = None):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.device = device or get_device()

    def extract_embeddings(
        self,
        sentences: torch.Tensor,
        latent_dim: int,
        model: Optional[TextAutoencoder] = None,
    ) -> np.ndarray:
        """
        Encode les phrases et retourne les vecteurs latents.

        Args:
            sentences: Tensor (n_phrases, seq_len) de tokens.
            latent_dim: Dimension du vecteur latent.
            model: Modèle préentraîné (créé avec des poids aléatoires si None).

        Returns:
            Numpy array (n_phrases, latent_dim).
        """
        if model is None:
            model = TextAutoencoder(self.vocab_size, self.embed_dim, latent_dim).to(self.device)
        model.eval()
        with torch.no_grad():
            _, embeddings = model(sentences.to(self.device))
        return embeddings.cpu().numpy()

    def cluster(
        self,
        embeddings: np.ndarray,
        n_clusters: int = 2,
        random_state: int = 42,
    ) -> np.ndarray:
        """
        Applique K-Means sur les embeddings latents.

        Args:
            embeddings: Array (n, latent_dim).
            n_clusters: Nombre de groupes.
            random_state: Graine aléatoire pour la reproductibilité.

        Returns:
            Labels de cluster pour chaque phrase.
        """
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
        labels = km.fit_predict(embeddings)
        return labels

    def compare_latent_dims(
        self,
        sentences: torch.Tensor,
        dims: List[int],
        n_clusters: int = 2,
    ) -> Dict[int, np.ndarray]:
        """
        Compare le clustering pour différentes dimensions latentes (TP1 vs TP2).

        Args:
            sentences: Tensor (n_phrases, seq_len) de tokens.
            dims: Liste de dimensions latentes à tester.
            n_clusters: Nombre de groupes K-Means.

        Returns:
            Dict {latent_dim: cluster_labels}.
        """
        results: Dict[int, np.ndarray] = {}
        for dim in dims:
            logger.info("─── Dimension latente = %d ───", dim)
            emb = self.extract_embeddings(sentences, dim)
            labels = self.cluster(emb, n_clusters=n_clusters)
            results[dim] = labels
            print(f"\n--- Clustering avec dimension latente = {dim} ---")
            for i, c in enumerate(labels):
                print(f"  Phrase {i} → Groupe {c}")
        return results


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    VOCAB_SIZE, EMBED_DIM, N_PHRASES, SEQ_LEN = 1000, 16, 10, 5

    # Simulation : 10 phrases de 5 tokens aléatoires
    phrases = torch.randint(0, VOCAB_SIZE, (N_PHRASES, SEQ_LEN))

    clustering = LatentSpaceClustering(vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM)
    # Compare TP1 (dim=4) vs TP2 (dim=9) — reproduit les deux TPs en un appel
    clustering.compare_latent_dims(phrases, dims=[4, 9])
