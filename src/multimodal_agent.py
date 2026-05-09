"""
multimodal_agent.py — Agent multimodal fonctionnel (Image ↔ Texte ↔ Audio).
Source : apprentissage_multimodal.ipynb

Transformation : le notebook original avait des `...` comme placeholders.
Ce fichier les remplace par des architectures simples mais FONCTIONNELLES.

Flux :
  Modalité d'entrée (image | texte | audio) → Encodeur → Projection → z partagé → Décodeur → Modalité cible
"""
import logging
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn

from src.utils import get_device, get_logger

logger = get_logger(__name__)

# ── Dimensions par défaut ─────────────────────────────────────────────────────
IMG_CHANNELS      = 3
IMG_SIZE          = 64
TEXT_VOCAB_SIZE   = 5000
TEXT_EMBED_DIM    = 128
TEXT_SEQ_LEN      = 32
AUDIO_FREQ_BINS   = 64   # Spectrogramme : fréquences × temps
AUDIO_TIME_FRAMES = 64

# Dimensions des features brutes avant projection
IMG_FEAT_DIM   = 512
TEXT_FEAT_DIM  = 768
AUDIO_FEAT_DIM = 256

ModalityType = Literal["image", "text", "audio"]


# ══════════════════════════════════════════════════════════════════════════════
# Encodeurs spécialisés
# ══════════════════════════════════════════════════════════════════════════════

class ImageEncoder(nn.Module):
    """Mini-CNN : (3, 64, 64) → vecteur de dimension IMG_FEAT_DIM."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),  # → (32, 32, 32)
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # → (64, 16, 16)
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),# → (128, 8, 8)
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, IMG_FEAT_DIM),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TextEncoder(nn.Module):
    """Embedding + GRU : (B, seq_len) → vecteur de dimension TEXT_FEAT_DIM."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(TEXT_VOCAB_SIZE, TEXT_EMBED_DIM)
        self.gru = nn.GRU(TEXT_EMBED_DIM, TEXT_FEAT_DIM, batch_first=True)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        _, hidden = self.gru(emb)
        return hidden.squeeze(0)  # (B, TEXT_FEAT_DIM)


class AudioEncoder(nn.Module):
    """Mini-CNN sur spectrogramme : (1, 64, 64) → vecteur de dimension AUDIO_FEAT_DIM."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # → (16, 32, 32)
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # → (32, 16, 16)
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, AUDIO_FEAT_DIM),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
# Décodeurs spécialisés
# ══════════════════════════════════════════════════════════════════════════════

class ImageDecoder(nn.Module):
    """z → image reconstruite (3, 64, 64)."""
    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 8 * 8)
        self.net = nn.Sequential(
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(self.fc(z))


class TextDecoder(nn.Module):
    """z → logits sur le vocabulaire (B, seq_len, vocab_size)."""
    def __init__(self, latent_dim: int, seq_len: int = TEXT_SEQ_LEN):
        super().__init__()
        self.seq_len = seq_len
        self.fc_in = nn.Linear(latent_dim, TEXT_EMBED_DIM)
        self.gru = nn.GRU(TEXT_EMBED_DIM, TEXT_EMBED_DIM, batch_first=True)
        self.fc_out = nn.Linear(TEXT_EMBED_DIM, TEXT_VOCAB_SIZE)
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(z).unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.gru(x)
        return self.fc_out(out)  # (B, seq_len, vocab_size)


class AudioDecoder(nn.Module):
    """z → spectrogramme reconstruit (1, 64, 64)."""
    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 32 * 16 * 16)
        self.net = nn.Sequential(
            nn.Unflatten(1, (32, 16, 16)),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(self.fc(z))


# ══════════════════════════════════════════════════════════════════════════════
# Agent Multimodal complet
# ══════════════════════════════════════════════════════════════════════════════

class MultimodalAgent(nn.Module):
    """
    Agent multimodal capable de traduire entre modalités via un espace latent partagé.

    Exemple d'usage :
        - Entrée image → sortie texte (image captioning)
        - Entrée texte → sortie image (text-to-image rudimentaire)
        - Entrée audio → sortie texte (transcription)

    Args:
        latent_dim: Dimension de l'espace latent partagé.
    """

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

        # ── Encodeurs ──────────────────────────────────────────────────────────
        self.image_encoder = ImageEncoder()
        self.text_encoder  = TextEncoder()
        self.audio_encoder = AudioEncoder()

        # ── Projections vers l'espace partagé ─────────────────────────────────
        self.image_proj = nn.Linear(IMG_FEAT_DIM,   latent_dim)
        self.text_proj  = nn.Linear(TEXT_FEAT_DIM,  latent_dim)
        self.audio_proj = nn.Linear(AUDIO_FEAT_DIM, latent_dim)

        # ── Décodeurs ─────────────────────────────────────────────────────────
        self.image_decoder = ImageDecoder(latent_dim)
        self.text_decoder  = TextDecoder(latent_dim)
        self.audio_decoder = AudioDecoder(latent_dim)

        logger.info("MultimodalAgent initialisé — espace latent : %d", latent_dim)

    def encode(
        self,
        image: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode la modalité disponible vers l'espace latent partagé z.

        Args:
            image: Tensor (B, 3, 64, 64). Priorité 1.
            text:  Tensor (B, seq_len) de token ids. Priorité 2.
            audio: Tensor (B, 1, 64, 64) spectrogramme. Priorité 3.

        Returns:
            Vecteur latent z (B, latent_dim).

        Raises:
            ValueError: Si aucune modalité n'est fournie.
        """
        if image is not None:
            return self.image_proj(self.image_encoder(image))
        if text is not None:
            return self.text_proj(self.text_encoder(text))
        if audio is not None:
            return self.audio_proj(self.audio_encoder(audio))
        raise ValueError("Au moins une modalité (image, text, audio) doit être fournie.")

    def decode(self, z: torch.Tensor, target: ModalityType) -> torch.Tensor:
        """
        Décode z vers la modalité cible.

        Args:
            z: Vecteur latent (B, latent_dim).
            target: Modalité cible : ``"image"`` | ``"text"`` | ``"audio"``.

        Returns:
            Tenseur reconstruit dans la modalité cible.
        """
        if target == "image":
            return self.image_decoder(z)
        if target == "text":
            return self.text_decoder(z)
        if target == "audio":
            return self.audio_decoder(z)
        raise ValueError(f"Modalité cible inconnue : {target}")

    def forward(
        self,
        image: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        target_modality: ModalityType = "text",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Passe avant complète : encode l'entrée, décode vers la modalité cible.

        Returns:
            Tuple (sortie_décodée, vecteur_latent_z).
        """
        z = self.encode(image=image, text=text, audio=audio)
        out = self.decode(z, target=target_modality)
        return out, z


# ── CLI de démonstration ──────────────────────────────────────────────────────
if __name__ == "__main__":
    device = get_device()
    model = MultimodalAgent(latent_dim=64).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"Paramètres totaux : {total / 1e6:.2f} M\n")

    B = 2  # Batch size

    # Test 1 : Image → Texte
    fake_image = torch.rand(B, 3, 64, 64).to(device)
    out, z = model(image=fake_image, target_modality="text")
    print(f"Image ({fake_image.shape}) → Texte ({out.shape})  | z : {z.shape}")

    # Test 2 : Texte → Image
    fake_text = torch.randint(0, TEXT_VOCAB_SIZE, (B, TEXT_SEQ_LEN)).to(device)
    out, z = model(text=fake_text, target_modality="image")
    print(f"Texte ({fake_text.shape}) → Image ({out.shape})  | z : {z.shape}")

    # Test 3 : Audio → Texte
    fake_audio = torch.rand(B, 1, 64, 64).to(device)
    out, z = model(audio=fake_audio, target_modality="text")
    print(f"Audio ({fake_audio.shape}) → Texte ({out.shape})  | z : {z.shape}")
