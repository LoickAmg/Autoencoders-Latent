"""
image_autoencoder.py — Autoencodeur convolutif sur images (simulation mini-ImageNet via CIFAR-10).
Source : autoencodeur_evolutif_imagenet.ipynb

Flux :
  Image (3, 64, 64) → Conv2d × 2 → Flatten → z (latent_dim) → Linear → Unflatten → ConvTranspose2d × 2 → Image reconstruite
"""
import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.utils import get_device, get_logger

logger = get_logger(__name__)


class ConvAutoencoder(nn.Module):
    """
    Autoencodeur convolutif pour images 64×64 RGB.

    Architecture :
        ENCODEUR : Conv2d(3→16) → ReLU → Conv2d(16→32) → ReLU → Flatten → Linear(latent_dim)
        DÉCODEUR : Linear → Unflatten → ConvTranspose2d(32→16) → ReLU → ConvTranspose2d(16→3) → Sigmoid

    Args:
        latent_dim: Taille du vecteur de compression (ex : 128 = résumé compact de l'image).
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        # ── ENCODEUR ──────────────────────────────────────────────────────────
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),  # (3,64,64) → (16,32,32)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # (16,32,32) → (32,16,16)
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, latent_dim),                  # → vecteur latent
        )

        # ── DÉCODEUR ──────────────────────────────────────────────────────────
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32 * 16 * 16),
            nn.Unflatten(1, (32, 16, 16)),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  # (32,16,16) → (16,32,32)
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),   # (16,32,32) → (3,64,64)
            nn.Sigmoid(),  # Valeurs de pixels ∈ [0, 1]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Passe avant : encode puis décode l'image.

        Args:
            x: Batch d'images (batch, 3, 64, 64).

        Returns:
            Tuple (image_reconstruite, vecteur_latent).
        """
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent


# ══════════════════════════════════════════════════════════════════════════════
# Dataset & DataLoader (simulation mini-ImageNet via CIFAR-10)
# ══════════════════════════════════════════════════════════════════════════════

def get_mini_imagenet_loader(
    n_samples: int = 2500,
    batch_size: int = 32,
    image_size: int = 64,
    data_dir: str = "./data",
) -> DataLoader:
    """
    Simule un mini-ImageNet en sous-échantillonnant CIFAR-10.

    Args:
        n_samples: Nombre d'images à garder (sur 50 000).
        batch_size: Taille de batch.
        image_size: Résolution cible (resize).
        data_dir: Dossier de téléchargement des données.

    Returns:
        DataLoader prêt à l'emploi.
    """
    try:
        import torchvision
        import torchvision.transforms as T
    except ImportError as e:
        raise ImportError("torchvision est requis : pip install torchvision") from e

    transform = T.Compose([T.Resize((image_size, image_size)), T.ToTensor()])
    full_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)

    indices = np.random.choice(len(full_dataset), min(n_samples, len(full_dataset)), replace=False)
    sampled = Subset(full_dataset, indices)
    logger.info("Mini-ImageNet : %d images @ %dx%d", len(sampled), image_size, image_size)
    return DataLoader(sampled, batch_size=batch_size, shuffle=True)


# ══════════════════════════════════════════════════════════════════════════════
# Entraînement rapide
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: ConvAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Entraîne le modèle sur un epoch et retourne la loss moyenne.

    Args:
        model: Modèle ConvAutoencoder.
        loader: DataLoader d'images.
        optimizer: Optimiseur PyTorch.
        device: Device cible.

    Returns:
        Loss MSE moyenne sur l'epoch.
    """
    model.train()
    criterion = nn.MSELoss()
    total_loss = 0.0

    for images, _ in loader:
        images = images.to(device)
        optimizer.zero_grad()
        reconstructed, _ = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    logger.info("Loss MSE epoch : %.6f", avg_loss)
    return avg_loss


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Autoencodeur convolutif (mini-ImageNet)")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=2500)
    args = parser.parse_args()

    device = get_device()
    logger.info("Device : %s", device)

    loader = get_mini_imagenet_loader(n_samples=args.samples)
    model = ConvAutoencoder(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    logger.info("Architecture :\n%s", model)
    logger.info("Paramètres : %.2f M", sum(p.numel() for p in model.parameters()) / 1e6)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, device)
        print(f"Epoch {epoch}/{args.epochs} — Loss : {loss:.6f}")

    # Test sur un batch
    model.eval()
    images, _ = next(iter(loader))
    with torch.no_grad():
        recon, latent = model(images.to(device))
    print(f"\nImage originale : {images.shape}")
    print(f"Image reconstruite : {recon.shape}")
    print(f"Vecteur latent : {latent.shape}")
