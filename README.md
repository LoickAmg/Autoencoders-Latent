# 🧩 Autoencoders & Latent Space

Exploration de la réduction de dimensionnalité via autoencodeurs RNN (texte) et convolutifs (image), plus un agent multimodal fonctionnel capable de traduire entre image, texte et audio via un espace latent partagé.

---

## 📁 Structure

```
Autoencoders-Latent/
├── src/
│   ├── text_autoencoder.py    # RNN Autoencoder + K-Means clustering
│   ├── image_autoencoder.py   # Conv Autoencoder sur mini-ImageNet (CIFAR-10)
│   ├── multimodal_agent.py    # Agent Image↔Texte↔Audio (placeholder → fonctionnel)
│   └── utils.py
├── notebooks/                 # TPs originaux
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/TON_USERNAME/Autoencoders-Latent.git
cd Autoencoders-Latent
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Autoencodeur texte + clustering (TP1 dim=4 vs TP2 dim=9)
python -m src.text_autoencoder

# Autoencodeur image (mini-ImageNet, 3 epochs, dim latente = 128)
python -m src.image_autoencoder --epochs 3 --latent-dim 128 --samples 2500

# Agent multimodal — test toutes les combinaisons (image→text, text→image, audio→text)
python -m src.multimodal_agent
```

---

## 🧠 Concepts clés

| Module | Concept | Expérience |
|---|---|---|
| `text_autoencoder.py` | Espace latent RNN | dim=4 vs dim=9 → impact sur le clustering |
| `image_autoencoder.py` | Compression convolutive | 3×64×64 → vecteur 128 → 3×64×64 |
| `multimodal_agent.py` | Espace partagé | Image / Texte / Audio → même z → modalité cible |

Le module multimodal transforme les `...` du notebook théorique en **architectures fonctionnelles** testables immédiatement.

---

## 🔗 Liens

- Part of the **ARK-Brain** ecosystem
- Base vers un futur **Dynamic Model Router** + **RAG pipeline**
