"""
models.py -- every model the project uses, in one place.

Both models take images as pixels in the range [0, 1] and return 2 scores
(logits): index 0 = FAKE, index 1 = REAL (ImageFolder sorts folder names
alphabetically, same as your minor project).

Taking [0, 1] pixels is important: attacks (Step 4) change pixels, so both
models must start from the same kind of input for a fair comparison.
"""
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================ data
def load_split(split):
    """Loads data_cifake/<split> as [0,1] tensors of size 3x32x32."""
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    return datasets.ImageFolder(str(Path(config.CIFAKE_DIR) / split), transform=tf)


def make_loader(dataset, shuffle=False, batch_size=None):
    """batch_size defaults to config.BATCH_SIZE; Step 2 passes the bigger FEATURE_BATCH_SIZE."""
    # num_workers=0 = simplest and safest on Windows
    return DataLoader(dataset, batch_size=batch_size or config.BATCH_SIZE,
                      shuffle=shuffle, num_workers=0)


# ============================================================ OLD model: CNN from the minor project
class CNN(nn.Module):
    """Exactly the same layers as the minor project's train.py."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class CNNWrapper(nn.Module):
    """Adds the minor project's normalisation INSIDE the model.
    Minor project used Normalize(0.5, 0.5): pixels [0,1] -> [-1,1]."""

    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn

    def forward(self, x):          # x in [0,1]
        return self.cnn((x - 0.5) / 0.5)


def load_cnn():
    cnn = CNN()
    cnn.load_state_dict(torch.load(config.CNN_WEIGHTS, map_location="cpu", weights_only=True))
    return CNNWrapper(cnn).to(DEVICE).eval()


# ============================================================ NEW model: CLIP + classifier
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPEncoder(nn.Module):
    """Frozen CLIP image encoder.  [0,1] pixels 32x32 -> 512 numbers (embedding).

    Inside: resize 32 -> 224, CLIP normalisation, CLIP vision transformer.
    CLIP weights are NEVER trained (frozen).
    """

    def __init__(self, arch=None, pretrained=None):
        """arch/pretrained default to config. Phase 3 passes a different backbone
        (e.g. "ViT-B-16-quickgelu") without disturbing the main pipeline."""
        super().__init__()
        clip_model, _, _ = open_clip.create_model_and_transforms(
            arch or config.CLIP_ARCH, pretrained=pretrained or config.CLIP_PRETRAINED)
        self.visual = clip_model.visual              # we only need the image part
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)                  # freeze
        self.eval()

    def forward(self, x):
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        return self.visual(x)                        # shape: (batch, 512)


def load_clip_encoder(arch=None, pretrained=None):
    return CLIPEncoder(arch, pretrained).to(DEVICE).eval()


class CLIPDetector(nn.Module):
    """CLIP encoder + the logistic-regression classifier from Step 3,
    joined into ONE PyTorch model so attacks can compute gradients through it."""

    def __init__(self, encoder, head_file):
        super().__init__()
        self.encoder = encoder
        h = np.load(head_file)                       # saved by Step 3
        w = torch.tensor(h["w"], dtype=torch.float32)   # 512 weights
        b = float(h["b"])                               # 1 bias
        # Logistic regression gives ONE score z (z > 0 means REAL).
        # We turn it into 2 logits [0, z] so it looks like a normal 2-class model:
        #   softmax([0, z]) = [1 - sigmoid(z), sigmoid(z)]  -> identical predictions.
        self.head = nn.Linear(w.numel(), 2)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.weight[1] = w
            self.head.bias[1] = b
        for p in self.head.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.encoder(x))


def load_clip_detector():
    head_file = Path(config.RESULTS_DIR) / "clip_logreg_head.npz"
    return CLIPDetector(load_clip_encoder(), head_file).to(DEVICE).eval()


# ============================================================ helper
@torch.no_grad()
def accuracy(model, images, labels):
    """Accuracy (%) of a model on tensors of images and labels, in batches."""
    correct = 0
    for i in range(0, len(images), config.BATCH_SIZE):
        x = images[i:i + config.BATCH_SIZE].to(DEVICE)
        y = labels[i:i + config.BATCH_SIZE].to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
    return 100 * correct / len(images)
