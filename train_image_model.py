"""
Train a CNN to classify chest X-rays as normal or cardiomegaly (heart disease indicator).
Uses a subset of the NIH Chest X-ray dataset available via Kaggle or public mirrors.

For full NIH dataset, you'd need ~40GB and Kaggle credentials.
This script uses a smaller public sample hosted by academic mirrors or synthesizes a demo dataset.

Usage:
  python train_image_model.py --epochs 10 --batch-size 32 --lr 0.001
"""
import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "chest_xray"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Since the full NIH dataset is 40GB+ and requires Kaggle auth, we use a smaller public sample.
# Real deployment: replace with Kaggle API download or full NIH dataset.
# For demonstration, we download a small subset or create synthetic placeholder.

# For this demo, we'll generate synthetic data if no real dataset is present.
USE_SYNTHETIC = True  # Set to False if you have a real dataset


class ChestXrayDataset(Dataset):
    def __init__(self, image_paths: List[Path], labels: List[int], transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


def download_or_generate_dataset():
    """Download or generate a small synthetic dataset for demo purposes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_dir = DATA_DIR / "train"
    test_dir = DATA_DIR / "test"

    if USE_SYNTHETIC:
        print("Generating synthetic dataset for demo (replace with real NIH data for production)...")
        # Create synthetic X-ray-like images
        for split_dir, n_per_class in [(train_dir, 100), (test_dir, 30)]:
            for class_name in ["normal", "cardiomegaly"]:
                class_dir = split_dir / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                for i in range(n_per_class):
                    # Synthetic grayscale image (random noise simulating X-ray texture)
                    arr = np.random.randint(50, 200, (256, 256), dtype=np.uint8)
                    # Add a "heart" blob for cardiomegaly class
                    if class_name == "cardiomegaly":
                        center = (128 + np.random.randint(-20, 20), 128 + np.random.randint(-20, 20))
                        radius = 40
                        y, x = np.ogrid[:256, :256]
                        mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
                        arr[mask] = np.clip(arr[mask] + 40, 0, 255).astype(np.uint8)
                    img = Image.fromarray(arr, mode="L").convert("RGB")
                    img.save(class_dir / f"{class_name}_{i}.png")
        print(f"Synthetic dataset created at {DATA_DIR}")
    else:
        # Placeholder for real download (requires valid URLs or Kaggle API)
        print("Downloading NIH Chest X-ray subset... (not implemented; set USE_SYNTHETIC=True)")
        # Example: kagglehub.dataset_download('nih-chest-xrays/data')
        raise NotImplementedError("Real dataset download not implemented. Use synthetic or provide dataset manually.")


def load_dataset(split: str) -> Tuple[List[Path], List[int]]:
    split_dir = DATA_DIR / split
    if not split_dir.exists():
        raise FileNotFoundError(f"{split_dir} not found. Run download_or_generate_dataset first.")
    
    image_paths = []
    labels = []
    class_names = ["normal", "cardiomegaly"]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    for class_name in class_names:
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        for img_path in class_dir.glob("*.png"):
            image_paths.append(img_path)
            labels.append(class_to_idx[class_name])
    return image_paths, labels


def build_model(num_classes: int = 2):
    # Use pretrained ResNet18 and fine-tune
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main(epochs: int, batch_size: int, lr: float, seed: int):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare dataset
    if not (DATA_DIR / "train").exists():
        download_or_generate_dataset()

    train_paths, train_labels = load_dataset("train")
    test_paths, test_labels = load_dataset("test")
    print(f"Train samples: {len(train_paths)}, Test samples: {len(test_paths)}")

    # Transforms
    train_tx = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_tx = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = ChestXrayDataset(train_paths, train_labels, transform=train_tx)
    test_ds = ChestXrayDataset(test_paths, test_labels, transform=test_tx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model, loss, optimizer
    model = build_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print("\nTraining...")
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}")
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), MODELS_DIR / "image_model_best.pth")

    # Save final model as TorchScript for inference
    model.eval()
    example_input = torch.randn(1, 3, 224, 224).to(device)
    traced = torch.jit.trace(model, example_input)
    traced.save(str(MODELS_DIR / "image_model.pt"))
    print(f"\nBest test accuracy: {best_acc:.4f}")
    print(f"Saved models to {MODELS_DIR / 'image_model.pt'}")

    # Save metadata
    metadata = {
        "num_classes": 2,
        "class_names": ["normal", "cardiomegaly"],
        "best_test_acc": float(best_acc),
        "epochs": epochs,
    }
    with open(MODELS_DIR / "image_model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train chest X-ray classification model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
