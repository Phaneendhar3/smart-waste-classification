import os
import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score


DEFAULT_BIO_MAP = {
    "battery": False,
    "glass": False,
    "metal": False,
    "organic_waste": True,
    "paper_cardboard": True,
    "plastic": False,
    "textiles": False,
    "trash": False,
}


def build_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])


def prepare_dataloaders(data_dir, batch_size, val_split=0.2, seed=42):
    dataset = datasets.ImageFolder(data_dir, transform=build_transforms())

    n = len(dataset)
    val_n = int(n * val_split)
    train_n = n - val_n

    torch.manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_n, val_n])

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return train_loader, val_loader, dataset.classes


def build_model(num_classes, device, feature_extract=True):
    model = models.resnet18(pretrained=True)

    if feature_extract:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def evaluate(model, device, dataloader, criterion=None):
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if criterion is not None:
                loss = criterion(outputs, labels)
                running_loss += loss.item() * imgs.size(0)

    avg_loss = running_loss / total if criterion else 0.0
    acc = correct / total if total > 0 else 0.0
    return acc, avg_loss


def train(epochs, model, device, train_loader, val_loader, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    train_losses, val_losses, val_accs = [], [], []

    for epoch in range(1, epochs + 1):
        print(f"\nStarting epoch {epoch}/{epochs}")
        model.train()
        running_loss = 0.0

        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

            # progress indicator every ~200 batches
            if batch_idx % 200 == 0:
                print(f"  Processed batch {batch_idx}/{len(train_loader)}")

        epoch_loss = running_loss / len(train_loader.dataset)
        val_acc, val_loss = evaluate(model, device, val_loader, criterion)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    model._training_history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
    }

    return model


def save_artifacts(model, class_names, bio_map, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
        },
        out / "waste_classifier.pth"
    )

    with open(out / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    with open(out / "biodegradability_map.json", "w") as f:
        json.dump(bio_map, f, indent=2)

    history = model._training_history
    epochs = range(1, len(history["train_losses"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_losses"], label="train_loss")
    plt.plot(epochs, history["val_losses"], label="val_loss")
    plt.legend()
    plt.savefig(out / "loss_curve.png")
    plt.close()

    plt.figure()
    plt.plot(epochs, history["val_accs"], label="val_accuracy")
    plt.legend()
    plt.savefig(out / "accuracy_curve.png")
    plt.close()

    print(f"\nSaved model and outputs to: {out}")


def main():
    parser = argparse.ArgumentParser("Waste Classification Training")
    parser.add_argument("--data-dir", default="dataset/unified_dataset")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--feature-extract", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("===================================")
    print("Training configuration")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Using CPU")
    print("===================================")

    train_loader, val_loader, class_names = prepare_dataloaders(
        args.data_dir, args.batch_size
    )

    print("Classes:", class_names)

    model = build_model(len(class_names), device, args.feature_extract)
    model = train(
        args.epochs, model, device, train_loader, val_loader, args.lr
    )

    val_acc, _ = evaluate(model, device, val_loader)
    print(f"\nFinal validation accuracy: {val_acc:.4f}")

    save_artifacts(model, class_names, DEFAULT_BIO_MAP, args.output_dir)


if __name__ == "__main__":
    main()