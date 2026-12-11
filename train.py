import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler

from ser.data import EMOTION_LABELS, FeatureExtractor, RAVDESSDataset, prepare_dataset
from ser.model import SERModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_metrics(y_true, y_pred):
    per_class_recall = recall_score(
        y_true,
        y_pred,
        labels=list(range(len(EMOTION_LABELS))),
        average=None,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "uar": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_class_recall": {
            label: float(rec) for label, rec in zip(EMOTION_LABELS, per_class_recall)
        },
    }


def run_epoch(model, loader, criterion, optimizer, device, config):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_labels = []
    all_predictions = []
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())
    average_loss = total_loss / len(loader.dataset)
    metrics = calculate_metrics(all_labels, all_predictions)
    return average_loss, metrics, all_labels, all_predictions


def make_sampler(labels):
    counts = np.bincount(labels, minlength=len(EMOTION_LABELS)).astype(np.float64)
    class_weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    sample_weights = [class_weights[label] for label in labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def make_loss_weights(labels, device):
    counts = np.bincount(labels, minlength=len(EMOTION_LABELS)).astype(np.float32)
    weights = counts.sum() / (len(EMOTION_LABELS) * np.maximum(counts, 1.0))
    # Gentle adjustment for low-recall 'sad' and over-predicted 'disgust'.
    weights[EMOTION_LABELS.index("sad")] *= 1.15
    weights[EMOTION_LABELS.index("fearful")] *= 1.10
    weights[EMOTION_LABELS.index("calm")] *= 1.10
    weights[EMOTION_LABELS.index("disgust")] *= 0.80
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def save_plots(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, history["train_loss"], label="Training loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    axes[1].plot(epochs, history["val_uar"], label="Validation UAR")
    axes[1].plot(epochs, history["val_macro_f1"], label="Validation Macro-F1")
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, output_dir):
    num_classes = len(EMOTION_LABELS)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(EMOTION_LABELS, rotation=45, ha="right")
    ax.set_yticklabels(EMOTION_LABELS)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title("Test Confusion Matrix")
    for row in range(num_classes):
        for col in range(num_classes):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > matrix.max() / 2 else "black",
            )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    config.setdefault("duration", 3.5)
    config.setdefault("dropout", 0.4)
    config.setdefault("label_smoothing", 0.02)
    config.setdefault("gradient_clip", 1.0)
    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_root = prepare_dataset(args.data)
    extractor = FeatureExtractor(config)
    train_dataset = RAVDESSDataset(
        data_root=data_root,
        actors=range(1, 17),
        extractor=extractor,
        sample_rate=int(config["sample_rate"]),
        duration=float(config["duration"]),
        augment=True,
    )
    val_dataset = RAVDESSDataset(
        data_root=data_root,
        actors=range(17, 21),
        extractor=extractor,
        sample_rate=int(config["sample_rate"]),
        duration=float(config["duration"]),
        augment=False,
    )
    test_dataset = RAVDESSDataset(
        data_root=data_root,
        actors=range(21, 25),
        extractor=extractor,
        sample_rate=int(config["sample_rate"]),
        duration=float(config["duration"]),
        augment=False,
    )

    extractor.fit(train_dataset)
    sampler = make_sampler(train_dataset.labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        sampler=sampler,
        num_workers=int(config["num_workers"]),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
    )

    model = SERModel(
        in_channels=4,
        num_classes=len(EMOTION_LABELS),
        dropout=float(config["dropout"]),
    ).to(device)
    loss_weights = make_loss_weights(train_dataset.labels, device)
    criterion = nn.CrossEntropyLoss(
        weight=loss_weights,
        label_smoothing=float(config["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
    )

    checkpoint_dir = Path("checkpoints")
    results_dir = Path("results")
    checkpoint_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "best_model.pt"

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_uar": [], "val_macro_f1": []}
    epochs = int(config["epochs"])
    patience = int(config["patience"])

    print("\nStarting training...\n")
    for epoch in range(1, epochs + 1):
        train_loss, _, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, config)
        val_loss, val_metrics, _, _ = run_epoch(model, val_loader, criterion, None, device, config)
        scheduler.step(val_metrics["macro_f1"])
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_uar"].append(val_metrics["uar"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        current_lr = optimizer.param_groups[0]["lr"]
        sad_rec = val_metrics["per_class_recall"]["sad"]
        print(
            f"Epoch [{epoch:03d}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val UAR: {val_metrics['uar']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"Val Sad Rec: {sad_rec:.2f} | "
            f"LR: {current_lr:.6f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "labels": EMOTION_LABELS,
                    "best_val_macro_f1": best_val_f1,
                    "best_epoch": best_epoch,
                    "feature_mean": extractor.feature_mean.cpu(),
                    "feature_std": extractor.feature_std.cpu(),
                },
                checkpoint_path,
            )
            print("  -> Saved new best model.")
        else:
            patience_counter += 1
            print(f"  -> No improvement ({patience_counter}/{patience})")

        if patience_counter >= patience:
            print("\nEarly stopping triggered.")
            break

    with open(results_dir / "training_history.json", "w") as file:
        json.dump(history, file, indent=2)
    save_plots(history, results_dir)
    print(f"\nBest validation Macro-F1: {best_val_f1:.4f}")
    print(f"Best epoch: {best_epoch}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_metrics, y_true, y_pred = run_epoch(model, test_loader, criterion, None, device, config)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(EMOTION_LABELS))),
        target_names=EMOTION_LABELS,
        zero_division=0,
    )
    test_results = {
        "accuracy": test_metrics["accuracy"],
        "uar": test_metrics["uar"],
        "macro_f1": test_metrics["macro_f1"],
        "per_class_recall": test_metrics["per_class_recall"],
        "loss": test_loss,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
    }
    with open(results_dir / "test_metrics.json", "w") as file:
        json.dump(test_results, file, indent=2)
    with open(results_dir / "classification_report.txt", "w") as file:
        file.write(report)
    save_confusion_matrix(y_true, y_pred, results_dir)

    print("\nTEST RESULTS")
    print("----------------------------")
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"UAR:       {test_metrics['uar']:.4f}")
    print(f"Macro-F1:  {test_metrics['macro_f1']:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print("\nClassification report:")
    print(report)


if __name__ == "__main__":
    main()
