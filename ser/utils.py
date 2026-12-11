import json
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt


def seed_everything(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_plots(history, confusion, labels, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training curves.
    if history:

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history["train_loss"], label="Training loss")
        axes[0].plot(history["val_loss"], label="Validation loss")
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()

        axes[1].plot(history["val_uar"], label="Validation UAR")
        axes[1].plot(
            history["val_macro_f1"],
            label="Validation Macro-F1"
        )
        axes[1].set_title("Validation metrics")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(output_dir / "training_curves.png", dpi=160)
        plt.close(fig)

    # Confusion matrix.
    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(confusion, cmap="Blues")

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(range(len(labels)), labels)

    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title("Confusion Matrix")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)