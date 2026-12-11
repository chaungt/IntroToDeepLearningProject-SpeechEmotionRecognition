import argparse
import torch

from torch.utils.data import DataLoader

from ser.data import (
    prepare_dataset,
    RAVDESSDataset,
    LABELS
)

from ser.model import SERModel
from ser.metrics import calculate_metrics
from ser.utils import save_json, save_plots


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_model.pt"
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False
    )

    config = checkpoint["config"]

    data_root = prepare_dataset(args.data)

    actors = (
        range(17, 21)
        if args.split == "val"
        else range(21, 25)
    )

    dataset = RAVDESSDataset(
        data_root,
        actors=actors,
        sample_rate=config["sample_rate"],
        duration=config["duration_seconds"],
        n_mels=config["n_mels"],
        n_mfcc=config["n_mfcc"],
        n_fft=config["n_fft"],
        hop_length=config["hop_length"]
    )

    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0
    )

    model = SERModel().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for features, labels, _ in loader:

            features = features.to(device)

            logits = model(features)

            predictions = logits.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())

    metrics = calculate_metrics(
        y_true,
        y_pred,
        LABELS
    )

    output_dir = f"results/{args.split}"

    save_json(
        metrics,
        f"{output_dir}/metrics.json"
    )

    save_plots(
        {},
        metrics["confusion_matrix"],
        LABELS,
        output_dir
    )

    print(f"\n{args.split.upper()} RESULTS")
    print("---------------------")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"UAR:      {metrics['uar']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()