import argparse
import torch

from ser.data import (EMOTION_LABELS, FeatureExtractor, load_audio)
from ser.model import SERModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint["config"]
    labels = checkpoint.get("labels", EMOTION_LABELS)
    duration = float(config.get("duration", config.get("duration_seconds", 3.5)))

    waveform = load_audio(
        args.audio,
        sample_rate=int(config["sample_rate"]),
        duration=duration,
    )

    extractor = FeatureExtractor(config)
    if checkpoint.get("feature_mean") is not None and checkpoint.get("feature_std") is not None:
        extractor.feature_mean = checkpoint["feature_mean"].to(device)
        extractor.feature_std = checkpoint["feature_std"].to(device)

    features = extractor(waveform.to(device)).unsqueeze(0)

    model = SERModel(
        in_channels=4,
        num_classes=len(labels),
        dropout=float(config.get("dropout", 0.4)),
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint.get("model_state"))
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(probabilities.argmax())

    print("\nPredicted emotion:")
    print(
        f"{labels[predicted_index]} "
        f"({probabilities[predicted_index].item() * 100:.2f}%)"
    )

    print("\nAll emotion probabilities:")
    for index in torch.argsort(probabilities, descending=True):
        idx = int(index)
        print(
            f"{labels[idx]:12s}: "
            f"{probabilities[idx].item() * 100:.2f}%"
        )


if __name__ == "__main__":
    main()