from pathlib import Path
import random
import zipfile

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

EMOTION_LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
EMOTION_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}


def prepare_dataset(data_path):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {data_path.resolve()}")
    if data_path.is_file():
        if not zipfile.is_zipfile(data_path):
            raise ValueError("The supplied file is not a ZIP archive.")
        extract_dir = data_path.parent / "ravdess_extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(data_path, "r") as archive:
            archive.extractall(extract_dir)
        data_path = extract_dir
    return data_path


def collect_audio_files(data_root):
    data_root = Path(data_root)
    files_by_name = {}
    for wav_path in sorted(data_root.rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            continue
        if parts[0] != "03" or parts[1] != "01":
            continue
        try:
            emotion_code = int(parts[2])
            actor_id = int(parts[6])
        except ValueError:
            continue
        if emotion_code in EMOTION_MAP and 1 <= actor_id <= 24:
            files_by_name.setdefault(wav_path.name, wav_path)
    return list(files_by_name.values())


def trim_silence(waveform, threshold=0.015, pad_samples=320):
    active = torch.where(waveform.abs().squeeze(0) > threshold)[0]
    if active.numel() == 0:
        return waveform
    start = max(0, int(active[0].item()) - pad_samples)
    end = min(waveform.shape[1], int(active[-1].item()) + pad_samples)
    if end <= start:
        return waveform
    return waveform[:, start:end]


def load_audio(path, sample_rate=16000, duration=3.5):
    audio, original_rate = sf.read(str(path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    waveform = torch.from_numpy(audio).float().unsqueeze(0)
    if original_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_freq=original_rate, new_freq=sample_rate)
    waveform = trim_silence(waveform)
    target_length = int(sample_rate * duration)
    if waveform.shape[1] > target_length:
        waveform = waveform[:, :target_length]
    elif waveform.shape[1] < target_length:
        waveform = F.pad(waveform, (0, target_length - waveform.shape[1]))
    return waveform


class FeatureExtractor:
    def __init__(self, config):
        self.sample_rate = int(config["sample_rate"])
        self.n_mels = int(config["n_mels"])
        self.n_mfcc = int(config["n_mfcc"])
        self.n_fft = int(config["n_fft"])
        self.hop_length = int(config["hop_length"])

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=2.0,
        )
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=self.n_mfcc,
            log_mels=True,
            melkwargs={
                "n_fft": self.n_fft,
                "hop_length": self.hop_length,
                "n_mels": self.n_mels,
                "power": 2.0,
            },
        )
        # Built-in torchaudio SpecAugment transforms
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=int(config.get("freq_mask_param", 6))
        )
        self.time_mask = torchaudio.transforms.TimeMasking(
            time_mask_param=int(config.get("time_mask_param", 10))
        )

        self.feature_mean = None
        self.feature_std = None

    def extract_raw(self, waveform):
        # waveform: [1, samples]
        mel = self.mel_transform(waveform)  # [1, n_mels, time]
        log_mel = torch.log(mel.clamp_min(1e-8))
        delta_mel = torchaudio.functional.compute_deltas(log_mel)

        mfcc = self.mfcc_transform(waveform)  # [1, n_mfcc, time]
        if mfcc.shape[1] < self.n_mels:
            mfcc = F.pad(mfcc, (0, 0, 0, self.n_mels - mfcc.shape[1]))
        else:
            mfcc = mfcc[:, : self.n_mels, :]

        # Frame-level log RMS energy contour broadcast to [1, n_mels, time]
        frame_energy = torch.log(mel.mean(dim=1, keepdim=True).clamp_min(1e-8))
        energy_map = frame_energy.expand(-1, self.n_mels, -1)

        features = torch.cat([log_mel, delta_mel, mfcc, energy_map], dim=0)  # [4, n_mels, time]
        return features.float()

    @torch.no_grad()
    def fit(self, dataset):
        num_channels = 4
        channel_sum = torch.zeros(num_channels, dtype=torch.float64)
        channel_squared_sum = torch.zeros(num_channels, dtype=torch.float64)
        channel_count = torch.zeros(num_channels, dtype=torch.float64)
        print("\nCalculating training feature statistics...")
        for index, (path, _) in enumerate(dataset.samples, start=1):
            waveform = load_audio(path, sample_rate=dataset.sample_rate, duration=dataset.duration)
            features = self.extract_raw(waveform).double()
            for channel in range(num_channels):
                values = features[channel]
                channel_sum[channel] += values.sum()
                channel_squared_sum[channel] += (values ** 2).sum()
                channel_count[channel] += values.numel()
            if index % 100 == 0 or index == len(dataset.samples):
                print(f"Processed {index}/{len(dataset.samples)}")
        means = channel_sum / channel_count
        variances = (channel_squared_sum / channel_count - means ** 2).clamp_min(1e-10)
        stds = variances.sqrt().clamp_min(1e-5)
        self.feature_mean = means.float().view(num_channels, 1, 1)
        self.feature_std = stds.float().view(num_channels, 1, 1)
        print("Normalization statistics calculated.")
        print(f"Mean: {means.tolist()}")
        print(f"Std:  {stds.tolist()}")

    def __call__(self, waveform, augment=False):
        features = self.extract_raw(waveform)
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("FeatureExtractor is not fitted. Call extractor.fit(train_dataset) first.")

        # Blend global normalization with per-utterance normalization on spectral channels (0..2)
        # while keeping channel 3 (RMS energy contour) globally scaled so loudness dynamics remain intact.
        global_mean = self.feature_mean.to(features.device)
        global_std = self.feature_std.to(features.device)
        global_norm = (features - global_mean) / global_std

        utt_mean = features[:3].mean(dim=(1, 2), keepdim=True)
        utt_std = features[:3].std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        utt_norm = (features[:3] - utt_mean) / utt_std

        features[:3] = 0.5 * global_norm[:3] + 0.5 * utt_norm
        features[3] = global_norm[3]

        if augment:
            features = self.freq_mask(features)
            features = self.time_mask(features)

        return features.float()


def shift_audio(waveform, shift):
    if shift == 0:
        return waveform
    shifted = torch.zeros_like(waveform)
    if shift > 0:
        shifted[..., shift:] = waveform[..., :-shift]
    else:
        shifted[..., :shift] = waveform[..., -shift:]
    return shifted


class RAVDESSDataset(Dataset):
    def __init__(self, data_root, actors, extractor, sample_rate=16000, duration=3.5, augment=False):
        self.extractor = extractor
        self.sample_rate = sample_rate
        self.duration = duration
        self.augment = augment
        actor_set = set(actors)
        all_files = collect_audio_files(data_root)
        self.samples = []
        for path in all_files:
            parts = path.stem.split("-")
            emotion_code = int(parts[2])
            actor_id = int(parts[6])
            if actor_id in actor_set:
                self.samples.append((path, EMOTION_MAP[emotion_code]))
        if not self.samples:
            raise RuntimeError(f"No audio files found for actors {sorted(actor_set)}")
        self.labels = [label for _, label in self.samples]
        print(f"Actors {sorted(actor_set)}: {len(self.samples)} unique audio samples")

    def __len__(self):
        return len(self.samples)

    def augment_audio(self, waveform):
        # Use torchaudio.transforms.Vol for random amplitude scaling
        gain = random.uniform(0.88, 1.15)
        waveform = torchaudio.transforms.Vol(gain=gain, gain_type="amplitude")(waveform)

        max_shift = int(0.05 * self.sample_rate)
        if max_shift > 0:
            shift = random.randint(-max_shift, max_shift)
            waveform = shift_audio(waveform, shift)

        if random.random() < 0.3:
            noise_level = random.uniform(0.0005, 0.0025)
            waveform = waveform + torch.randn_like(waveform) * noise_level

        return waveform.clamp(-1.0, 1.0)

    def __getitem__(self, index):
        path, label = self.samples[index]
        waveform = load_audio(path, sample_rate=self.sample_rate, duration=self.duration)
        if self.augment:
            waveform = self.augment_audio(waveform)
        features = self.extractor(waveform, augment=self.augment)
        return features, torch.tensor(label, dtype=torch.long)