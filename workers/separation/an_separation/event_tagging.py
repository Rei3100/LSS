"""Local PANNs CNN14 model used by the wanted-sound tagger."""
from __future__ import annotations

from pathlib import Path

MODEL_RATE = 32000
CLASS_COUNT = 527
EMBEDDING_SIZE = 2048
MODEL_CONFIG = {"sample_rate": MODEL_RATE, "window_size": 1024, "hop_size": 320, "mel_bins": 64,
                "fmin": 50, "fmax": 14000, "classes_num": CLASS_COUNT, "center": True, "pad_mode": "reflect",
                "ref": 1.0, "amin": 1e-10, "top_db": None}


def build_model():
    """upstreamのCnn14と同じ演算・同じパラメータ名（推論だけ。dropoutとSpecAugmentは推論では働かない）。"""
    import torch
    from torch import nn
    import torch.nn.functional as F

    config = MODEL_CONFIG
    bins = config["window_size"] // 2 + 1

    class _Stft(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_real = nn.Conv1d(1, bins, config["window_size"], stride=config["hop_size"], bias=False)
            self.conv_imag = nn.Conv1d(1, bins, config["window_size"], stride=config["hop_size"], bias=False)

    class _Spectrogram(nn.Module):
        def __init__(self):
            super().__init__()
            self.stft = _Stft()

        def forward(self, x):
            x = F.pad(x[:, None, :], (config["window_size"] // 2, config["window_size"] // 2), mode="reflect")
            real = self.stft.conv_real(x)[:, None, :, :].transpose(2, 3)
            imag = self.stft.conv_imag(x)[:, None, :, :].transpose(2, 3)
            return real ** 2 + imag ** 2

    class _Logmel(nn.Module):
        def __init__(self):
            super().__init__()
            self.melW = nn.Parameter(torch.zeros(bins, config["mel_bins"]), requires_grad=False)

        def forward(self, x):
            mel = torch.matmul(x, self.melW)
            return 10.0 * torch.log10(torch.clamp(mel, min=config["amin"])) - 10.0 * float(
                __import__("math").log10(max(config["amin"], config["ref"])))

    class _ConvBlock(nn.Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            self.conv1 = nn.Conv2d(inputs, outputs, (3, 3), (1, 1), (1, 1), bias=False)
            self.conv2 = nn.Conv2d(outputs, outputs, (3, 3), (1, 1), (1, 1), bias=False)
            self.bn1 = nn.BatchNorm2d(outputs)
            self.bn2 = nn.BatchNorm2d(outputs)

        def forward(self, x, pool):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, kernel_size=pool)

    class Cnn14(nn.Module):
        def __init__(self):
            super().__init__()
            self.spectrogram_extractor = _Spectrogram()
            self.logmel_extractor = _Logmel()
            self.bn0 = nn.BatchNorm2d(config["mel_bins"])
            widths = (1, 64, 128, 256, 512, 1024, 2048)
            for index in range(6):
                setattr(self, f"conv_block{index + 1}", _ConvBlock(widths[index], widths[index + 1]))
            self.fc1 = nn.Linear(EMBEDDING_SIZE, EMBEDDING_SIZE, bias=True)
            self.fc_audioset = nn.Linear(EMBEDDING_SIZE, CLASS_COUNT, bias=True)

        def forward(self, waveform):
            # Pool channel powers before log compression. Summing waveforms
            # first erases valid opposite-polarity musical components. The
            # historical (batch, frames) path remains exactly replayable.
            if waveform.ndim == 3:
                batch, channels, frames = waveform.shape
                if channels != 2:
                    raise EventTaggingError("Stereo tagging requires two channels")
                power = self.spectrogram_extractor(waveform.reshape(batch * channels, frames))
                power = power.reshape(batch, channels, *power.shape[1:]).mean(dim=1)
            else:
                power = self.spectrogram_extractor(waveform)
            x = self.logmel_extractor(power)
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            for index in range(1, 6):
                x = getattr(self, f"conv_block{index}")(x, (2, 2))
            x = self.conv_block6(x, (1, 1))
            x = torch.mean(x, dim=3)
            x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
            embedding = F.relu_(self.fc1(x))
            return torch.sigmoid(self.fc_audioset(embedding)), embedding

    return Cnn14()


def load_model(weights: Path, *, device: str = "cuda:0"):
    import torch

    if not torch.cuda.is_available():
        raise EventTaggingError("タグ付けにはCUDAが必要です。CPUへはfallbackしません")
    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(state["model"], strict=True)
    model = model.to(device).eval()
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise EventTaggingError("silent CPU fallbackを検出しました")
    return model
