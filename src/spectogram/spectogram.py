import glob
import os
import sys

import matplotlib.pyplot as plt
import pyfzf
import soundfile as sf
import torch
import torchaudio

AUDIO_GLOB = "data/**/*.wav"
OUT_PATH = "/tmp/spectogramX.png"

fzf = pyfzf.FzfPrompt()

files = sorted(glob.glob(AUDIO_GLOB, recursive=True))
if len(sys.argv) > 1:
    selected_file = sys.argv[1]
else:
    selected_file = fzf.prompt(files, "--select-1")[0]

print(selected_file)

samples, sample_rate = sf.read(selected_file, dtype="float32", always_2d=True)
waveform = torch.from_numpy(samples).T

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_fft=1024,
    win_length=1024,
    hop_length=256,
    n_mels=80,
)

mel_spectrogram = mel_transform(waveform)
mel_db = torchaudio.transforms.AmplitudeToDB(top_db=80)(mel_spectrogram)
print("Mel-spectrogram shape:", mel_spectrogram.shape)  # (channel, n_mels, time)

duration = waveform.shape[-1] / sample_rate
spec = mel_db.squeeze(0).numpy()

plt.figure(figsize=(10, 4))
plt.imshow(
    spec,
    origin="lower",
    aspect="auto",
    cmap="magma",
    extent=[0, duration, 0, spec.shape[0]],
)
plt.colorbar(label="dB")
plt.xlabel("Time (s)")
plt.ylabel("Mel band")
plt.title(os.path.basename(selected_file))
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print("Saved:", OUT_PATH)
