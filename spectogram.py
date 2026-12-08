import sys
import wave

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from numpy.lib.stride_tricks import sliding_window_view

from iron_palette import IRON_PALETTE

sample_freq = 44100


def hz_to_mel(hz):
    return 2595 * np.log10(1 + (hz / 700))


def mel_to_hz(mel):
    return 700 * ((10 ** (mel / 2595)) - 1)


def make_filterbank(sample_freq, N):
    n_triangles = 64
    n_points = n_triangles + 2

    # triangle vertex x-values
    points_mel = np.linspace(0, hz_to_mel(sample_freq / 2), num=n_points)
    points_hz = mel_to_hz(points_mel)

    # triangle vertex x-values
    left = points_hz[:-2, None]
    top = points_hz[1:-1, None]
    right = points_hz[2:, None]

    # f(bin #) -> bin frequency (which is linearly increasing so this is a line w/ positive slope)
    n_bins = (N // 2) + 1
    bin_size_hz = sample_freq / N
    bins_hz = np.arange(n_bins) * bin_size_hz

    # rising and falling edges of all triangles
    rising = (bins_hz - left) / (top - left)
    falling = (right - bins_hz) / (right - top)

    # the triangles themeselves
    return np.maximum(0, np.minimum(rising, falling))


def mel_spectogram(samples, N, sample_freq):
    hop = N // 4
    spec = np.abs(np.fft.rfft(sliding_window_view(samples, N)[::hop] * np.hanning(N)))
    power = spec**2

    filterbank = make_filterbank(sample_freq, N)

    mel_spec = power @ filterbank.T
    mel_spec = 10 * np.log10(mel_spec + 1e-10)

    return mel_spec


def sin_wave(freq, duration, volume=0.07, sample_freq=44100):
    n_samples = duration * sample_freq
    t = np.arange(n_samples)
    return np.sin(t * (2 * np.pi) * freq / sample_freq) * (2**15) * volume


def normalize_volume(samples, volume=0.1):
    max_amplitude = np.max(np.abs(samples))
    return samples / max_amplitude * (2**15) * volume


def save(samples, file):
    with wave.open(file, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_freq)
        w.writeframes(normalize_volume(samples, volume=0.1).astype(np.int16).tobytes())


def load(file):
    with wave.open(file, "r") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit wav files are supported")
        n_channels = w.getnchannels()
        file_sample_freq = w.getframerate()
        frames = w.readframes(w.getnframes())

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float64)

    # stereo samples are interleaved (L, R, L, R, ...), so average them into mono
    samples = samples.reshape(-1, n_channels).mean(axis=1)

    return samples, file_sample_freq


def make_test_signal():
    full_duration = 4

    samples = sin_wave(440, full_duration)

    for i in range(1, 4):
        component_duration = full_duration / (2**i)
        n_full_samples = int(full_duration * sample_freq)
        n_component_samples = int(component_duration * sample_freq)

        padding = np.zeros((n_full_samples - n_component_samples,))
        frequency = 440 * (2**i)
        component_samples = sin_wave(frequency, component_duration)

        samples = samples + np.concatenate((padding, component_samples))

    return samples


if len(sys.argv) > 1:
    samples, sample_freq = load(sys.argv[1])
else:
    samples = make_test_signal()
    save(samples, "test.wav")

spec = mel_spectogram(samples, 2048, sample_freq)

plt.imshow(
    spec.T,
    origin="lower",
    aspect="auto",
    interpolation="nearest",
    cmap=ListedColormap(IRON_PALETTE),
)
plt.show()
