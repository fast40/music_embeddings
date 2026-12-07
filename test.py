import wave

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

sample_freq = 44100
wave_freq = 440
duration = 3

n_samples = sample_freq * duration

window_ms = 50


def sin_wave(freq, duration, volume=0.07, sample_freq=44100):
    n_samples = duration * sample_freq
    t = np.arange(n_samples)
    return np.sin(t * (2 * np.pi) * freq / sample_freq) * (2**15) * volume


duration = 1

samples = sin_wave(440, duration) + sin_wave(880, duration)

samples = samples / np.abs(samples).max() * (2**15) * 0.1

N = 2048
hop = N // 4
spec = np.abs(np.fft.rfft(sliding_window_view(samples, N)[::hop] * np.hanning(N)))
spec_db = np.log10(spec + 1e-10)


def save(samples, file):
    with wave.open(file, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_freq)
        w.writeframes(samples.astype(np.int16).tobytes())


save(samples, "test.wav")

plt.imshow(spec_db.T)
plt.show()
