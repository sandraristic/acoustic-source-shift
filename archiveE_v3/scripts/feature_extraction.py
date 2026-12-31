"""
Ekstrakcija 15 akustičkih atributa iz .wav snimaka, implementirano isključivo
pomoću numpy/scipy (bez librosa/soundfile, jer nisu dostupni offline).

Atributi:
 1. spectral_centroid   (Hz)
 2. bandwidth           (Hz)
 3. rolloff             (Hz, 85% energije)
 4-9. mfcc1..mfcc6
 10. signal_duration    (ms)
 11. attack_time        (ms)  - vreme od starta do peak amplitude
 12. decay_time         (ms)  - vreme od peak-a do pada na 1/e envelope
 13. peak_amplitude     (normalizovano [0,1])
 14. signal_energy      (suma kvadrata uzoraka, normalizovano)
 15. zero_crossing_rate (udeo [0,1])
"""
import numpy as np
import wave
from scipy.signal import hilbert
from scipy.fftpack import dct


def read_wav_mono(path):
    """Reads PCM (8/16/32-bit) and IEEE-float WAV via scipy; averages channels."""
    from scipy.io import wavfile
    rate, x = wavfile.read(path)
    if x.dtype == np.int16: data = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32: data = x.astype(np.float64) / 2147483648.0
    elif x.dtype == np.uint8: data = (x.astype(np.float64) - 128) / 128.0
    else: data = x.astype(np.float64)
    if data.ndim > 1: data = data.mean(axis=1)
    return data, rate


def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595.0) - 1)


def mel_filterbank(n_filters, n_fft, sample_rate, fmin=20, fmax=None):
    if fmax is None:
        fmax = sample_rate / 2
    mel_min, mel_max = hz_to_mel(fmin), hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_filters + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        f_m_minus, f_m, f_m_plus = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m > f_m_minus:
                fbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus > f_m:
                fbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return fbank


def extract_features(path, n_mfcc=6, frame_size=1024, hop=256):
    y, sr = read_wav_mono(path)
    return extract_features_arr(y, sr, n_mfcc, frame_size, hop)


def extract_features_arr(y, sr, n_mfcc=6, frame_size=1024, hop=256):
    """Same features computed on an in-memory waveform (used for per-shot windows)."""
    y = y - np.mean(y)  # ukloni DC offset
    n = len(y)

    # --- Peak amplitude i energija ---
    peak_amplitude = float(np.max(np.abs(y)))
    signal_energy = float(np.sum(y ** 2))

    # --- Zero crossing rate ---
    signs = np.sign(y)
    signs[signs == 0] = 1
    zcr = float(np.mean(signs[:-1] != signs[1:]))

    # --- Trajanje signala ---
    signal_duration = (n / sr) * 1000.0  # ms

    # --- Envelope (Hilbert) za attack/decay ---
    # Uglačana envelopa (mali pokretni prosek) da bi onset-detekcija bila stabilnija
    analytic = hilbert(y)
    raw_envelope = np.abs(analytic)
    smooth_win = max(1, int(0.001 * sr))  # ~1ms smoothing
    envelope = np.convolve(raw_envelope, np.ones(smooth_win) / smooth_win, mode="same")

    peak_idx = int(np.argmax(envelope))
    peak_env = envelope[peak_idx]

    # Onset = prvi trenutak PRE peak-a kada envelopa pređe 10% peak vrednosti
    # (sprečava da attack_time bude "zagađen" tišinom/pred-okidačkim delom snimka)
    onset_thresh = 0.10 * peak_env
    onset_idx = 0
    for i in range(peak_idx, -1, -1):
        if envelope[i] < onset_thresh:
            onset_idx = i
            break
    attack_time = ((peak_idx - onset_idx) / sr) * 1000.0  # ms od onset-a do peaka

    target = peak_env / np.e
    decay_idx = None
    for i in range(peak_idx, n):
        if envelope[i] <= target:
            decay_idx = i
            break
    if decay_idx is None:
        decay_idx = n - 1
    decay_time = ((decay_idx - peak_idx) / sr) * 1000.0  # ms

    # --- STFT (ručno, preko okvira) za spektralne atribute ---
    window = np.hanning(frame_size)
    n_frames_stft = max(1, (n - frame_size) // hop + 1)
    mag_frames = []
    for i in range(n_frames_stft):
        start = i * hop
        frame = y[start:start + frame_size]
        if len(frame) < frame_size:
            frame = np.pad(frame, (0, frame_size - len(frame)))
        spec = np.abs(np.fft.rfft(frame * window))
        mag_frames.append(spec)
    mag_frames = np.array(mag_frames)  # (frames, freq_bins)
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sr)

    avg_mag = np.mean(mag_frames, axis=0) + 1e-12

    # Spectral centroid
    spectral_centroid = float(np.sum(freqs * avg_mag) / np.sum(avg_mag))

    # Spectral bandwidth (oko centroida)
    bandwidth = float(
        np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * avg_mag) / np.sum(avg_mag))
    )

    # Spectral rolloff (85% kumulativne energije)
    power = avg_mag ** 2
    cum_power = np.cumsum(power)
    rolloff_thresh = 0.85 * cum_power[-1]
    rolloff_idx = np.searchsorted(cum_power, rolloff_thresh)
    rolloff_idx = min(rolloff_idx, len(freqs) - 1)
    rolloff = float(freqs[rolloff_idx])

    # --- MFCC (mel filterbank + log + DCT) ---
    fbank = mel_filterbank(n_filters=26, n_fft=frame_size, sample_rate=sr)
    power_frames = mag_frames ** 2
    mel_energies = power_frames @ fbank.T  # (frames, n_filters)
    mel_energies = np.where(mel_energies == 0, 1e-12, mel_energies)
    log_mel = np.log(mel_energies)
    mfcc_all = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    mfcc_mean = np.mean(mfcc_all, axis=0)

    feats = {
        "spectral_centroid": round(spectral_centroid, 4),
        "bandwidth": round(bandwidth, 4),
        "rolloff": round(rolloff, 4),
    }
    for i in range(n_mfcc):
        feats[f"mfcc{i+1}"] = round(float(mfcc_mean[i]), 4)
    feats.update({
        "signal_duration": round(signal_duration, 4),
        "attack_time": round(attack_time, 4),
        "decay_time": round(decay_time, 4),
        "peak_amplitude": round(peak_amplitude, 4),
        "signal_energy": round(signal_energy, 4),
        "zero_crossing_rate": round(zcr, 4),
    })
    return feats, y, sr


if __name__ == "__main__":
    import sys
    f, y, sr = extract_features(sys.argv[1])
    for k, v in f.items():
        print(f"{k}: {v}")
