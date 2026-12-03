"""
Ekstraksi 20 fitur akustik yang sama dengan kolom di voice.csv.

Dataset voice.csv (Kaggle "Gender Recognition by Voice") dibuat di R memakai
seewave/tuneR/warbleR (fungsi `specan`). Modul ini meniru langkah-langkahnya di Python:

  - meanfreq, sd, median, Q25, Q75, IQR, skew, kurt, sp.ent, sfm, mode, centroid
        -> spektrum amplitudo seluruh sinyal, dibatasi 0-280 Hz (seewave::spec + specprop)
  - meanfun, minfun, maxfun
        -> tracking frekuensi fundamental (f0), maks 280 Hz
  - meandom, mindom, maxdom, dfrange, modindx
        -> frekuensi dominan per frame (seewave::dfreq), threshold 5%

Semua frekuensi dalam kHz (sama seperti dataset).

CATATAN: ini aproksimasi Python, bukan port 1:1 dari R. Terutama fitur f0 (minfun/maxfun)
dan fitur dominant frequency bisa sedikit berbeda dari yang dihasilkan R.
"""
from __future__ import annotations

import io
from math import gcd

import numpy as np
from scipy.signal import resample_poly

FEATURE_NAMES = [
    "meanfreq", "sd", "median", "Q25", "Q75", "IQR", "skew", "kurt", "sp.ent", "sfm",
    "mode", "centroid", "meanfun", "minfun", "maxfun", "meandom", "mindom", "maxdom",
    "dfrange", "modindx",
]

FLIM_KHZ = (0.0, 0.280)   # rentang analisis spektrum (0-280 Hz) seperti dataset
FMAX_HZ = 280.0           # batas atas f0
FMIN_HZ = 50.0            # batas bawah f0 (suara manusia)
WL = 2048                 # panjang window (sama dengan wl di specan)
THRESHOLD = 5.0           # persen amplitudo, frame di bawah ini diabaikan


class AudioError(Exception):
    pass


# --------------------------------------------------------------------------- audio I/O
def load_audio(file_or_bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Baca WAV (path / bytes / file-like) -> mono float64, di-resample ke target_sr."""
    import soundfile as sf

    if isinstance(file_or_bytes, (bytes, bytearray)):
        file_or_bytes = io.BytesIO(file_or_bytes)
    try:
        y, sr = sf.read(file_or_bytes, dtype="float64", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise AudioError(f"File audio tidak bisa dibaca (gunakan WAV): {e}") from e
    y = y.mean(axis=1)  # mono
    if sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        y = resample_poly(y, target_sr // g, sr // g)
    return y, target_sr


def trim_silence(y: np.ndarray, sr: int, top_db: float = 35.0) -> np.ndarray:
    """Buang hening di awal/akhir rekaman (frame 25 ms)."""
    hop = int(0.025 * sr)
    if len(y) < 2 * hop:
        return y
    n = len(y) // hop
    rms = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12
    db = 20 * np.log10(rms / rms.max())
    idx = np.where(db > -top_db)[0]
    if len(idx) == 0:
        return y
    return y[idx[0] * hop : (idx[-1] + 1) * hop]


# --------------------------------------------------------------------------- spektrum
def _spectral_properties(y: np.ndarray, sr: int) -> dict:
    """Setara seewave::spec(plot=FALSE) + specprop(flim = c(0, 280/1000))."""
    n = len(y)
    spec = np.abs(np.fft.fft(y))[: n // 2]
    spec = spec / spec.max()
    freq = np.arange(n // 2) * (sr / n) / 1000.0  # kHz

    keep = (freq >= FLIM_KHZ[0]) & (freq <= FLIM_KHZ[1])
    spec, freq = spec[keep], freq[keep]
    L = len(spec)
    if L < 5:
        raise AudioError("Rekaman terlalu pendek untuk dianalisis.")

    amp = spec / spec.sum()
    cum = np.cumsum(amp)

    def pick(q: float) -> float:
        i = int((cum <= q).sum())  # R: freq[length(cumamp[cumamp <= q]) + 1]
        return float(freq[min(i, L - 1)])

    mean = float((freq * amp).sum())
    sd = float(np.sqrt((amp * (freq - mean) ** 2).sum()))
    q25, q75 = pick(0.25), pick(0.75)

    z = amp - amp.mean()
    w = amp.std(ddof=1)
    skew = float((z**3).sum() / (L - 1) / w**3)
    kurt = float((z**4).sum() / (L - 1) / w**4)

    pos = amp[amp > 0]
    sfm = float(np.exp(np.log(pos).mean()) / amp.mean()) if len(pos) == L else 0.0
    sp_ent = float(-(pos * np.log(pos)).sum() / np.log(L))

    return {
        "meanfreq": mean, "sd": sd, "median": pick(0.5), "Q25": q25, "Q75": q75,
        "IQR": q75 - q25, "skew": skew, "kurt": kurt, "sp.ent": sp_ent, "sfm": sfm,
        "mode": float(freq[np.argmax(amp)]), "centroid": mean,
    }


# --------------------------------------------------------------------------- frames
def _frames(y: np.ndarray, wl: int, hop: int) -> np.ndarray:
    if len(y) < wl:
        y = np.pad(y, (0, wl - len(y)))
    n = 1 + (len(y) - wl) // hop
    idx = np.arange(wl)[None, :] + hop * np.arange(n)[:, None]
    return y[idx]


def _fundamental(y: np.ndarray, sr: int) -> dict:
    """Pelacak f0 berbasis autokorelasi, window 2048 + overlap 50%, f0 <= 280 Hz."""
    fr = _frames(y, WL, WL // 2) * np.hanning(WL)
    rms = np.sqrt((fr**2).mean(axis=1))
    active = rms >= (THRESHOLD / 100.0) * rms.max()

    lag_min = int(sr / FMAX_HZ)
    lag_max = int(sr / FMIN_HZ)
    f0s = []
    for frame, ok in zip(fr, active):
        if not ok:
            continue
        spec = np.fft.rfft(frame, 2 * WL)
        r = np.fft.irfft(np.abs(spec) ** 2)[: lag_max + 2]
        r = r / (r[0] + 1e-12)
        seg = r[lag_min : lag_max + 1]
        if len(seg) < 3:
            continue
        best = seg.max()
        if best < 0.30:  # tidak bersuara (voiced)
            continue
        # ambil puncak PERTAMA yang cukup tinggi -> hindari error oktaf
        cand = np.where((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] >= 0.9 * best))[0]
        k = (cand[0] + 1) if len(cand) else int(np.argmax(seg))
        lag = lag_min + k
        # interpolasi parabola
        if 1 <= k < len(seg) - 1:
            a, b, c = seg[k - 1], seg[k], seg[k + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
            lag = lag + shift
        f0s.append(sr / lag)

    if not f0s:
        raise AudioError(
            "Pitch (f0) tidak terdeteksi. Pastikan merekam suara bersuara (mis. mengucapkan "
            "'aaa' atau berbicara) dan tidak terlalu berisik / pelan."
        )
    f0 = np.array(f0s) / 1000.0  # kHz
    return {"meanfun": float(f0.mean()), "minfun": float(f0.min()), "maxfun": float(f0.max())}


def _dominant(y: np.ndarray, sr: int) -> dict:
    """Setara seewave::dfreq(wl=2048, ovlp=0, threshold=5, bandpass=0..(ceil(sr/2000)-1) kHz)."""
    fr = _frames(y, WL, WL) * np.hanning(WL)
    S = np.abs(np.fft.rfft(fr, axis=1))[:, 1 : WL // 2 + 1]  # buang bin DC
    freq = np.arange(1, WL // 2 + 1) * (sr / WL) / 1000.0  # kHz
    top_khz = np.ceil(sr / 2000.0) - 1
    band = (freq <= top_khz)
    S, freq = S[:, band], freq[band]
    S = S / S.max()

    peak = S.max(axis=1)
    dom = freq[S.argmax(axis=1)]
    dom = np.where(peak >= THRESHOLD / 100.0, dom, np.nan)
    if np.all(np.isnan(dom)):
        raise AudioError("Tidak ada frame dengan sinyal cukup kuat. Coba rekam lebih keras/dekat mic.")

    meandom, mindom, maxdom = np.nanmean(dom), np.nanmin(dom), np.nanmax(dom)
    dfrange = maxdom - mindom
    if mindom == maxdom:
        modindx = 0.0
    else:
        changes = []
        for j in np.where(~np.isnan(dom))[0]:
            if j + 1 < len(dom):
                changes.append(abs(dom[j] - dom[j + 1]))
        changes = np.array(changes, dtype=float)
        modindx = float(np.nanmean(changes) / dfrange) if np.any(~np.isnan(changes)) else 0.0

    return {"meandom": float(meandom), "mindom": float(mindom), "maxdom": float(maxdom),
            "dfrange": float(dfrange), "modindx": float(modindx)}


# --------------------------------------------------------------------------- publik
def extract_features(y: np.ndarray, sr: int) -> dict:
    """Return dict 20 fitur (urutan = FEATURE_NAMES)."""
    if len(y) < sr * 0.5:
        raise AudioError("Rekaman terlalu pendek. Rekam minimal sekitar 2-3 detik.")
    if np.max(np.abs(y)) < 1e-4:
        raise AudioError("Rekaman nyaris hening. Cek mikrofon.")
    out = {}
    out.update(_spectral_properties(y, sr))
    out.update(_fundamental(y, sr))
    out.update(_dominant(y, sr))
    return {k: out[k] for k in FEATURE_NAMES}
