import hashlib
import json
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, AudioError, extract_features, load_audio, trim_silence

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
PREP_DIR = BASE / "preprocessing_untuk_pakai_model"

# PENTING: MLP & SVM dilatih pada data yang di-scale (StandardScaler),
# sedangkan Random Forest dilatih pada data mentah (tanpa scaler).
MODELS = {
    "MLP": {"file": "best_mlp.joblib", "scaled": True, "desc": "Jaringan saraf tiruan"},
    "SVM": {"file": "best_svm.joblib", "scaled": True, "desc": "Support Vector Machine"},
    "Random Forest": {"file": "best_random_forest.joblib", "scaled": False, "desc": "Ensemble pohon keputusan"},
}
LABEL_ID = {"male": "Laki-laki", "female": "Perempuan"}
ICON = {"male": "♂", "female": "♀"}
KEY_FEATURES = [
    ("meanfun", "Pitch rata-rata (meanfun)"),
    ("meanfreq", "Frekuensi rata-rata (meanfreq)"),
    ("Q25", "Kuartil 25% (Q25)"),
    ("IQR", "Rentang kuartil (IQR)"),
]

st.set_page_config(
    page_title="Voice Gender Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
#MainMenu, footer {visibility: hidden;}
[data-testid="stAppDeployButton"], .stDeployButton {display: none;}
.stButton > button {width: 100%; height: 3.2rem; font-size: 1.05rem; font-weight: 700; border-radius: 12px;}

.hero {background: linear-gradient(120deg, #4338ca 0%, #0ea5e9 60%, #14b8a6 100%);
       padding: 30px 36px; border-radius: 20px; color: #fff; margin-bottom: 1.6rem;
       box-shadow: 0 10px 28px rgba(67,56,202,.28);}
.hero-title {font-size: 2.1rem; font-weight: 800; line-height: 1.2; color: #fff;}
.hero-sub {margin-top: .45rem; font-size: 1.05rem; opacity: .93; color: #fff;}
.hero-chips {margin-top: 1rem;}
.hero-chips span {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
       color: #fff; padding: 4px 13px; border-radius: 999px; margin: 0 8px 6px 0; font-size: .85rem; font-weight: 600;}

.step {display: flex; align-items: center; gap: .65rem; font-weight: 700; font-size: 1.15rem; margin: .3rem 0 .7rem;}
.step .num {background: #4f46e5; color: #fff; border-radius: 50%; width: 30px; height: 30px;
       display: inline-flex; align-items: center; justify-content: center; font-size: .92rem;}

.verdict {display: flex; align-items: center; gap: 1.2rem; padding: 20px 26px; border-radius: 16px;
       background: rgba(var(--c), .12); border: 1px solid rgba(var(--c), .45); border-left: 8px solid rgb(var(--c));
       margin-bottom: 1rem;}
.verdict.male {--c: 59,130,246;} .verdict.female {--c: 236,72,153;}
.v-icon {font-size: 3.4rem; font-weight: 800; line-height: 1; color: rgb(var(--c));}
.v-label {font-size: .85rem; opacity: .7; text-transform: uppercase; letter-spacing: .08em;}
.v-title {font-size: 2rem; font-weight: 800; line-height: 1.15;}
.v-sub {margin-top: .2rem; opacity: .8;}

.mname {font-weight: 800; font-size: 1.1rem;}
.mdesc {font-size: .8rem; opacity: .65; margin-bottom: .6rem;}
.chip {display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 700; font-size: .95rem; margin-bottom: .7rem;}
.chip.male {background: rgba(59,130,246,.15); color: #3b82f6; border: 1px solid rgba(59,130,246,.5);}
.chip.female {background: rgba(236,72,153,.15); color: #ec4899; border: 1px solid rgba(236,72,153,.5);}
.split {display: flex; height: 12px; border-radius: 999px; overflow: hidden; background: rgba(128,128,128,.25);}
.split .f {background: #ec4899;} .split .m {background: #3b82f6;}
.legend {display: flex; justify-content: space-between; font-size: .8rem; opacity: .8; margin-top: .35rem;}
.dbar {position: relative; height: 12px; border-radius: 999px; background: rgba(128,128,128,.25); overflow: hidden;}
.dbar .mid {position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: rgba(128,128,128,.8); z-index: 2;}
.dbar .dfill {position: absolute; top: 0; bottom: 0;}
.dbar .dfill.male {background: #3b82f6;} .dbar .dfill.female {background: #ec4899;}

.grow {margin-bottom: 1.1rem;}
.glabel {font-weight: 700; margin-bottom: .3rem;}
.gline {display: flex; align-items: center; gap: .6rem; margin: 3px 0;}
.gname {width: 118px; font-size: .82rem; opacity: .8;}
.gtrack {flex: 1; height: 12px; border-radius: 999px; background: rgba(128,128,128,.2); overflow: hidden;}
.gfill {height: 100%; border-radius: 999px;}
.gfill.you {background: #6366f1;} .gfill.male {background: #3b82f6;} .gfill.female {background: #ec4899;}
.gval {width: 64px; text-align: right; font-size: .82rem; font-weight: 600;}

.empty {border: 2px dashed rgba(128,128,128,.4); border-radius: 18px; padding: 60px 24px; text-align: center;}
.e-ico {font-size: 3rem;} .e-t {font-size: 1.25rem; font-weight: 700; margin-top: .4rem;}
.e-s {opacity: .7; margin-top: .3rem;}
</style>
"""


def html(*parts: str) -> None:
    """Render HTML tanpa newline/indentasi (agar tidak dianggap code block oleh markdown)."""
    st.markdown("".join(parts), unsafe_allow_html=True)


# ------------------------------------------------------------------ data & model
@st.cache_resource
def load_artifacts():
    scaler = joblib.load(PREP_DIR / "voice_scaler.joblib")
    encoder = joblib.load(PREP_DIR / "voice_label_encoder.joblib")
    models = {name: joblib.load(MODEL_DIR / cfg["file"]) for name, cfg in MODELS.items()}
    return scaler, encoder, models


@st.cache_data
def load_ranges():
    p = BASE / "feature_ranges.json"
    return json.loads(p.read_text()) if p.exists() else None


def predict_all(feats: dict, scaler, encoder, models) -> list[dict]:
    X = pd.DataFrame([feats])[FEATURE_NAMES]
    out = []
    for name, cfg in MODELS.items():
        m = models[name]
        Xin = scaler.transform(X) if cfg["scaled"] else X.values
        pred = int(m.predict(Xin)[0])
        item = {"name": name, "label": encoder.inverse_transform([pred])[0], "proba": None, "score": None}
        try:
            p = m.predict_proba(Xin)[0]
            classes = list(encoder.inverse_transform(np.asarray(m.classes_, dtype=int)))
            item["proba"] = {c: float(v) for c, v in zip(classes, p)}
        except Exception:  # SVM tanpa probability -> pakai skor margin
            item["score"] = float(m.decision_function(Xin)[0])
        out.append(item)
    return out


def analyze(audio_bytes, target_sr, do_trim, key, scaler, encoder, models) -> dict:
    y, sr = load_audio(audio_bytes, target_sr)
    if do_trim:
        y = trim_silence(y, sr)
    feats = extract_features(y, sr)
    preds = predict_all(feats, scaler, encoder, models)

    step = max(1, len(y) // 2500)
    wave = pd.DataFrame({"Amplitudo": y[::step]}, index=np.arange(0, len(y), step) / sr)
    n = len(y)
    spec = np.abs(np.fft.fft(y))[: n // 2]
    spec = spec / spec.max()
    freq = np.arange(n // 2) * (sr / n)
    keep = freq <= 400
    spectrum = pd.DataFrame({"Amplitudo": spec[keep]}, index=freq[keep])
    return {"hash": key, "feats": feats, "preds": preds, "wave": wave, "spectrum": spectrum,
            "duration": len(y) / sr, "sr": sr}


# ------------------------------------------------------------------ komponen tampilan
def step_header(num: int, text: str) -> None:
    html(f'<div class="step"><span class="num">{num}</span>{text}</div>')


def model_card(p: dict) -> None:
    lab = p["label"]
    parts = [
        f'<div class="mname">{p["name"]}</div><div class="mdesc">{MODELS[p["name"]]["desc"]}</div>',
        f'<div class="chip {lab}">{ICON[lab]} {LABEL_ID[lab]}</div>',
    ]
    if p["proba"] is not None:
        pf = p["proba"].get("female", 0.0) * 100
        pm = p["proba"].get("male", 0.0) * 100
        parts.append(
            f'<div class="split"><div class="f" style="width:{pf:.1f}%"></div>'
            f'<div class="m" style="width:{pm:.1f}%"></div></div>'
            f'<div class="legend"><span>♀ {pf:.1f}%</span><span>♂ {pm:.1f}%</span></div>'
        )
    else:
        s = p["score"]
        w = min(abs(s) / 2.0, 1.0) * 50
        side = "male" if s >= 0 else "female"
        pos = f"left:50%;width:{w:.1f}%" if s >= 0 else f"right:50%;width:{w:.1f}%"
        parts.append(
            f'<div class="dbar"><div class="mid"></div><div class="dfill {side}" style="{pos}"></div></div>'
            f'<div class="legend"><span>♀</span><span>skor margin {s:+.2f}</span><span>♂</span></div>'
        )
    html(*parts)


def render_results(res: dict, ranges) -> None:
    feats, preds = res["feats"], res["preds"]
    votes = Counter(p["label"] for p in preds)
    winner, n_win = votes.most_common(1)[0]

    html(
        f'<div class="verdict {winner}"><div class="v-icon">{ICON[winner]}</div><div>'
        f'<div class="v-label">Suara terdeteksi sebagai</div>'
        f'<div class="v-title">{LABEL_ID[winner]}</div>'
        f'<div class="v-sub">{n_win} dari {len(preds)} model sepakat · durasi dianalisis {res["duration"]:.1f} detik</div>'
        f"</div></div>"
    )

    flagged = []
    if ranges:
        flagged = [k for k in FEATURE_NAMES if not (ranges["p01"][k] <= feats[k] <= ranges["p99"][k])]
    if flagged:
        st.caption(f"⚠️ {len(flagged)} fitur berada di luar rentang umum dataset — lihat tab **Fitur akustik**.")

    cols = st.columns(len(preds))
    for col, p in zip(cols, preds):
        with col, st.container(border=True):
            model_card(p)
    st.caption("MLP & Random Forest menampilkan probabilitas. SVM tidak punya probabilitas, jadi yang tampil skor jarak "
               "ke batas keputusan (positif → laki-laki, negatif → perempuan).")

    tab1, tab2, tab3 = st.tabs(["📊 Fitur kunci", "🧮 Fitur akustik (20)", "📈 Sinyal & spektrum"])

    with tab1:
        cols = st.columns(len(KEY_FEATURES))
        for col, (k, label) in zip(cols, KEY_FEATURES):
            col.metric(label, f"{feats[k] * 1000:.0f} Hz")
        if ranges:
            st.markdown("**Perbandingan dengan rata-rata dataset**")
            for k, label in KEY_FEATURES:
                v, mm, mf = feats[k] * 1000, ranges["mean_male"][k] * 1000, ranges["mean_female"][k] * 1000
                mx = max(v, mm, mf) or 1.0
                rows = "".join(
                    f'<div class="gline"><span class="gname">{nm}</span><div class="gtrack">'
                    f'<div class="gfill {cl}" style="width:{val / mx * 100:.1f}%"></div></div>'
                    f'<span class="gval">{val:.0f} Hz</span></div>'
                    for nm, val, cl in [("Suara kamu", v, "you"), ("Rata-rata ♂", mm, "male"), ("Rata-rata ♀", mf, "female")]
                )
                html(f'<div class="grow"><div class="glabel">{label}</div>{rows}</div>')
            v, mm, mf = feats["meanfun"] * 1000, ranges["mean_male"]["meanfun"] * 1000, ranges["mean_female"]["meanfun"] * 1000
            closer = "laki-laki" if abs(v - mm) < abs(v - mf) else "perempuan"
            st.info(f"Pitch rata-rata suara ini **{v:.0f} Hz**, lebih dekat ke rata-rata **{closer}** pada dataset "
                    f"(♂ {mm:.0f} Hz · ♀ {mf:.0f} Hz).")

    with tab2:
        tbl = pd.DataFrame({"Fitur": FEATURE_NAMES, "Nilai": [feats[k] for k in FEATURE_NAMES]})
        if ranges:
            tbl["Rata-rata ♂"] = [ranges["mean_male"][k] for k in FEATURE_NAMES]
            tbl["Rata-rata ♀"] = [ranges["mean_female"][k] for k in FEATURE_NAMES]
            tbl["Status"] = ["⚠️ di luar rentang" if k in flagged else "✓ normal" for k in FEATURE_NAMES]
        fmt = st.column_config.NumberColumn(format="%.4f")
        st.dataframe(
            tbl, hide_index=True, height=420,
            column_config={"Nilai": fmt, "Rata-rata ♂": fmt, "Rata-rata ♀": fmt},
        )
        st.caption("Frekuensi dalam kHz, sama seperti kolom di voice.csv.")
        if flagged:
            st.warning(
                "Fitur di luar rentang umum dataset (persentil 1–99%): **" + ", ".join(flagged) + "**. "
                "Ekstraksi fitur di Python meniru pipeline R (seewave) yang dipakai membuat dataset, sehingga sebagian "
                "fitur bisa sedikit bergeser. Jika prediksi antar model berbeda, penyebabnya kemungkinan ada di sini."
            )

    with tab3:
        st.markdown("**Bentuk gelombang suara**")
        st.line_chart(res["wave"], height=210, color="#6366f1", x_label="Waktu (detik)", y_label="Amplitudo")
        st.markdown("**Spektrum frekuensi (0–400 Hz)**")
        st.line_chart(res["spectrum"], height=210, color="#0ea5e9", x_label="Frekuensi (Hz)", y_label="Amplitudo relatif")
        st.caption("Dataset dianalisis pada rentang 0–280 Hz (jangkauan suara manusia); puncak pertama pada spektrum "
                   "umumnya berkaitan dengan pitch.")


# ------------------------------------------------------------------ halaman
html(CSS)

with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    target_sr = st.selectbox("Sample rate analisis (Hz)", [16000, 22050, 44100], index=0)
    do_trim = st.toggle("Potong hening di awal/akhir", value=True)
    st.divider()
    st.markdown("### 🧭 Cara kerja")
    st.markdown(
        "1. **Rekam / upload** suara\n"
        "2. Suara diubah menjadi **20 fitur akustik** (sama seperti kolom `voice.csv`)\n"
        "3. Fitur dinilai oleh **3 model**: MLP, SVM, Random Forest\n"
        "4. Hasil digabung lewat **voting**"
    )
    st.divider()
    st.markdown("### 🤖 Model")
    for name, cfg in MODELS.items():
        st.markdown(f"**{name}** — {cfg['desc']}")
    st.divider()
    st.caption("Demo klasifikasi berdasarkan pola akustik pada dataset voice.csv, bukan penentu identitas gender seseorang. "
               "Fitur diekstraksi dengan Python yang meniru pipeline R, jadi hasil bisa sedikit berbeda dari data training.")

html(
    '<div class="hero"><div class="hero-title">🎙️ Voice Gender Recognition</div>'
    '<div class="hero-sub">Klasifikasi gender dari suara asli menggunakan MLP, SVM, dan Random Forest</div>'
    '<div class="hero-chips"><span>MLP</span><span>SVM</span><span>Random Forest</span>'
    "<span>20 fitur akustik</span><span>Rekam langsung / upload WAV &amp; MP3</span></div></div>"
)

try:
    scaler, encoder, models = load_artifacts()
except Exception as e:  # noqa: BLE001
    st.error(
        "Model belum ditemukan. Letakkan folder `model/` dan `preprocessing_untuk_pakai_model/` "
        f"di sebelah `app.py`.\n\nDetail: {e}"
    )
    st.stop()
ranges = load_ranges()

left, right = st.columns([5, 7], gap="large")

with left:
    step_header(1, "Masukkan suara")
    audio_bytes, audio_fmt = None, "audio/wav"
    with st.container(border=True):
        tab_mic, tab_up = st.tabs(["🎤 Rekam langsung", "📁 Upload file (WAV / MP3)"])
        with tab_mic:
            try:
                rec = st.audio_input("Klik ikon mikrofon untuk mulai merekam", sample_rate=16000)
            except TypeError:  # Streamlit versi lama
                rec = st.audio_input("Klik ikon mikrofon untuk mulai merekam")
        with tab_up:
            up = st.file_uploader("Pilih file .wav atau .mp3", type=["wav", "mp3"])
        if up is not None:
            audio_bytes = up.getvalue()
            audio_fmt = "audio/mpeg" if up.name.lower().endswith(".mp3") else "audio/wav"
        elif rec is not None:
            audio_bytes = rec.getvalue()
        if audio_bytes is not None:
            st.audio(audio_bytes, format=audio_fmt)

    step_header(2, "Prediksi")
    clicked = st.button("🔍  Prediksi Suara", type="primary", disabled=audio_bytes is None, key="predict")
    if audio_bytes is None:
        st.caption("Rekam atau upload suara terlebih dahulu untuk mengaktifkan tombol.")

    with st.expander("💡 Tips rekaman agar hasil valid"):
        st.markdown(
            "- Rekam di ruangan **sepi**, mic dekat (±10–20 cm)\n"
            "- Bicara **terus-menerus 3–6 detik** (baca kalimat biasa atau tahan vokal “aaa”)\n"
            "- Jangan berbisik / berteriak, hindari musik latar\n"
            "- Rekam beberapa kali dan bandingkan hasilnya"
        )

cur_key = None
if audio_bytes is not None:
    cur_key = hashlib.md5(audio_bytes).hexdigest() + f"-{target_sr}-{int(do_trim)}"

error_msg = None
if clicked and audio_bytes is not None:
    try:
        with st.spinner("Menganalisis suara…"):
            st.session_state["result"] = analyze(audio_bytes, target_sr, do_trim, cur_key, scaler, encoder, models)
    except AudioError as e:
        st.session_state.pop("result", None)
        error_msg = str(e)

result = st.session_state.get("result")
if result is not None and result["hash"] != cur_key:
    result = None  # rekaman/pengaturan berubah -> hasil lama disembunyikan

if error_msg:
    with left:
        st.error(error_msg)

with right:
    step_header(3, "Hasil")
    if result is None:
        html(
            '<div class="empty"><div class="e-ico">🎙️</div>'
            '<div class="e-t">Hasil prediksi akan tampil di sini</div>'
            '<div class="e-s">Rekam atau upload suara, lalu tekan tombol <b>Prediksi Suara</b>.</div></div>'
        )
    else:
        render_results(result, ranges)