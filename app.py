from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Klasifikasi Level Infeksi COVID-19", page_icon="🦠", layout="wide")

MODEL_PATH = Path(__file__).parent / "covid_mobility_model.joblib"
if not MODEL_PATH.exists():
    st.error(f"File model tidak ditemukan: {MODEL_PATH.name}. Letakkan satu folder dengan app.py.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
model = bundle["model"]
FEATURES = bundle["features"]
LABELS = bundle["label_names"]
DESC = bundle["label_desc"]

# (kolom, label, min, max)
MOB = [
    ("RETAIL_AND_RECREATION_PCT", "🛍️ Retail & rekreasi", -100, 100),
    ("GROCERY_AND_PHARMACY_PCT", "🛒 Grocery & apotek", -100, 100),
    ("PARKS_PCT", "🌳 Taman", -100, 200),
    ("TRANSIT_STATIONS_PCT", "🚇 Stasiun transit", -100, 100),
    ("WORKPLACES_PCT", "🏢 Tempat kerja", -100, 100),
    ("RESIDENTIAL_PCT", "🏠 Permukiman / rumah", -20, 60),
]

PRESETS = {
    "Mobilitas normal (baseline)": dict(RETAIL_AND_RECREATION_PCT=0, GROCERY_AND_PHARMACY_PCT=0, PARKS_PCT=0,
                                        TRANSIT_STATIONS_PCT=0, WORKPLACES_PCT=0, RESIDENTIAL_PCT=0),
    "Pembatasan sedang": dict(RETAIL_AND_RECREATION_PCT=-30, GROCERY_AND_PHARMACY_PCT=-10, PARKS_PCT=-10,
                              TRANSIT_STATIONS_PCT=-30, WORKPLACES_PCT=-25, RESIDENTIAL_PCT=8),
    "Lockdown ketat": dict(RETAIL_AND_RECREATION_PCT=-75, GROCERY_AND_PHARMACY_PCT=-45, PARKS_PCT=-50,
                           TRANSIT_STATIONS_PCT=-65, WORKPLACES_PCT=-60, RESIDENTIAL_PCT=25),
}


def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[k] = v


# nilai awal (dropdown & slider konsisten)
if "preset" not in st.session_state:
    st.session_state["preset"] = "Pembatasan sedang"
    apply_preset()

# ------------------------------ UI ------------------------------
st.title("🦠 Klasifikasi Level Infeksi COVID-19 berdasarkan Pola Mobilitas")
st.caption("Model klasifikasi berbasis Google COVID-19 Community Mobility Reports "
           "(data 15 Feb – 11 Apr 2020, 124 negara). Hasil adalah **klasifikasi level kasus kumulatif** "
           "dari pola mobilitas yang diinput, **bukan peramalan** kasus di masa depan.")

if bundle["sklearn_version"] != sklearn.__version__:
    st.warning(f"Model dilatih dengan scikit-learn {bundle['sklearn_version']}, sedangkan yang terpasang "
               f"{sklearn.__version__}. Pasang versi yang sama bila hasil tampak janggal.")

with st.sidebar:
    st.header("⚙️ Input mobilitas")
    st.selectbox("Skenario cepat", list(PRESETS), key="preset", on_change=apply_preset)
    st.caption("Perubahan mobilitas dibanding baseline sebelum pandemi (%).")
    values = {col: st.slider(label, lo, hi, key=col) for col, label, lo, hi in MOB}

X = pd.DataFrame([values])[FEATURES]
proba = model.predict_proba(X)[0]
idx = int(proba.argmax())
pred = LABELS[idx]

left, right = st.columns([1, 1.3])
with left:
    st.subheader("Hasil klasifikasi")
    box = {"Rendah": st.success, "Sedang": st.warning, "Tinggi": st.error}[pred]
    box(f"### Level infeksi: **{pred}**\n\n{DESC[pred]}")
    st.metric("Probabilitas prediksi tertinggi", f"{proba[idx] * 100:.1f}%")
    st.caption("Probabilitas keluaran model belum tentu terkalibrasi: 80% tidak berarti benar pada 80% kasus serupa.")

with right:
    st.subheader("Probabilitas tiap kelas")
    st.bar_chart(pd.DataFrame({"Probabilitas": proba}, index=LABELS), height=280)

with st.expander("ℹ️ Tentang model & keterbatasan"):
    m = bundle["metrics_test"]
    st.markdown(
        f"**Model:** {bundle['model_name']}  |  **Macro F1 (data uji, negara baru):** {m.get('F1 (macro)')}  |  "
        f"**Akurasi:** {m.get('Accuracy')}  |  **ROC-AUC (OvR):** {m.get('ROC-AUC (OvR)')}"
    )
    st.markdown(f"**Definisi kelas:** Rendah = {DESC['Rendah']}; Sedang = {DESC['Sedang']}; Tinggi = {DESC['Tinggi']}.")
    st.markdown(
        "**Keterbatasan**\n"
        "- Data hanya mencakup 15 Feb – 11 Apr 2020 (awal pandemi); tidak berlaku untuk fase pandemi berikutnya.\n"
        "- Performa model **moderat**: kelas Sedang dan Tinggi lebih sulit dibedakan daripada kelas Rendah.\n"
        "- Level dihitung dari jumlah kasus **absolut** (bukan per kapita).\n"
        "- Hasil menunjukkan **asosiasi**, bukan sebab-akibat; negara berkasus tinggi cenderung membatasi mobilitas.\n"
        "- Untuk keperluan edukasi/penelitian, bukan alat pengambilan keputusan kesehatan masyarakat."
    )
    with st.expander("Fitur yang dikirim ke model"):
        st.dataframe(X, hide_index=True)
