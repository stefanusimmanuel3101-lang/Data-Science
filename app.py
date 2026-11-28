import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Proyeksi P0 Kabupaten 2026",
    layout="wide"
)

@st.cache_data
def load_assets():
    with open("model_p0_2026.json", "r", encoding="utf-8") as f:
        model = json.load(f)
    df = pd.read_csv("tabel_referensi_2025_prototype_7fitur.csv")
    return model, df

model, df = load_assets()

def predict_p0_2026(prov, inputs):
    intercept = model["intercept"]
    coefs = model["coefficients"]
    medians = model["median_imputation"]
    margins = model["interval_80"]["margins"]
    papua_list = model["interval_80"]["papua_provinces"]

    pdrb_val = inputs.get("pdrb_pk")
    raw_lpk = np.log(pdrb_val) if (pdrb_val is not None and pdrb_val > 0) else None

    feats = {
        "miskin": inputs.get("miskin") if pd.notna(inputs.get("miskin")) else medians["miskin"],
        "uhh": inputs.get("uhh") if pd.notna(inputs.get("uhh")) else medians["uhh"],
        "lpk": raw_lpk if raw_lpk is not None else medians["lpk"],
        "rls_p": inputs.get("rls_p") if pd.notna(inputs.get("rls_p")) else medians["rls_p"],
        "tpak_l": inputs.get("tpak_l") if pd.notna(inputs.get("tpak_l")) else medians["tpak_l"],
        "tpak_p": inputs.get("tpak_p") if pd.notna(inputs.get("tpak_p")) else medians["tpak_p"],
        "rls_l": inputs.get("rls_l") if pd.notna(inputs.get("rls_l")) else medians["rls_l"],
    }

    pred = intercept + sum(feats[k] * coefs[k] for k in coefs)
    pred_2026 = max(0.0, float(pred))

    kelompok = "Papua" if str(prov).upper().strip() in papua_list else "Non-Papua"
    margin = margins[kelompok]

    return {
        "p0_2025": round(float(feats["miskin"]), 2),
        "p0_2026": round(pred_2026, 2),
        "perubahan": round(pred_2026 - float(feats["miskin"]), 2),
        "kelompok": kelompok,
        "lower_80": round(max(0.0, pred_2026 - margin), 2),
        "upper_80": round(pred_2026 + margin, 2),
        "margin": round(margin, 2)
    }

# --- FUNGSI RESET STATE SLIDER ---
SLIDER_KEYS = ["in_miskin", "in_uhh", "in_pdrb", "in_rls_p", "in_rls_l", "in_tpak_l", "in_tpak_p"]

def reset_sliders():
    for k in SLIDER_KEYS:
        if k in st.session_state:
            del st.session_state[k]

# --- SIDEBAR ---
st.sidebar.subheader("Wilayah")
prov_list = ["Semua Provinsi"] + sorted(df["prov"].unique().tolist())
selected_prov = st.sidebar.selectbox("Provinsi", prov_list, on_change=reset_sliders)

filtered_df = df if selected_prov == "Semua Provinsi" else df[df["prov"] == selected_prov]
selected_wil = st.sidebar.selectbox("Kabupaten", sorted(filtered_df["wil"].unique().tolist()), on_change=reset_sliders)

row = df[df["wil"] == selected_wil].iloc[0]

st.sidebar.divider()
col_sb1, col_sb2 = st.sidebar.columns([1.4, 1])
col_sb1.subheader("Simulasi 2025")
col_sb2.button("Reset", on_click=reset_sliders, use_container_width=True, help="Kembalikan ke data asli 2025")

in_miskin = st.sidebar.slider("P0 2025 (%)", 0.5, 50.0, float(row["miskin"]), 0.05, key="in_miskin")

with st.sidebar.expander("Kesehatan & Ekonomi", expanded=True):
    in_uhh = st.slider("Umur Harapan Hidup (thn)", 60.0, 80.0, float(row["uhh"]), 0.05, key="in_uhh")
    in_pdrb = st.number_input("PDRB/Kapita (ribu Rp)", 1000.0, 1500000.0, float(row["pdrb_pk"]), 500.0, key="in_pdrb")

with st.sidebar.expander("Pendidikan & Tenaga Kerja", expanded=False):
    in_rls_p = st.slider("RLS Perempuan (thn)", 1.0, 15.0, float(row["rls_p"]), 0.05, key="in_rls_p")
    in_rls_l = st.slider("RLS Laki-laki (thn)", 1.0, 15.0, float(row["rls_l"]), 0.05, key="in_rls_l")
    in_tpak_l = st.slider("TPAK Laki-laki (%)", 50.0, 100.0, float(row["tpak_l"]), 0.1, key="in_tpak_l")
    in_tpak_p = st.slider("TPAK Perempuan (%)", 20.0, 95.0, float(row["tpak_p"]), 0.1, key="in_tpak_p")

res = predict_p0_2026(row["prov"], {
    "miskin": in_miskin,
    "uhh": in_uhh,
    "pdrb_pk": in_pdrb,
    "rls_p": in_rls_p,
    "rls_l": in_rls_l,
    "tpak_l": in_tpak_l,
    "tpak_p": in_tpak_p
})

# --- HEADER & METRIK ---
st.title(f"{row['wil']}")
st.caption(f"Provinsi {row['prov']} • Wilayah {res['kelompok']} • Zona Keandalan: {row.get('zona', '-')}")

c1, c2, c3 = st.columns(3)
c1.metric("P0 Basis 2025", f"{res['p0_2025']:.2f}%")
c2.metric("Proyeksi P0 2026", f"{res['p0_2026']:.2f}%", f"{res['perubahan']:+.2f} poin", delta_color="inverse")
c3.metric("Interval Prediksi 80%", f"{res['lower_80']:.2f}% – {res['upper_80']:.2f}%", f"±{res['margin']:.2f} poin")

st.write("")

# --- TAB UTAMA AGAR TIDAK PENUH ---
tab1, tab2 = st.tabs(["Visualisasi Proyeksi", "Tabel 416 Kabupaten"])

with tab1:
    chart_df = pd.DataFrame({
        "Kategori": ["1. P0 2025", "2. Batas Bawah 80%", "3. Proyeksi 2026", "4. Batas Atas 80%"],
        "Persentase (%)": [res["p0_2025"], res["lower_80"], res["p0_2026"], res["upper_80"]]
    }).set_index("Kategori")
    st.bar_chart(chart_df, height=340)

    with st.expander("Catatan Model"):
        st.write(
            "Proyeksi menggunakan Linear Regression 7 fitur. Efek lag P0 tahun sebelumnya mendominasi (~97%). "
            "Slider menunjukkan sensitivitas prediktif model, bukan hubungan sebab-akibat langsung."
        )

with tab2:
    tampil_cols = ["wil", "prov", "miskin", "prediksi_miskin_2026_notebook", "zona", "mae_kab"]
    st.dataframe(
        df[tampil_cols].rename(columns={
            "wil": "Kabupaten",
            "prov": "Provinsi",
            "miskin": "P0 2025 (%)",
            "prediksi_miskin_2026_notebook": "Proyeksi 2026 (%)",
            "zona": "Zona",
            "mae_kab": "MAE"
        }),
        use_container_width=True,
        hide_index=True,
        height=400
    )
