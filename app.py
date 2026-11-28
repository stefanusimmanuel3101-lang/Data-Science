import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Proyeksi Tingkat Kemiskinan (P0) 2026",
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

st.title("Simulasi & Proyeksi Tingkat Kemiskinan (P0) Kabupaten 2026")
st.caption("Model Linear Regression (7 Fitur) — Cakupan 416 Kabupaten Indonesia")

# --- SIDEBAR PILIH WILAYAH ---
st.sidebar.header("1. Pilih Wilayah Kabupaten")
prov_list = ["Semua Provinsi"] + sorted(df["prov"].unique().tolist())
selected_prov = st.sidebar.selectbox("Filter Provinsi", prov_list)

filtered_df = df if selected_prov == "Semua Provinsi" else df[df["prov"] == selected_prov]
selected_wil = st.sidebar.selectbox("Pilih Kabupaten", sorted(filtered_df["wil"].unique().tolist()))

row = df[df["wil"] == selected_wil].iloc[0]

# --- SIDEBAR SLIDER SIMULASI ---
st.sidebar.header("2. Simulasi 7 Fitur Input (Basis 2025)")
in_miskin = st.sidebar.slider("P0 Tahun 2025 (%)", 0.5, 50.0, float(row["miskin"]), 0.05)
in_uhh = st.sidebar.slider("Umur Harapan Hidup (UHH, tahun)", 60.0, 80.0, float(row["uhh"]), 0.05)
in_pdrb = st.sidebar.number_input("PDRB per Kapita (ribu Rp)", min_value=1000.0, max_value=1500000.0, value=float(row["pdrb_pk"]), step=500.0)
in_rls_p = st.sidebar.slider("Rata-rata Lama Sekolah Perempuan (tahun)", 1.0, 15.0, float(row["rls_p"]), 0.05)
in_rls_l = st.sidebar.slider("Rata-rata Lama Sekolah Laki-laki (tahun)", 1.0, 15.0, float(row["rls_l"]), 0.05)
in_tpak_l = st.sidebar.slider("TPAK Laki-laki (%)", 50.0, 100.0, float(row["tpak_l"]), 0.1)
in_tpak_p = st.sidebar.slider("TPAK Perempuan (%)", 20.0, 95.0, float(row["tpak_p"]), 0.1)

res = predict_p0_2026(row["prov"], {
    "miskin": in_miskin,
    "uhh": in_uhh,
    "pdrb_pk": in_pdrb,
    "rls_p": in_rls_p,
    "rls_l": in_rls_l,
    "tpak_l": in_tpak_l,
    "tpak_p": in_tpak_p
})

# --- KARTU METRIK UTAMA ---
st.subheader(f"{row['wil']} — Provinsi {row['prov']} ({res['kelompok']})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("P0 Basis 2025", f"{res['p0_2025']:.2f}%")
c2.metric("Proyeksi P0 2026", f"{res['p0_2026']:.2f}%", f"{res['perubahan']:+.2f} poin", delta_color="inverse")
c3.metric("Rentang Interval 80%", f"{res['lower_80']:.2f}% – {res['upper_80']:.2f}%", f"±{res['margin']:.2f} poin")
c4.metric("Zona Keandalan Historis", str(row.get("zona", "-")), f"MAE Kab: {row.get('mae_kab', 0):.2f}")

st.info(
    "**Catatan Metodologis:** Sekitar 97% proyeksi bertumpu pada P0 tahun sebelumnya (koefisien lag = 0,9689). "
    "Perubahan slider indikator sosial-ekonomi menggambarkan sensitivitas prediktif model, bukan simulasi hubungan sebab-akibat langsung."
)

# --- VISUALISASI & TABEL ---
col_chart, col_table = st.columns([1, 1.3])

with col_chart:
    st.markdown("#### Perbandingan P0 2025 vs Proyeksi 2026")
    chart_df = pd.DataFrame({
        "Tahap": ["Aktual/Basis 2025", "Batas Bawah (80%)", "Proyeksi 2026", "Batas Atas (80%)"],
        "Persentase (%)": [res["p0_2025"], res["lower_80"], res["p0_2026"], res["upper_80"]]
    }).set_index("Tahap")
    st.bar_chart(chart_df)

with col_table:
    st.markdown("#### Data Referensi 416 Kabupaten")
    tampil_cols = ["wil", "prov", "miskin", "prediksi_miskin_2026_notebook", "zona", "mae_kab"]
    st.dataframe(
        df[tampil_cols].rename(columns={
            "wil": "Kabupaten",
            "prov": "Provinsi",
            "miskin": "P0 2025 (%)",
            "prediksi_miskin_2026_notebook": "Proyeksi 2026 (%)",
            "zona": "Zona Keandalan",
            "mae_kab": "MAE Historis"
        }),
        use_container_width=True,
        height=320
    )
