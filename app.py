import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Dashboard Proyeksi Kemiskinan (P0) 2026",
    layout="wide"
)

@st.cache_data
def load_and_score():
    with open("model_p0_2026.json", "r", encoding="utf-8") as f:
        model = json.load(f)
    df = pd.read_csv("tabel_referensi_2025_prototype_7fitur.csv")

    intercept = model["intercept"]
    coefs = model["coefficients"]
    medians = model["median_imputation"]
    margins = model["interval_80"]["margins"]
    papua_list = model["interval_80"]["papua_provinces"]

    def score_row(row):
        raw_lpk = np.log(row["pdrb_pk"]) if pd.notna(row["pdrb_pk"]) and row["pdrb_pk"] > 0 else medians["lpk"]
        feats = {
            "miskin": row["miskin"] if pd.notna(row["miskin"]) else medians["miskin"],
            "uhh": row["uhh"] if pd.notna(row["uhh"]) else medians["uhh"],
            "lpk": raw_lpk,
            "rls_p": row["rls_p"] if pd.notna(row["rls_p"]) else medians["rls_p"],
            "tpak_l": row["tpak_l"] if pd.notna(row["tpak_l"]) else medians["tpak_l"],
            "tpak_p": row["tpak_p"] if pd.notna(row["tpak_p"]) else medians["tpak_p"],
            "rls_l": row["rls_l"] if pd.notna(row["rls_l"]) else medians["rls_l"],
        }
        pred = max(0.0, float(intercept + sum(feats[k] * coefs[k] for k in coefs)))
        kelompok = "Papua" if str(row["prov"]).upper().strip() in papua_list else "Non-Papua"
        margin = margins[kelompok]
        return pd.Series({
            "pred_2026": round(pred, 2),
            "perubahan": round(pred - feats["miskin"], 2),
            "kelompok": kelompok,
            "margin": round(margin, 2),
            "lower_80": round(max(0.0, pred - margin), 2),
            "upper_80": round(pred + margin, 2),
            "pdrb_juta": round(float(row["pdrb_pk"]) / 1000.0, 2)
        })

    scored = pd.concat([df, df.apply(score_row, axis=1)], axis=1)
    return model, scored

model, df = load_and_score()

def predict_single(prov, inputs):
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

    pred_2026 = max(0.0, float(intercept + sum(feats[k] * coefs[k] for k in coefs)))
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

# --- HEADER & RINGKASAN NASIONAL ---
st.title("Peta Proyeksi Tingkat Kemiskinan (P0) Kabupaten 2026")
st.caption("Cakupan 416 Kabupaten Indonesia • Model Linear Regression 7 Fitur")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rata-rata P0 2025", f"{df['miskin'].mean():.2f}%")
k2.metric(
    "Rata-rata Proyeksi 2026",
    f"{df['pred_2026'].mean():.2f}%",
    f"{(df['pred_2026'].mean() - df['miskin'].mean()):+.2f} poin",
    delta_color="inverse"
)
k3.metric("Median P0 Nasional 2026", f"{df['pred_2026'].median():.2f}%")
k4.metric("Median PDRB/Kapita", f"Rp {df['pdrb_juta'].median():.1f} Jt")

st.divider()

# --- LAPISAN 1: OTOMATIS MENYOROT WILAYAH EKSTREM ---
st.subheader("Sorotan Otomatis Wilayah Ekstrem (Proyeksi 2026)")
col_hi, col_lo, col_anom = st.columns(3)

with col_hi:
    st.markdown("**5 Kabupaten P0 Tertinggi**")
    top_hi = df.nlargest(5, "pred_2026")[["wil", "prov", "pred_2026"]].rename(
        columns={"wil": "Kabupaten", "prov": "Provinsi", "pred_2026": "P0 2026 (%)"}
    )
    st.dataframe(top_hi, use_container_width=True, hide_index=True)

with col_lo:
    st.markdown("**5 Kabupaten P0 Terendah**")
    top_lo = df.nsmallest(5, "pred_2026")[["wil", "prov", "pred_2026"]].rename(
        columns={"wil": "Kabupaten", "prov": "Provinsi", "pred_2026": "P0 2026 (%)"}
    )
    st.dataframe(top_lo, use_container_width=True, hide_index=True)

with col_anom:
    st.markdown("**5 Anomali (PDRB Tinggi, P0 > Median)**")
    med_p0 = df["pred_2026"].median()
    top_anom = df[df["pred_2026"] > med_p0].nlargest(5, "pdrb_juta")[["wil", "pdrb_juta", "pred_2026"]].rename(
        columns={"wil": "Kabupaten", "pdrb_juta": "PDRB (Jt)", "pred_2026": "P0 2026 (%)"}
    )
    st.dataframe(top_anom, use_container_width=True, hide_index=True)

st.write("")

# --- LAPISAN 2: TIGA TAB ANALISIS & SIMULASI ---
tab_map, tab_quad, tab_sim = st.tabs([
    "Heatmap Wilayah (Treemap)",
    "Kuadran Kekayaan vs Kemiskinan",
    "Simulator & Data Lengkap"
])

with tab_map:
    mode_ukuran = st.radio(
        "Ukuran Blok Wilayah:",
        ["Proporsional Tingkat Kemiskinan (Fokus Risiko)", "Seragam per Kabupaten"],
        horizontal=True
    )
    df_tree = df.copy()
    df_tree["ukuran_blok"] = df_tree["pred_2026"] if "Proporsional" in mode_ukuran else 1

    fig_tree = px.treemap(
        df_tree,
        path=[px.Constant("Indonesia (416 Kabupaten)"), "prov", "wil"],
        values="ukuran_blok",
        color="pred_2026",
        color_continuous_scale="RdYlGn_r",
        color_continuous_midpoint=df_tree["pred_2026"].mean(),
        hover_data={
            "ukuran_blok": False,
            "miskin": ":.2f",
            "pred_2026": ":.2f",
            "lower_80": ":.2f",
            "upper_80": ":.2f",
            "pdrb_juta": ":.1f",
            "zona": True
        },
        labels={
            "pred_2026": "Proyeksi P0 2026 (%)",
            "miskin": "P0 2025 (%)",
            "lower_80": "Batas Bawah 80%",
            "upper_80": "Batas Atas 80%",
            "pdrb_juta": "PDRB/Kapita (Juta Rp)",
            "zona": "Zona Keandalan"
        }
    )
    fig_tree.update_layout(margin=dict(t=25, l=5, r=5, b=5), height=540)
    st.plotly_chart(fig_tree, use_container_width=True)
    st.caption("Klik kotak provinsi mana pun untuk memperbesar rincian kabupaten di dalamnya. Klik bilah judul atas untuk kembali ke tingkat nasional.")

with tab_quad:
    med_x = df["pdrb_juta"].median()
    med_y = df["pred_2026"].median()

    fig_scat = px.scatter(
        df,
        x="pdrb_juta",
        y="pred_2026",
        color="kelompok",
        log_x=True,
        hover_name="wil",
        hover_data={
            "prov": True,
            "pdrb_juta": ":.1f",
            "miskin": ":.2f",
            "pred_2026": ":.2f",
            "kelompok": False
        },
        labels={
            "pdrb_juta": "PDRB per Kapita (Juta Rp — Skala Log)",
            "pred_2026": "Proyeksi P0 2026 (%)",
            "kelompok": "Wilayah",
            "prov": "Provinsi",
            "miskin": "P0 2025 (%)"
        },
        color_discrete_map={"Non-Papua": "#2563eb", "Papua": "#dc2626"}
    )
    fig_scat.add_vline(x=med_x, line_dash="dash", line_color="gray", annotation_text=f"Median PDRB (Rp {med_x:.1f} Jt)")
    fig_scat.add_hline(y=med_y, line_dash="dash", line_color="gray", annotation_text=f"Median P0 ({med_y:.2f}%)")
    fig_scat.update_layout(height=520, margin=dict(t=25, l=10, r=10, b=10))
    st.plotly_chart(fig_scat, use_container_width=True)
    st.caption(
        "Kanan Atas: PDRB tinggi namun kemiskinan tetap tinggi (anomali/enklave SDA). "
        "Kiri Atas: PDRB rendah & kemiskinan tinggi. Kanan Bawah: PDRB tinggi & kemiskinan rendah."
    )

with tab_sim:
    SLIDER_KEYS = ["in_miskin", "in_uhh", "in_pdrb", "in_rls_p", "in_rls_l", "in_tpak_l", "in_tpak_p"]

    def reset_sliders():
        for k in SLIDER_KEYS:
            if k in st.session_state:
                del st.session_state[k]

    c_sel1, c_sel2, c_btn = st.columns([1.5, 1.5, 0.7])
    prov_list = ["Semua Provinsi"] + sorted(df["prov"].unique().tolist())
    sel_prov = c_sel1.selectbox("Filter Provinsi", prov_list, on_change=reset_sliders)
    sub_df = df if sel_prov == "Semua Provinsi" else df[df["prov"] == sel_prov]
    sel_wil = c_sel2.selectbox("Pilih Kabupaten", sorted(sub_df["wil"].unique().tolist()), on_change=reset_sliders)
    c_btn.write("")
    c_btn.write("")
    c_btn.button("Reset 2025", on_click=reset_sliders, use_container_width=True)

    row = df[df["wil"] == sel_wil].iloc[0]

    s1, s2, s3, s4 = st.columns(4)
    in_miskin = s1.slider("P0 2025 (%)", 0.5, 50.0, float(row["miskin"]), 0.05, key="in_miskin")
    in_uhh = s2.slider("UHH (tahun)", 60.0, 80.0, float(row["uhh"]), 0.05, key="in_uhh")
    in_pdrb = s3.number_input("PDRB/Kapita (ribu Rp)", 1000.0, 1500000.0, float(row["pdrb_pk"]), 500.0, key="in_pdrb")
    in_rls_p = s4.slider("RLS Perempuan (thn)", 1.0, 15.0, float(row["rls_p"]), 0.05, key="in_rls_p")

    s5, s6, s7, _ = st.columns(4)
    in_rls_l = s5.slider("RLS Laki-laki (thn)", 1.0, 15.0, float(row["rls_l"]), 0.05, key="in_rls_l")
    in_tpak_l = s6.slider("TPAK Laki-laki (%)", 50.0, 100.0, float(row["tpak_l"]), 0.1, key="in_tpak_l")
    in_tpak_p = s7.slider("TPAK Perempuan (%)", 20.0, 95.0, float(row["tpak_p"]), 0.1, key="in_tpak_p")

    res = predict_single(row["prov"], {
        "miskin": in_miskin, "uhh": in_uhh, "pdrb_pk": in_pdrb,
        "rls_p": in_rls_p, "rls_l": in_rls_l, "tpak_l": in_tpak_l, "tpak_p": in_tpak_p
    })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P0 Basis 2025", f"{res['p0_2025']:.2f}%")
    m2.metric("Hasil Simulasi 2026", f"{res['p0_2026']:.2f}%", f"{res['perubahan']:+.2f} poin", delta_color="inverse")
    m3.metric("Interval 80%", f"{res['lower_80']:.2f}% – {res['upper_80']:.2f}%", f"±{res['margin']:.2f} poin")
    m4.metric("Zona Keandalan", str(row.get("zona", "-")), f"MAE: {row.get('mae_kab', 0):.2f}")

    st.divider()
    st.markdown("**Tabel Referensi Lengkap 416 Kabupaten**")
    st.dataframe(
        df[["wil", "prov", "pdrb_juta", "miskin", "pred_2026", "lower_80", "upper_80", "zona"]].rename(columns={
            "wil": "Kabupaten",
            "prov": "Provinsi",
            "pdrb_juta": "PDRB/Kapita (Jt)",
            "miskin": "P0 2025 (%)",
            "pred_2026": "Proyeksi 2026 (%)",
            "lower_80": "Batas Bawah",
            "upper_80": "Batas Atas",
            "zona": "Zona"
        }),
        use_container_width=True,
        hide_index=True,
        height=340
    )
