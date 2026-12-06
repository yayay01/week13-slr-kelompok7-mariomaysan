from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from regression_core import (
    REPORT_BENCHMARKS,
    build_2026_projection,
    evaluate_slr,
    prepare_master,
)

st.set_page_config(
    page_title="Retail Crime Rate | Simple Linear Regression",
    page_icon="📈",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "Master_Dataset.csv"

st.title("Retail Risk & Opportunity Screening")
st.subheader("Simple Linear Regression | Kelompok 7")
st.caption(
    "Prediksi Selected Crime Rate tahun berikutnya berdasarkan rate pada tahun sebelumnya. "
    "Unit rate: kasus terlapor per 100.000 penduduk FBI."
)

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload Master_Dataset.csv", type=["csv"])
    st.caption(
        "Gunakan Master Dataset final Kelompok 7 (27.911 observasi, 89 kolom). "
        "Jika CSV sudah berada di folder data/, aplikasi akan membacanya otomatis."
    )
    st.divider()
    st.markdown("**Metode terpilih**")
    st.write("Simple Linear Regression")
    st.write("Feature: Selected_Crime_Rate tahun t")
    st.write("Target: Selected_Crime_Rate tahun t+1")


@st.cache_data(show_spinner="Membaca Master Dataset...")
def load_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes), dtype={"Place_FIPS": "string"})


@st.cache_data(show_spinner="Membaca Master Dataset...")
def load_local_csv(path: str, modified_time: float) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"Place_FIPS": "string"})


raw = None
source_label = None
try:
    if uploaded is not None:
        raw = load_csv_bytes(uploaded.getvalue())
        source_label = "CSV yang diunggah melalui sidebar"
    elif DATA_PATH.exists():
        raw = load_local_csv(str(DATA_PATH), DATA_PATH.stat().st_mtime)
        source_label = "data/Master_Dataset.csv dari repository"
    else:
        st.info(
            "Upload Master_Dataset.csv melalui sidebar, atau letakkan file tersebut "
            "di folder data/ pada repository GitHub."
        )
        st.stop()

    master = prepare_master(raw)
    result = evaluate_slr(master)
    projection, final_model = build_2026_projection(master)
except Exception as exc:
    st.error(f"Aplikasi belum dapat memproses dataset: {exc}")
    st.stop()

st.success(f"Dataset berhasil dibaca dari: {source_label}")

page = st.sidebar.radio(
    "Navigasi",
    ["Overview", "Model Evaluation", "2026 Projection", "Data Quality"],
)

if page == "Overview":
    st.markdown("### Project overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Master rows", f"{len(master):,}")
    c2.metric("Master columns", f"{len(raw.columns):,}")
    c3.metric("Temporal pairs", f"{len(result.train)+len(result.validation)+len(result.test):,}")
    c4.metric("2025 cities", f"{len(projection):,}")

    st.markdown("### Regression workflow")
    st.write(
        "Model menggunakan satu prediktor, yaitu Selected Crime Rate pada tahun t, "
        "untuk memperkirakan Selected Crime Rate pada tahun t+1. Pembagian data "
        "mengikuti urutan waktu agar observasi masa depan tidak digunakan saat training."
    )
    split = pd.DataFrame(
        [
            {"Subset": "Training", "Feature year": "2022", "Target year": "2023", "Rows": len(result.train)},
            {"Subset": "Validation", "Feature year": "2023", "Target year": "2024", "Rows": len(result.validation)},
            {"Subset": "Testing", "Feature year": "2024", "Target year": "2025", "Rows": len(result.test)},
        ]
    )
    st.dataframe(split, use_container_width=True, hide_index=True)

    fig = px.line(
        result.test.sort_values("Current_Selected_Crime_Rate").reset_index(drop=True),
        y=["Next_Year_Selected_Crime_Rate", "Predicted_Rate"],
        labels={"value": "Selected Crime Rate", "index": "Test observations", "variable": "Series"},
        title="Actual vs predicted Selected Crime Rate | Test 2025",
    )
    st.plotly_chart(fig, use_container_width=True)

elif page == "Model Evaluation":
    st.markdown("### Model evaluation")
    st.write(
        "SLR dipilih dalam laporan kelompok karena menghasilkan MAE validation paling rendah "
        "di antara SLR, MLR, Persistence, dan Polynomial Regression degree 2. "
        "Tabel pertama menunjukkan benchmark yang tercantum pada laporan; tabel berikutnya "
        "dihitung ulang dari CSV yang diunggah."
    )

    st.markdown("#### Benchmark hasil laporan Kelompok 7")
    st.dataframe(REPORT_BENCHMARKS, use_container_width=True, hide_index=True)
    st.caption(
        "Benchmark laporan: SLR validation MAE 429,223; test MAE 472,558; "
        "RMSE 5.847,717; R² 0,745. Angka ini bukan hasil eksekusi ulang aplikasi."
    )

    st.markdown("#### Evaluasi ulang dari dataset yang dimuat")
    metrics = pd.DataFrame(
        [
            {"Subset": "Training 2022→2023", **result.train_metrics},
            {"Subset": "Validation 2023→2024", **result.validation_metrics},
            {"Subset": "Testing 2024→2025", **result.test_metrics},
        ]
    )
    st.dataframe(metrics.round(3), use_container_width=True, hide_index=True)

    a, b, c = st.columns(3)
    a.metric("Validation MAE", f"{result.validation_metrics['MAE']:,.2f}")
    b.metric("Test MAE", f"{result.test_metrics['MAE']:,.2f}")
    c.metric("Test R²", f"{result.test_metrics['R2']:.3f}")

    baseline = pd.DataFrame(
        [
            {"Model": "Simple Linear Regression", "Validation MAE": result.validation_metrics["MAE"], "Test MAE": result.test_metrics["MAE"]},
            {"Model": "Persistence baseline", "Validation MAE": result.validation_persistence_mae, "Test MAE": result.test_persistence_mae},
        ]
    )
    st.markdown("#### Perbandingan dengan Persistence baseline (hitung ulang)")
    st.dataframe(baseline.round(3), use_container_width=True, hide_index=True)

    train_mae = result.train_metrics["MAE"]
    val_mae = result.validation_metrics["MAE"]
    gap = val_mae - train_mae
    ratio = val_mae / train_mae if train_mae > 0 else np.nan
    st.markdown("#### Fit and generalization assessment")
    st.write(f"Training MAE: **{train_mae:,.2f}**")
    st.write(f"Validation MAE: **{val_mae:,.2f}**")
    st.write(f"Validation–training MAE gap: **{gap:,.2f}** (ratio {ratio:.2f}×)")
    if np.isfinite(ratio) and ratio <= 1.25:
        st.info(
            "Gap training–validation relatif terbatas pada dataset ini. Ini tidak otomatis "
            "membuktikan good fit; bandingkan juga dengan Persistence dan hasil testing."
        )
    elif np.isfinite(ratio):
        st.warning(
            "Error validation lebih besar daripada training. Periksa kemungkinan generalization gap; "
            "hasil testing dan residual perlu ikut dipertimbangkan."
        )

    st.write(
        f"Koefisien model hasil training saat aplikasi berjalan: ŷ = "
        f"{result.model.intercept_:,.4f} + {result.model.coef_[0]:,.6f}x. "
        "Koefisien ini dihitung dari subset training 2022→2023 pada dataset yang dimuat."
    )

    fig = px.scatter(
        result.test,
        x="Next_Year_Selected_Crime_Rate",
        y="Predicted_Rate",
        opacity=0.55,
        title="Actual vs predicted | Test 2025",
        labels={"Next_Year_Selected_Crime_Rate": "Actual rate", "Predicted_Rate": "Predicted rate"},
    )
    st.plotly_chart(fig, use_container_width=True)
    residual_fig = px.histogram(
        result.test,
        x="Residual",
        nbins=50,
        title="Residual distribution | Test 2025",
        labels={"Residual": "Actual − predicted"},
    )
    st.plotly_chart(residual_fig, use_container_width=True)
    st.caption("R² bukan accuracy. RMSE yang jauh lebih besar dari MAE mengindikasikan adanya residual ekstrem.")

elif page == "2026 Projection":
    st.markdown("### Illustrative Selected Crime Rate projection for 2026")
    st.warning(
        "Proyeksi 2026 adalah keluaran model yang dilatih ulang dengan seluruh pasangan tahun berurutan. "
        "Hasil ini belum dapat divalidasi terhadap data aktual 2026 dan bukan prediksi tingkat kejahatan toko."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Cities projected", f"{len(projection):,}")
    c2.metric("Final training pairs", f"{len(result.train)+len(result.validation)+len(result.test):,}")
    c3.metric("Projected median rate", f"{projection['Predicted_Selected_Crime_Rate_2026'].median():,.2f}")

    st.write(
        f"Final refit equation: ŷ = {final_model.intercept_:,.4f} + "
        f"{final_model.coef_[0]:,.6f}x"
    )
    low = float(projection["Predicted_Selected_Crime_Rate_2026"].quantile(1/3))
    high = float(projection["Predicted_Selected_Crime_Rate_2026"].quantile(2/3))
    st.caption(
        "Distribusi proyeksi ditampilkan sebagai nilai numerik. Batas tercile di bawah hanya "
        "alat eksplorasi relatif pada proyeksi ini, bukan kategori resmi risiko."
    )
    view = projection.copy()
    view["Exploratory_Band"] = np.select(
        [view["Predicted_Selected_Crime_Rate_2026"].le(low), view["Predicted_Selected_Crime_Rate_2026"].le(high)],
        ["Lower third", "Middle third"],
        default="Upper third",
    )
    fig = px.histogram(
        view,
        x="Predicted_Selected_Crime_Rate_2026",
        color="Exploratory_Band",
        nbins=50,
        title="Distribution of illustrative 2026 predictions",
        labels={"Predicted_Selected_Crime_Rate_2026": "Predicted rate per 100,000"},
    )
    st.plotly_chart(fig, use_container_width=True)

    search = st.text_input("Filter city or state", placeholder="Example: Texas or McKinney")
    if search:
        mask = view["City"].astype(str).str.contains(search, case=False, na=False) | view["State"].astype(str).str.contains(search, case=False, na=False)
        view = view.loc[mask]
    st.dataframe(view.head(500), use_container_width=True, hide_index=True)
    st.download_button(
        "Download 2026 projection CSV",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name="SLR_Projection_2026_Kelompok7.csv",
        mime="text/csv",
    )

elif page == "Data Quality":
    st.markdown("### Data quality checks")
    quality = pd.DataFrame(
        [
            {"Check": "Duplicate Place_FIPS-Year", "Result": int(master.duplicated(["Place_FIPS", "Year"]).sum())},
            {"Check": "Missing Selected_Crime_Rate", "Result": int(master["Selected_Crime_Rate"].isna().sum())},
            {"Check": "Unique Place FIPS", "Result": int(master["Place_FIPS"].nunique())},
            {"Check": "Year range minimum", "Result": int(master["Year"].min())},
            {"Check": "Year range maximum", "Result": int(master["Year"].max())},
            {"Check": "Valid temporal pairs", "Result": int(len(result.train)+len(result.validation)+len(result.test))},
        ]
    )
    st.dataframe(quality, use_container_width=True, hide_index=True)
    st.markdown("#### Required model columns")
    st.code("Place_FIPS | Year | State | City | Selected_Crime_Rate")
    st.markdown("#### Dataset preview")
    st.dataframe(master.head(20), use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Kelompok 7 | Data Analysis Project. Output merupakan alat screening awal. "
    "Kejahatan FBI adalah kasus terlapor; hasil model tidak menggantikan pemeriksaan lokasi, "
    "keamanan setempat, atau studi kelayakan bisnis."
)
