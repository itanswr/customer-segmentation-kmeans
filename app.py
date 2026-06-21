# -*- coding: utf-8 -*-
"""
Customer Segmentation Using K-Means Clustering Based on Digital Transaction Data
Streamlit Application — converted from Google Colab research notebook
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import warnings
import datetime as dt

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    silhouette_samples,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
pd.set_option("display.float_format", lambda x: "%.3f" % x)

CLUSTER_COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#C0392B", "#16A085",
]
MAIN_COLOR   = "#2C3E50"
ACCENT_COLOR = "#E74C3C"

REQUIRED_COLS = [
    "customerid", "invoiceno", "invoicedate",
    "quantity", "unitprice", "stockcode", "description", "country",
]

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation — K-Means",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Customer Segmentation Using K-Means Clustering Based on Digital Transaction Data")
st.markdown(
    """
    Aplikasi ini digunakan untuk melakukan **segmentasi pelanggan** berdasarkan data transaksi digital
    menggunakan algoritma **K-Means Clustering** dengan model **RFM (Recency, Frequency, Monetary)**.
    Unggah dataset transaksi Anda di bawah ini untuk memulai analisis.
    """
)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.header("⚙️ Pengaturan Analisis")

scenario_choice = st.sidebar.selectbox(
    "Skenario Fitur",
    ["Auto Compare (Recommended)", "Basic RFM (3 Fitur)", "RFM Extended (6 Fitur)"],
)

k_range = st.sidebar.slider("Rentang K yang Diuji", min_value=2, max_value=10, value=(2, 10))
k_min, k_max = k_range

scaler_choice = st.sidebar.selectbox("Scaler", ["MinMaxScaler (Default)", "StandardScaler"])

use_outlier_filter = st.sidebar.checkbox("Gunakan IQR Outlier Filtering", value=True)

show_tsne = st.sidebar.checkbox("Tampilkan Visualisasi t-SNE (lambat)", value=False)

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def find_local_dataset():
    """
    Cari dataset secara otomatis di folder yang sama dengan app.py.
    Mendukung format: .xlsx, .xls, .csv
    """
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    extensions = [".xlsx", ".xls", ".csv"]
    for fname in os.listdir(base_dir):
        if any(fname.lower().endswith(ext) for ext in extensions):
            full_path = os.path.join(base_dir, fname)
            return full_path, fname
    return None, None


def load_data(source):
    """
    Load data dari file path (str) atau file-like object (UploadedFile).
    """
    if isinstance(source, str):
        # Dari path lokal
        name = source.lower()
        if name.endswith(".xlsx") or name.endswith(".xls"):
            df = pd.read_excel(source, engine="openpyxl")
        else:
            df = pd.read_csv(source, encoding="latin1")
    else:
        # Dari st.file_uploader
        name = source.name.lower()
        if name.endswith(".xlsx") or name.endswith(".xls"):
            df = pd.read_excel(source, engine="openpyxl")
        else:
            df = pd.read_csv(source, encoding="latin1")
    return df


def validate_columns(df):
    df.columns = df.columns.str.lower().str.strip()
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    return missing


def preprocess_data(df):
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    before = len(df)
    df.dropna(subset=["customerid"], inplace=True)
    df = df[~df["invoiceno"].astype(str).str.startswith("C")]
    df = df[(df["quantity"] > 0) & (df["unitprice"] > 0)]
    df.drop_duplicates(inplace=True)
    df["invoicedate"]  = pd.to_datetime(df["invoicedate"])
    df["customerid"]   = df["customerid"].astype(int)
    df["total_price"]  = df["quantity"] * df["unitprice"]
    df["description"]  = df["description"].fillna("UNKNOWN").str.strip().str.upper()
    after = len(df)
    df_uk = df[df["country"] == "United Kingdom"].copy()
    return df, df_uk, before, after


def create_rfm_features(df_uk):
    ref_date = df_uk["invoicedate"].max() + dt.timedelta(days=7)
    first_purchase = df_uk.groupby("customerid")["invoicedate"].min().rename("first_purchase")

    rfm = df_uk.groupby("customerid").agg(
        Recency        =("invoicedate",  lambda x: (ref_date - x.max()).days),
        Frequency      =("invoiceno",    "nunique"),
        Monetary       =("total_price",  "sum"),
        AvgOrderValue  =("total_price",  "mean"),
        UniqueProducts =("stockcode",    "nunique"),
        AvgQuantity    =("quantity",     "mean"),
    ).reset_index()

    rfm = rfm.merge(first_purchase.reset_index(), on="customerid")
    rfm["Tenure"] = (ref_date - rfm["first_purchase"]).dt.days
    rfm.drop(columns=["first_purchase"], inplace=True)
    return rfm, ref_date


def remove_outliers(rfm):
    rfm_clean = rfm.copy()
    outlier_cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts", "Tenure"]
    for col in outlier_cols:
        Q1  = rfm_clean[col].quantile(0.05)
        Q3  = rfm_clean[col].quantile(0.95)
        IQR = Q3 - Q1
        rfm_clean = rfm_clean[
            (rfm_clean[col] >= Q1 - 1.5 * IQR) &
            (rfm_clean[col] <= Q3 + 1.5 * IQR)
        ]
    return rfm_clean.reset_index(drop=True)


def prepare_scaled_features(rfm, feat_list, scaler_name="MinMaxScaler (Default)"):
    X = rfm[feat_list].copy()
    X_log = X.copy()
    for f in feat_list:
        if abs(X_log[f].skew()) > 0.75:
            X_log[f] = np.log1p(X_log[f])
    if "StandardScaler" in scaler_name:
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()
    X_sc = scaler.fit_transform(X_log)
    return X_sc, scaler, X_log


def run_kmeans_evaluation(X_sc, k_list):
    sil_list, db_list, ch_list, inertia_list = [], [], [], []
    for k in k_list:
        km  = KMeans(n_clusters=k, init="k-means++", n_init=25, max_iter=500, random_state=42)
        lbl = km.fit_predict(X_sc)
        sil_list.append(silhouette_score(X_sc, lbl))
        db_list.append(davies_bouldin_score(X_sc, lbl))
        ch_list.append(calinski_harabasz_score(X_sc, lbl))
        inertia_list.append(km.inertia_)
    return sil_list, db_list, ch_list, inertia_list


def calculate_composite_score(sil_list, db_list, ch_list):
    sn = np.array(sil_list); sn = (sn - sn.min()) / (sn.max() - sn.min() + 1e-9)
    dn = np.array(db_list);  dn = 1 - (dn - dn.min()) / (dn.max() - dn.min() + 1e-9)
    cn = np.array(ch_list);  cn = (cn - cn.min()) / (cn.max() - cn.min() + 1e-9)
    comp = (sn + dn + cn) / 3
    return comp.tolist()


def run_experiment(feat_list, label, rfm_df, k_list, scaler_name):
    X_sc, scaler, _ = prepare_scaled_features(rfm_df, feat_list, scaler_name)
    sil_list, db_list, ch_list, inertia_list = run_kmeans_evaluation(X_sc, k_list)
    comp = calculate_composite_score(sil_list, db_list, ch_list)
    best_k_idx = int(np.argmax(comp))
    best_k = k_list[best_k_idx]
    return {
        "label": label, "features": feat_list,
        "X_scaled": X_sc, "scaler": scaler,
        "best_k": best_k,
        "best_sil": sil_list[best_k_idx],
        "best_db":  db_list[best_k_idx],
        "best_ch":  ch_list[best_k_idx],
        "best_inertia": inertia_list[best_k_idx],
        "sil_list": sil_list, "db_list": db_list,
        "ch_list": ch_list, "inertia_list": inertia_list,
        "composite": comp,
    }


def label_cluster(row, r_med, f_med, m_med, t_med):
    r, f, m, t = (row["Recency_Mean"], row["Frequency_Mean"],
                  row["Monetary_Mean"], row.get("Tenure_Mean", 0))
    if   r < r_med and f > f_med and m > m_med and t > t_med: return "Champions"
    elif r < r_med and f > f_med and m > m_med:               return "Loyal Customers"
    elif r < r_med and m > m_med:                              return "Big Spenders"
    elif r < r_med and f > f_med:                              return "Potential Loyalist"
    elif r > r_med and f > f_med and m > m_med:               return "At Risk"
    elif r > r_med and f > f_med:                              return "Need Attention"
    elif r > r_med and f < f_med and m < m_med:               return "Hibernating"
    elif r < r_med and t < t_med:                              return "New Customers"
    else:                                                       return "Occasional"


def generate_insight(best_exp_label, best_k, final_sil, final_db, final_ch, cluster_summary, features):
    hibernating = cluster_summary[cluster_summary["Label"] == "Hibernating"]
    loyal = cluster_summary[cluster_summary["Label"].isin(["Loyal Customers", "Champions"])]

    quality = "baik" if final_sil >= 0.4 else ("cukup" if final_sil >= 0.25 else "rendah")
    db_interp = "menunjukkan pemisahan cluster yang baik" if final_db < 1.0 else "menunjukkan ada tumpang tindih antar cluster"
    ch_interp = "menunjukkan cluster yang kompak dan terpisah jelas" if final_ch > 1000 else "menunjukkan kualitas cluster yang moderat"

    insight = f"""
### 🔍 Insight Otomatis Hasil Analisis

**1. Skenario Fitur Terpilih:** {best_exp_label}
> {"Fitur sederhana (Recency, Frequency, Monetary) sudah cukup merepresentasikan perilaku transaksi pelanggan secara efektif." if "3 fitur" in best_exp_label or "Basic" in best_exp_label else "Fitur tambahan (AvgOrderValue, UniqueProducts, Tenure) membantu memperjelas pemisahan cluster pelanggan."}

**2. Nilai K Optimal:** K = {best_k}
> Model K-Means menghasilkan {best_k} segmen pelanggan yang optimal berdasarkan Composite Score dari tiga metrik evaluasi.

**3. Kualitas Cluster (Silhouette Score = {final_sil:.4f})**
> Kualitas cluster tergolong **{quality}**. Nilai mendekati 1.0 menandakan cluster yang sangat terpisah.

**4. Davies-Bouldin Index = {final_db:.4f}**
> Nilai DBI {db_interp}. Semakin rendah nilai DBI, semakin baik pemisahan antar cluster.

**5. Calinski-Harabasz Score = {final_ch:.2f}**
> Nilai CH {ch_interp}. Semakin tinggi semakin baik.

**6. Karakteristik Cluster Utama**
"""
    if not hibernating.empty and not loyal.empty:
        h = hibernating.iloc[0]
        l = loyal.iloc[0]
        insight += f"""
- **Hibernating Customers** (Cluster {hibernating.index[0]}): Pelanggan dengan Recency tinggi ({h['Recency_Mean']:.0f} hari), Frequency rendah ({h['Frequency_Mean']:.1f}x), dan Monetary rendah (£{h['Monetary_Mean']:.0f}). Membutuhkan strategi reaktivasi seperti promo khusus atau email winback.
- **{l['Label']}** (Cluster {loyal.index[0]}): Pelanggan aktif dengan Recency rendah ({l['Recency_Mean']:.0f} hari), Frequency tinggi ({l['Frequency_Mean']:.1f}x), Monetary tinggi (£{l['Monetary_Mean']:.0f}). Prioritaskan program loyalitas dan reward eksklusif.
"""
    insight += """
**7. Implikasi Strategi Bisnis**
- 🎯 **Loyal/Champions**: Pertahankan dengan program VIP, early access produk baru, dan reward poin.
- 💤 **Hibernating**: Kirim kampanye reaktivasi, diskon personal, atau survei kepuasan untuk memahami alasan berhenti belanja.
- ⚠️ **At Risk**: Intervensi cepat dengan penawaran limited-time untuk mencegah churn.
- 🌱 **New Customers**: Onboarding experience yang baik dan promosi pembelian kedua untuk mendorong loyalitas.
"""
    return insight


# ─────────────────────────────────────────────
# SUMBER DATA — AUTO DETECT atau UPLOAD MANUAL
# ─────────────────────────────────────────────
st.markdown("---")

local_path, local_fname = find_local_dataset()
data_source = None  # akan diisi path (str) atau UploadedFile

if local_path:
    st.success(
        f"✅ Dataset ditemukan secara otomatis di folder aplikasi: **`{local_fname}`**\n\n"
        "Dataset ini akan langsung digunakan. Anda tetap bisa mengunggah file lain di bawah untuk menggantikannya."
    )

uploaded_file = st.file_uploader(
    "📂 Upload Dataset Lain (opsional — gunakan jika ingin mengganti dataset otomatis)",
    type=["csv", "xlsx", "xls"],
    help="Dataset harus memiliki kolom: CustomerID, InvoiceNo, InvoiceDate, Quantity, UnitPrice, StockCode, Description, Country",
)

if uploaded_file is not None:
    data_source = uploaded_file
    st.info(f"Menggunakan file yang diunggah: **{uploaded_file.name}**")
elif local_path is not None:
    data_source = local_path
else:
    st.warning(
        "⚠️ Tidak ada dataset yang ditemukan di folder aplikasi dan belum ada file yang diunggah.\n\n"
        "Silakan unggah file dataset di atas, atau letakkan file dataset (.xlsx / .xls / .csv) "
        "di folder yang sama dengan `app.py` lalu jalankan ulang aplikasi."
    )
    st.stop()

# ─────────────────────────────────────────────
# LOAD & VALIDATE
# ─────────────────────────────────────────────
with st.spinner("Memuat data..."):
    try:
        df_raw = load_data(data_source)
    except Exception as e:
        st.error(f"Gagal memuat file: {e}")
        st.stop()

missing_cols = validate_columns(df_raw.copy())
if missing_cols:
    st.error(
        f"❌ Kolom berikut tidak ditemukan dalam dataset: **{', '.join(missing_cols)}**\n\n"
        f"Dataset harus memiliki kolom: {', '.join(REQUIRED_COLS)}\n\n"
        f"Kolom yang terdeteksi: {', '.join(df_raw.columns.str.lower().tolist())}"
    )
    st.stop()

st.success(f"✅ Dataset berhasil dimuat: **{df_raw.shape[0]:,} baris × {df_raw.shape[1]} kolom**")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tabs = st.tabs([
    "📋 Dataset Overview",
    "🔧 Preprocessing",
    "📐 Feature Engineering",
    "📊 Model Evaluation",
    "🏷️ Cluster Result",
    "🖼️ Visualization",
    "💡 Insight",
])

# ═══════════════════════════════════════════════
# TAB 1 — DATASET OVERVIEW
# ═══════════════════════════════════════════════
with tabs[0]:
    st.subheader("📋 Informasi Dataset")
    df_raw_display = df_raw.copy()
    df_raw_display.columns = df_raw_display.columns.str.lower().str.strip()

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Baris", f"{df_raw.shape[0]:,}")
    col2.metric("Jumlah Kolom", df_raw.shape[1])
    col3.metric("Kolom", ", ".join(df_raw_display.columns.tolist()[:4]) + "...")

    st.dataframe(df_raw_display.head(10), use_container_width=True)

    with st.expander("📊 Statistik Deskriptif"):
        st.dataframe(df_raw_display.describe().T.round(3), use_container_width=True)

    st.subheader("🔍 Missing Values")
    missing = pd.DataFrame({
        "Jumlah": df_raw_display.isnull().sum(),
        "Persentase (%)": (df_raw_display.isnull().sum() / len(df_raw_display) * 100).round(2),
    })
    missing = missing[missing["Jumlah"] > 0]
    if missing.empty:
        st.success("Tidak ada missing value pada dataset.")
    else:
        st.dataframe(missing, use_container_width=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        missing["Persentase (%)"].plot(kind="bar", color=ACCENT_COLOR, edgecolor="white", ax=ax)
        ax.set_title("Persentase Missing Values per Kolom", fontsize=13, fontweight="bold", color=MAIN_COLOR)
        ax.set_xlabel("Kolom"); ax.set_ylabel("Persentase (%)")
        for i, v in enumerate(missing["Persentase (%)"]):
            ax.text(i, v + 0.1, f"{v:.2f}%", ha="center", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ═══════════════════════════════════════════════
# PREPROCESSING (shared across tabs)
# ═══════════════════════════════════════════════
with st.spinner("Melakukan preprocessing..."):
    df_clean, df_uk, rows_before, rows_after = preprocess_data(df_raw)

# ═══════════════════════════════════════════════
# TAB 2 — PREPROCESSING
# ═══════════════════════════════════════════════
with tabs[1]:
    st.subheader("🔧 Data Preprocessing & Cleaning")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Sebelum Cleaning**")
        st.metric("Jumlah Baris", f"{rows_before:,}")
    with col2:
        st.markdown("**Sesudah Cleaning**")
        st.metric("Jumlah Baris", f"{rows_after:,}")
        st.metric("Baris Dihapus", f"{rows_before - rows_after:,}")

    col3, col4, col5 = st.columns(3)
    col3.metric("Pelanggan Unik (All)", f"{df_clean['customerid'].nunique():,}")
    col4.metric("Pelanggan Unik (UK)", f"{df_uk['customerid'].nunique():,}")
    col5.metric("Transaksi UK", f"{len(df_uk):,}")

    st.info(
        f"**Periode transaksi (UK):** "
        f"{df_uk['invoicedate'].min().date()} s/d {df_uk['invoicedate'].max().date()}"
    )

    st.markdown("**Langkah Preprocessing yang Diterapkan:**")
    st.markdown("""
    - ✅ Ubah nama kolom menjadi lowercase
    - ✅ Hapus baris dengan CustomerID kosong
    - ✅ Hapus transaksi Cancel (InvoiceNo diawali huruf 'C')
    - ✅ Hapus Quantity ≤ 0 dan UnitPrice ≤ 0
    - ✅ Hapus duplikat
    - ✅ Konversi InvoiceDate ke datetime
    - ✅ Konversi CustomerID ke integer
    - ✅ Hitung total_price = Quantity × UnitPrice
    - ✅ Isi Description kosong dengan 'UNKNOWN'
    - ✅ Filter data Country = United Kingdom
    """)

    with st.expander("Lihat sampel data setelah cleaning (UK)"):
        st.dataframe(df_uk.head(10), use_container_width=True)

    # Top 10 countries
    st.subheader("🌍 Top 10 Negara berdasarkan Total Revenue")
    top_countries = df_clean.groupby("country")["total_price"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(12, 5))
    colors_bar = [ACCENT_COLOR if c == "United Kingdom" else "#AED6F1" for c in top_countries.index]
    top_countries.plot(kind="bar", color=colors_bar, edgecolor="white", ax=ax)
    ax.set_title("Top 10 Negara berdasarkan Total Revenue", fontsize=13, fontweight="bold", color=MAIN_COLOR)
    ax.set_xlabel("Negara"); ax.set_ylabel("Total Revenue")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ═══════════════════════════════════════════════
# FEATURE ENGINEERING (shared)
# ═══════════════════════════════════════════════
with st.spinner("Membuat fitur RFM..."):
    rfm_raw, ref_date = create_rfm_features(df_uk)
    n_before_outlier = len(rfm_raw)

    if use_outlier_filter:
        rfm = remove_outliers(rfm_raw)
    else:
        rfm = rfm_raw.copy()
    n_after_outlier = len(rfm)

# ═══════════════════════════════════════════════
# TAB 3 — FEATURE ENGINEERING
# ═══════════════════════════════════════════════
with tabs[2]:
    st.subheader("📐 Feature Engineering — RFM & RFM Extended")
    st.info(f"**Tanggal Referensi (ref_date):** {ref_date.date()} (tanggal transaksi maksimum + 7 hari)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Basic RFM (3 Fitur)**")
        st.markdown("- Recency: Hari sejak transaksi terakhir\n- Frequency: Jumlah transaksi unik\n- Monetary: Total nilai belanja")
    with col2:
        st.markdown("**RFM Extended (6 Fitur)**")
        st.markdown("- Recency, Frequency, Monetary\n- AvgOrderValue: Rata-rata nilai per transaksi\n- UniqueProducts: Jumlah produk unik\n- Tenure: Lama menjadi pelanggan (hari)")

    if use_outlier_filter:
        st.success(
            f"IQR Outlier Filtering diterapkan: **{n_before_outlier:,}** → **{n_after_outlier:,}** pelanggan "
            f"(dihapus {n_before_outlier - n_after_outlier:,})"
        )
    else:
        st.warning("Outlier filtering tidak digunakan.")
        st.metric("Jumlah Pelanggan", f"{n_after_outlier:,}")

    with st.expander("Statistik Fitur RFM"):
        st.dataframe(rfm.describe().round(2), use_container_width=True)

    # Feature distribution
    st.subheader("📊 Distribusi Fitur Pelanggan")
    feature_info = [
        ("Recency",        "Hari sejak pembelian terakhir", "#E74C3C"),
        ("Frequency",      "Jumlah transaksi unik",         "#3498DB"),
        ("Monetary",       "Total nilai belanja",            "#2ECC71"),
        ("AvgOrderValue",  "Rata-rata nilai per transaksi",  "#F39C12"),
        ("UniqueProducts", "Jumlah produk unik",             "#9B59B6"),
        ("Tenure",         "Lama menjadi pelanggan (hari)",  "#E67E22"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.suptitle("Distribusi Nilai Fitur Pelanggan", fontsize=14, fontweight="bold", color=MAIN_COLOR)
    axes_flat = axes.flatten()
    for i, (feat, xlabel, color) in enumerate(feature_info):
        ax = axes_flat[i]
        ax.hist(rfm[feat], bins=40, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(rfm[feat].mean(), color="black", ls="--", lw=1.5, label=f"Mean: {rfm[feat].mean():.1f}")
        ax.set_title(feat, fontsize=11, fontweight="bold", color=MAIN_COLOR)
        ax.set_xlabel(xlabel); ax.set_ylabel("Jumlah Pelanggan")
        ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ═══════════════════════════════════════════════
# EXPERIMENT (shared)
# ═══════════════════════════════════════════════
feat_rfm      = ["Recency", "Frequency", "Monetary"]
feat_extended = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts", "Tenure"]
k_list = list(range(k_min, k_max + 1))

with st.spinner("Menjalankan eksperimen fitur..."):
    exp_rfm = run_experiment(feat_rfm,      "Basic RFM (3 fitur)",      rfm, k_list, scaler_choice)
    exp_ext = run_experiment(feat_extended, "RFM Extended (6 fitur)",   rfm, k_list, scaler_choice)

    if scenario_choice == "Basic RFM (3 Fitur)":
        best_exp = exp_rfm
    elif scenario_choice == "RFM Extended (6 Fitur)":
        best_exp = exp_ext
    else:  # Auto Compare
        best_exp = exp_rfm if exp_rfm["best_sil"] >= exp_ext["best_sil"] else exp_ext

features  = best_exp["features"]
X_scaled  = best_exp["X_scaled"]
BEST_K    = best_exp["best_k"]

# Final KMeans
kmeans = KMeans(n_clusters=BEST_K, init="k-means++", n_init=25, max_iter=500, random_state=42)
kmeans.fit(X_scaled)
rfm["Cluster"] = kmeans.labels_

final_sil = silhouette_score(X_scaled, kmeans.labels_)
final_db  = davies_bouldin_score(X_scaled, kmeans.labels_)
final_ch  = calinski_harabasz_score(X_scaled, kmeans.labels_)

# Cluster profile
agg_dict = {
    "Jumlah_Pelanggan": ("customerid", "count"),
    "Recency_Mean":     ("Recency",    "mean"),
    "Frequency_Mean":   ("Frequency",  "mean"),
    "Monetary_Mean":    ("Monetary",   "mean"),
    "Monetary_Total":   ("Monetary",   "sum"),
}
if "AvgOrderValue"  in features: agg_dict["AvgOrderValue_Mean"]  = ("AvgOrderValue",  "mean")
if "UniqueProducts" in features: agg_dict["UniqueProducts_Mean"] = ("UniqueProducts", "mean")
if "Tenure"         in features: agg_dict["Tenure_Mean"]         = ("Tenure",         "mean")

cluster_summary = rfm.groupby("Cluster").agg(**agg_dict).round(2)
for col in ["AvgOrderValue_Mean", "UniqueProducts_Mean", "Tenure_Mean"]:
    if col not in cluster_summary.columns:
        cluster_summary[col] = 0

# Labeling
r_med = cluster_summary["Recency_Mean"].median()
f_med = cluster_summary["Frequency_Mean"].median()
m_med = cluster_summary["Monetary_Mean"].median()
t_med = cluster_summary["Tenure_Mean"].median() if cluster_summary["Tenure_Mean"].sum() > 0 else 0

cluster_summary["Label"] = cluster_summary.apply(
    lambda row: label_cluster(row, r_med, f_med, m_med, t_med), axis=1
)

# Special rule for K=2
if BEST_K == 2:
    r_vals = cluster_summary["Recency_Mean"]
    lower_r_idx = r_vals.idxmin()
    higher_r_idx = r_vals.idxmax()
    cluster_summary.loc[lower_r_idx, "Label"]  = "Loyal Customers"
    cluster_summary.loc[higher_r_idx, "Label"] = "Hibernating Customers"

rfm["Label"] = rfm["Cluster"].map(cluster_summary["Label"])

# ═══════════════════════════════════════════════
# TAB 4 — MODEL EVALUATION
# ═══════════════════════════════════════════════
with tabs[3]:
    st.subheader("📊 Eksperimen Pemilihan Fitur Terbaik")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Basic RFM (3 Fitur)**")
        st.metric("Best K", exp_rfm["best_k"])
        st.metric("Silhouette Score", f"{exp_rfm['best_sil']:.4f}")
        st.metric("Davies-Bouldin Index", f"{exp_rfm['best_db']:.4f}")
        st.metric("Calinski-Harabasz", f"{exp_rfm['best_ch']:.2f}")
    with col2:
        st.markdown("**RFM Extended (6 Fitur)**")
        st.metric("Best K", exp_ext["best_k"])
        st.metric("Silhouette Score", f"{exp_ext['best_sil']:.4f}")
        st.metric("Davies-Bouldin Index", f"{exp_ext['best_db']:.4f}")
        st.metric("Calinski-Harabasz", f"{exp_ext['best_ch']:.2f}")

    if best_exp["label"] == exp_rfm["label"]:
        st.success(
            f"✅ **Terpilih: Basic RFM** — Silhouette {exp_rfm['best_sil']:.4f} ≥ {exp_ext['best_sil']:.4f}\n\n"
            "Fitur sederhana sudah cukup merepresentasikan perilaku transaksi pelanggan."
        )
    else:
        st.success(
            f"✅ **Terpilih: RFM Extended** — Silhouette {exp_ext['best_sil']:.4f} > {exp_rfm['best_sil']:.4f}\n\n"
            "Fitur tambahan membantu memperjelas pemisahan cluster pelanggan."
        )

    # Comparison Silhouette chart
    st.subheader("Perbandingan Silhouette Score: RFM vs RFM Extended")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Perbandingan Silhouette Score: RFM vs RFM Extended", fontsize=13, fontweight="bold", color=MAIN_COLOR)
    for ax, exp, color in zip(axes, [exp_rfm, exp_ext], ["#3498DB", "#E74C3C"]):
        ax.plot(k_list, exp["sil_list"], "o-", color=color, lw=2.5, ms=8)
        ax.axvline(exp["best_k"], color="black", ls="--", lw=1.5, label=f"K optimal = {exp['best_k']}")
        ax.set_title(f"{exp['label']}\nBest Silhouette = {exp['best_sil']:.4f}", fontsize=11, fontweight="bold", color=MAIN_COLOR)
        ax.set_xlabel("K"); ax.set_ylabel("Silhouette Score")
        ax.set_xticks(k_list); ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Evaluation tables
    st.subheader("Tabel Evaluasi Metrik")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Basic RFM**")
        df_rfm_eval = pd.DataFrame({
            "K": k_list,
            "Inertia": [round(v, 2) for v in exp_rfm["inertia_list"]],
            "Silhouette": [round(v, 4) for v in exp_rfm["sil_list"]],
            "Davies-Bouldin": [round(v, 4) for v in exp_rfm["db_list"]],
            "Calinski-Harabasz": [round(v, 2) for v in exp_rfm["ch_list"]],
            "Composite": [round(v, 4) for v in exp_rfm["composite"]],
        })
        st.dataframe(df_rfm_eval, use_container_width=True)
    with col_b:
        st.markdown("**RFM Extended**")
        df_ext_eval = pd.DataFrame({
            "K": k_list,
            "Inertia": [round(v, 2) for v in exp_ext["inertia_list"]],
            "Silhouette": [round(v, 4) for v in exp_ext["sil_list"]],
            "Davies-Bouldin": [round(v, 4) for v in exp_ext["db_list"]],
            "Calinski-Harabasz": [round(v, 2) for v in exp_ext["ch_list"]],
            "Composite": [round(v, 4) for v in exp_ext["composite"]],
        })
        st.dataframe(df_ext_eval, use_container_width=True)

    # 4-metric evaluation charts
    st.subheader(f"Penentuan K Optimal — 4 Metrik Evaluasi ({best_exp['label']})")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("Penentuan K Optimal — 4 Metrik Evaluasi", fontsize=14, fontweight="bold", color=MAIN_COLOR)

    inertia_values    = best_exp["inertia_list"]
    silhouette_values = best_exp["sil_list"]
    db_values         = best_exp["db_list"]
    calinski_values   = best_exp["ch_list"]
    composite_score   = best_exp["composite"]

    # Elbow
    axes[0, 0].plot(k_list, inertia_values, "o-", color="#E74C3C", lw=2.5, ms=8)
    axes[0, 0].fill_between(k_list, inertia_values, alpha=0.1, color="#E74C3C")
    axes[0, 0].axvline(BEST_K, color="black", ls="--", lw=1.5, label=f"K optimal = {BEST_K}")
    axes[0, 0].set_title("Elbow Method (WCSS / Inertia)", fontsize=12, fontweight="bold", color=MAIN_COLOR)
    axes[0, 0].set_xlabel("K"); axes[0, 0].set_ylabel("Inertia")
    axes[0, 0].set_xticks(k_list); axes[0, 0].legend()

    # Silhouette
    bar_c = [ACCENT_COLOR if k == BEST_K else "#AED6F1" for k in k_list]
    axes[0, 1].bar(k_list, silhouette_values, color=bar_c, edgecolor="white")
    axes[0, 1].plot(k_list, silhouette_values, "o--", color=MAIN_COLOR, lw=1.5, ms=5)
    axes[0, 1].set_title("Silhouette Score\n(↑ semakin tinggi = semakin baik)", fontsize=12, fontweight="bold", color=MAIN_COLOR)
    axes[0, 1].set_xlabel("K"); axes[0, 1].set_ylabel("Silhouette Score")
    axes[0, 1].set_xticks(k_list)
    for k, v in zip(k_list, silhouette_values):
        axes[0, 1].text(k, v + 0.003, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold" if k == BEST_K else "normal")

    # Davies-Bouldin
    best_db_k = k_list[np.argmin(db_values)]
    bar_db = ["#2ECC71" if k == best_db_k else "#AED6F1" for k in k_list]
    axes[1, 0].bar(k_list, db_values, color=bar_db, edgecolor="white")
    axes[1, 0].plot(k_list, db_values, "s--", color=MAIN_COLOR, lw=1.5, ms=5)
    axes[1, 0].set_title("Davies-Bouldin Index\n(↓ semakin rendah = semakin baik)", fontsize=12, fontweight="bold", color=MAIN_COLOR)
    axes[1, 0].set_xlabel("K"); axes[1, 0].set_ylabel("Davies-Bouldin Index")
    axes[1, 0].set_xticks(k_list)
    for k, v in zip(k_list, db_values):
        axes[1, 0].text(k, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    # Calinski-Harabasz
    best_ch_k = k_list[np.argmax(calinski_values)]
    bar_ch = ["#9B59B6" if k == best_ch_k else "#AED6F1" for k in k_list]
    axes[1, 1].bar(k_list, calinski_values, color=bar_ch, edgecolor="white")
    axes[1, 1].plot(k_list, calinski_values, "^--", color=MAIN_COLOR, lw=1.5, ms=5)
    axes[1, 1].set_title("Calinski-Harabasz Score\n(↑ semakin tinggi = semakin baik)", fontsize=12, fontweight="bold", color=MAIN_COLOR)
    axes[1, 1].set_xlabel("K"); axes[1, 1].set_ylabel("Calinski-Harabasz Score")
    axes[1, 1].set_xticks(k_list)
    for k, v in zip(k_list, calinski_values):
        axes[1, 1].text(k, v + 5, f"{v:.0f}", ha="center", fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Composite Score
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(k_list, composite_score, "D-", color="#E74C3C", lw=2.5, ms=10, markerfacecolor="white", markeredgewidth=2)
    ax.fill_between(k_list, composite_score, alpha=0.15, color="#E74C3C")
    ax.axvline(BEST_K, color="black", ls="--", lw=2, label=f"K optimal = {BEST_K}")
    ax.set_title("Composite Score — Gabungan Silhouette + Davies-Bouldin + Calinski-Harabasz", fontsize=13, fontweight="bold", color=MAIN_COLOR)
    ax.set_xlabel("K"); ax.set_ylabel("Composite Score (0–1)")
    ax.set_xticks(k_list)
    for k, v in zip(k_list, composite_score):
        ax.text(k, v + 0.01, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold" if k == BEST_K else "normal")
    ax.legend(fontsize=11)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Article results highlight
    st.markdown("---")
    st.subheader("📌 Hasil Utama Berdasarkan Artikel")
    st.info("""
    **Hasil penelitian dalam artikel:**
    - 🏆 **Basic RFM** menghasilkan performa terbaik dibandingkan RFM Extended
    - 🎯 **K optimal** pada artikel adalah **K = 2**
    - 📈 **Silhouette Score** Basic RFM = **0.4319**
    - 📉 **Davies-Bouldin Index** = **0.8873**
    - 📊 **Calinski-Harabasz Score** = **4076.59**
    - 👥 Cluster akhir terdiri dari: **Hibernating Customers** dan **Loyal Customers**
    """)

# ═══════════════════════════════════════════════
# TAB 5 — CLUSTER RESULT
# ═══════════════════════════════════════════════
with tabs[4]:
    st.subheader(f"🏷️ Hasil K-Means Clustering (K = {BEST_K})")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("K Optimal", BEST_K)
    col2.metric("Silhouette Score", f"{final_sil:.4f}")
    col3.metric("Davies-Bouldin Index", f"{final_db:.4f}")
    col4.metric("Calinski-Harabasz Score", f"{final_ch:.2f}")

    st.success(f"✅ Fitur yang digunakan: **{', '.join(features)}**")

    st.subheader("Profil Cluster")
    display_cols = ["Label", "Jumlah_Pelanggan", "Recency_Mean", "Frequency_Mean", "Monetary_Mean", "Monetary_Total"]
    for col in ["AvgOrderValue_Mean", "UniqueProducts_Mean", "Tenure_Mean"]:
        if cluster_summary[col].sum() > 0:
            display_cols.append(col)
    st.dataframe(cluster_summary[display_cols].style.background_gradient(cmap="Blues", subset=["Frequency_Mean", "Monetary_Mean"]).background_gradient(cmap="Reds_r", subset=["Recency_Mean"]), use_container_width=True)

    st.subheader("Distribusi Pelanggan per Cluster")
    dist_data = rfm.groupby(["Cluster", "Label"]).size().reset_index(name="Jumlah")
    dist_data["Persentase (%)"] = (dist_data["Jumlah"] / len(rfm) * 100).round(2)
    st.dataframe(dist_data, use_container_width=True)

    with st.expander("Detail Profil per Cluster"):
        for idx, row in cluster_summary.iterrows():
            pct = row["Jumlah_Pelanggan"] / len(rfm) * 100
            st.markdown(f"""
**Cluster {idx} — {row['Label']}**
- Pelanggan: **{int(row['Jumlah_Pelanggan']):,}** ({pct:.1f}%)
- Recency: **{row['Recency_Mean']:.1f}** hari
- Frequency: **{row['Frequency_Mean']:.1f}** transaksi
- Monetary: **£{row['Monetary_Mean']:.2f}** (rata-rata) | Total: **£{row['Monetary_Total']:.0f}**
{"- AvgOrderValue: **£" + f"{row['AvgOrderValue_Mean']:.2f}**" if row['AvgOrderValue_Mean'] > 0 else ""}
{"- UniqueProducts: **" + f"{row['UniqueProducts_Mean']:.1f}**" if row['UniqueProducts_Mean'] > 0 else ""}
{"- Tenure: **" + f"{row['Tenure_Mean']:.1f}** hari" if row['Tenure_Mean'] > 0 else ""}
---
""")

    # Stability test
    st.subheader("Uji Stabilitas Cluster")
    with st.spinner("Menjalankan uji stabilitas..."):
        random_states = [0, 7, 21, 42, 99, 123, 2024]
        labels_list, stability_results = [], []
        for rs in random_states:
            km = KMeans(n_clusters=BEST_K, init="k-means++", n_init=25, max_iter=500, random_state=rs)
            lbl = km.fit_predict(X_scaled)
            labels_list.append(lbl)
            stability_results.append({
                "Random State": rs,
                "Silhouette": round(silhouette_score(X_scaled, lbl), 4),
                "Davies-Bouldin": round(davies_bouldin_score(X_scaled, lbl), 4),
                "Calinski-Harabasz": round(calinski_harabasz_score(X_scaled, lbl), 2),
                "Inertia": round(km.inertia_, 2),
            })
        ari_scores = [
            adjusted_rand_score(labels_list[i], labels_list[j])
            for i in range(len(labels_list))
            for j in range(i + 1, len(labels_list))
        ]
        stability_df = pd.DataFrame(stability_results)
        st.dataframe(stability_df, use_container_width=True)
        col_a, col_b = st.columns(2)
        col_a.metric("Rata-rata ARI", f"{np.mean(ari_scores):.4f}")
        col_b.metric("Std Deviasi ARI", f"{np.std(ari_scores):.4f}")
        if np.mean(ari_scores) > 0.9:
            st.success("✅ Cluster sangat stabil (ARI > 0.9)")
        elif np.mean(ari_scores) > 0.7:
            st.info("ℹ️ Cluster cukup stabil (ARI > 0.7)")
        else:
            st.warning("⚠️ Cluster kurang stabil. Pertimbangkan parameter berbeda.")

# ═══════════════════════════════════════════════
# TAB 6 — VISUALIZATION
# ═══════════════════════════════════════════════
with tabs[5]:
    st.subheader("🖼️ Visualisasi Cluster")

    # Silhouette Plot per cluster
    st.markdown("#### Silhouette Plot per Cluster")
    km_tmp  = KMeans(n_clusters=BEST_K, init="k-means++", n_init=25, max_iter=500, random_state=42)
    lbl_tmp = km_tmp.fit_predict(X_scaled)
    sil_samp = silhouette_samples(X_scaled, lbl_tmp)
    avg_sil  = silhouette_score(X_scaled, lbl_tmp)

    fig, ax = plt.subplots(figsize=(12, 6))
    y_lower = 10
    for i in range(BEST_K):
        ith     = np.sort(sil_samp[lbl_tmp == i])
        y_upper = y_lower + len(ith)
        color   = cm.nipy_spectral(float(i) / BEST_K)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith, facecolor=color, edgecolor=color, alpha=0.8)
        ax.text(-0.05, y_lower + 0.5 * len(ith), f"Cluster {i}", fontsize=9)
        y_lower = y_upper + 10
    ax.axvline(avg_sil, color="red", ls="--", lw=1.5, label=f"Rata-rata = {avg_sil:.4f}")
    ax.set_title(f"Silhouette Plot per Cluster (K={BEST_K})", fontsize=13, fontweight="bold", color=MAIN_COLOR)
    ax.set_xlabel("Silhouette Coefficient"); ax.set_ylabel("Cluster")
    ax.set_yticks([]); ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # PCA 2D
    st.markdown("#### PCA 2D — Visualisasi Cluster")
    pca    = PCA(n_components=2, random_state=42)
    X_pca  = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Cluster"] = rfm["Cluster"].values

    fig, ax = plt.subplots(figsize=(10, 7))
    for cid in range(BEST_K):
        m = pca_df["Cluster"] == cid
        ax.scatter(pca_df.loc[m, "PC1"], pca_df.loc[m, "PC2"],
                   c=CLUSTER_COLORS[cid % len(CLUSTER_COLORS)], s=20, alpha=0.7,
                   label=f"C{cid}: {cluster_summary.loc[cid, 'Label']}")
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c="black", marker="*", s=300, zorder=5, label="Centroid")
    ax.set_title("PCA 2D — Visualisasi Cluster dengan Centroid", fontsize=13, fontweight="bold", color=MAIN_COLOR)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Heatmap
    st.markdown("#### Heatmap Karakteristik Cluster")
    cluster_profile = rfm.groupby("Cluster")[features].mean()
    profile_norm    = (cluster_profile - cluster_profile.min()) / (cluster_profile.max() - cluster_profile.min())
    profile_norm["Recency"] = 1 - profile_norm["Recency"]
    score_names = {
        "Recency": "Recency Score", "Frequency": "Frequency Score",
        "Monetary": "Monetary Score", "AvgOrderValue": "AvgOrderValue Score",
        "UniqueProducts": "UniqueProducts Score", "Tenure": "Tenure Score",
    }
    profile_norm.columns = [score_names[f] for f in features]

    fig, axes = plt.subplots(1, 2, figsize=(20, max(4, BEST_K * 0.9 + 2)))
    sns.heatmap(profile_norm, annot=True, fmt=".2f", cmap="RdYlGn", linewidths=0.5, linecolor="white",
                ax=axes[0], vmin=0, vmax=1, cbar_kws={"label": "Nilai Ternormalisasi (0–1)"})
    axes[0].set_title("Skor Ternormalisasi per Cluster", fontsize=12, fontweight="bold")
    sns.heatmap(cluster_profile.round(1), annot=True, fmt=".1f", cmap="Blues", linewidths=0.5,
                linecolor="white", ax=axes[1], cbar_kws={"label": "Nilai Rata-rata"})
    axes[1].set_title("Nilai Rata-rata Fitur per Cluster", fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Bar chart jumlah pelanggan per cluster
    st.markdown("#### Jumlah Pelanggan per Cluster")
    fig, ax = plt.subplots(figsize=(max(8, BEST_K * 1.5), 5))
    labels_list_bar = [f"C{i}\n{cluster_summary.loc[i,'Label']}" for i in range(BEST_K)]
    counts = [cluster_summary.loc[i, "Jumlah_Pelanggan"] for i in range(BEST_K)]
    bars = ax.bar(labels_list_bar, counts, color=CLUSTER_COLORS[:BEST_K], edgecolor="white")
    for bar, cnt in zip(bars, counts):
        pct = cnt / len(rfm) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, f"{cnt}\n({pct:.1f}%)", ha="center", fontsize=10)
    ax.set_title("Jumlah Pelanggan per Cluster", fontsize=13, fontweight="bold", color=MAIN_COLOR)
    ax.set_ylabel("Jumlah Pelanggan")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Radar Chart
    st.markdown("#### Radar Chart — Profil Setiap Cluster")
    radar_labels = {
        "Recency": "Recency\n(terbaru)", "Frequency": "Frequency",
        "Monetary": "Monetary", "AvgOrderValue": "Avg\nOrder",
        "UniqueProducts": "Produk\nUnik", "Tenure": "Tenure",
    }
    cats   = [radar_labels[f] for f in features]
    N      = len(cats)
    angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
    n_cols = min(BEST_K, 4)
    n_rows = (BEST_K + n_cols - 1) // n_cols
    fig, axes_r = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), subplot_kw=dict(polar=True))
    fig.suptitle(f"Radar Chart — Profil Setiap Cluster ({N} Dimensi)", fontsize=14, fontweight="bold", color=MAIN_COLOR)
    axes_flat = np.array(axes_r).flatten()
    for i in range(BEST_K):
        ax   = axes_flat[i]
        vals = profile_norm.values[i].tolist() + [profile_norm.values[i][0]]
        col  = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        ax.plot(angles, vals, "o-", lw=2, color=col)
        ax.fill(angles, vals, alpha=0.25, color=col)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats, size=8)
        ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75])
        ax.set_yticklabels(["0.25", "0.5", "0.75"], size=7)
        n_c = (rfm["Cluster"] == i).sum()
        ax.set_title(f"Cluster {i} — {cluster_summary.loc[i,'Label']}\n({n_c} pelanggan)", size=10, fontweight="bold", color=MAIN_COLOR, pad=15)
    for j in range(BEST_K, len(axes_flat)):
        axes_flat[j].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Heatmap produk
    st.markdown("#### Heatmap Pembelian Relatif per Produk (Top 12)")
    df_uk_labeled = df_uk.merge(rfm[["customerid", "Cluster"]], on="customerid")
    top_products = (df_uk_labeled.groupby("description")["total_price"].sum()
                    .sort_values(ascending=False).head(12).index.tolist())
    prod_cluster = (df_uk_labeled[df_uk_labeled["description"].isin(top_products)]
                    .groupby(["Cluster", "description"])["quantity"].sum().reset_index())
    prod_pivot      = prod_cluster.pivot_table(index="description", columns="Cluster", values="quantity", fill_value=0)
    prod_pivot_norm = prod_pivot.div(prod_pivot.sum(axis=1) + 1e-9, axis=0)
    fig, ax = plt.subplots(figsize=(max(10, BEST_K * 1.5), 7))
    sns.heatmap(prod_pivot_norm, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Proporsi Pembelian Relatif"})
    ax.set_title("Heatmap Pembelian Relatif per Produk (Top 12)", fontsize=12, fontweight="bold", color=MAIN_COLOR)
    ax.set_xlabel("Cluster"); ax.set_ylabel("Produk")
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # t-SNE (optional)
    if show_tsne:
        st.markdown("#### t-SNE Visualisasi Cluster")
        with st.spinner("Menjalankan t-SNE (ini bisa memakan waktu beberapa menit)..."):
            tsne    = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
            X_tsne  = tsne.fit_transform(X_scaled)
            tsne_df = pd.DataFrame(X_tsne, columns=["TSNE_1", "TSNE_2"])
            tsne_df["Cluster"]  = rfm["Cluster"].values
            tsne_df["Recency"]  = rfm["Recency"].values
            tsne_df["Frequency"] = rfm["Frequency"].values
            tsne_df["Monetary"] = rfm["Monetary"].values

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("t-SNE Visualisasi Cluster Pelanggan", fontsize=14, fontweight="bold", color=MAIN_COLOR)

        ax = axes[0, 0]
        for cid in range(BEST_K):
            m = tsne_df["Cluster"] == cid
            ax.scatter(tsne_df.loc[m, "TSNE_1"], tsne_df.loc[m, "TSNE_2"],
                       c=CLUSTER_COLORS[cid % len(CLUSTER_COLORS)], s=15, alpha=0.7,
                       label=f"C{cid}: {cluster_summary.loc[cid,'Label']}")
        ax.set_title("(a) Label Cluster", fontsize=12, fontweight="bold"); ax.legend(fontsize=7)

        ax = axes[0, 1]
        sc = ax.scatter(tsne_df["TSNE_1"], tsne_df["TSNE_2"], c=tsne_df["Recency"], cmap="RdYlGn_r", s=15, alpha=0.7)
        plt.colorbar(sc, ax=ax, label="Recency (hari)")
        ax.set_title("(b) Recency", fontsize=12, fontweight="bold")

        ax = axes[1, 0]
        sc2 = ax.scatter(tsne_df["TSNE_1"], tsne_df["TSNE_2"], c=tsne_df["Frequency"], cmap="Blues", s=15, alpha=0.7)
        plt.colorbar(sc2, ax=ax, label="Frequency")
        ax.set_title("(c) Frequency", fontsize=12, fontweight="bold")

        ax = axes[1, 1]
        sc3 = ax.scatter(tsne_df["TSNE_1"], tsne_df["TSNE_2"], c=np.log1p(tsne_df["Monetary"]), cmap="YlOrRd", s=15, alpha=0.7)
        plt.colorbar(sc3, ax=ax, label="log(Monetary+1)")
        ax.set_title("(d) Monetary", fontsize=12, fontweight="bold")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.success("t-SNE selesai.")
    else:
        st.info("ℹ️ Aktifkan opsi **Tampilkan Visualisasi t-SNE** di sidebar untuk melihat plot t-SNE.")

# ═══════════════════════════════════════════════
# TAB 7 — INSIGHT
# ═══════════════════════════════════════════════
with tabs[6]:
    st.subheader("💡 Insight Otomatis")
    insight_text = generate_insight(
        best_exp["label"], BEST_K, final_sil, final_db, final_ch, cluster_summary, features
    )
    st.markdown(insight_text)

    st.markdown("---")
    st.subheader("📋 Ringkasan Akhir")
    summary_data = {
        "Keterangan": [
            "Jumlah Pelanggan (UK, setelah filter)",
            "Fitur Terpilih",
            "K Optimal",
            "Silhouette Score",
            "Davies-Bouldin Index",
            "Calinski-Harabasz Score",
            "Inertia (WCSS)",
            "Best Sil — Basic RFM",
            "Best Sil — RFM Extended",
        ],
        "Nilai": [
            f"{len(rfm):,}",
            best_exp["label"],
            str(BEST_K),
            f"{final_sil:.4f}",
            f"{final_db:.4f}",
            f"{final_ch:.2f}",
            f"{kmeans.inertia_:.4f}",
            f"{exp_rfm['best_sil']:.4f} (K={exp_rfm['best_k']})",
            f"{exp_ext['best_sil']:.4f} (K={exp_ext['best_k']})",
        ],
    }
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.caption("📝 Aplikasi ini dibuat untuk mendukung penelitian: *Application of the K-Means Clustering Algorithm to Digital Transaction Data for Customer Segmentation*")
