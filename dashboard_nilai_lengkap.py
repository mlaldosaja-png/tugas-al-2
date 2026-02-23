import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Nilai Siswa", layout="wide")
st.title("📊 Dashboard Analisis Nilai 50 Siswa (20 Soal)")
st.markdown("Analisis statistik untuk evaluasi hasil belajar")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")

# Jika kolom pertama adalah nama
if df.columns[0].lower() in ["nama", "nama_siswa"]:
    df_numeric = df.iloc[:, 1:]
else:
    df_numeric = df.copy()

df_numeric = df_numeric.apply(pd.to_numeric, errors="coerce")

# Total & rata-rata
df["Total Nilai"] = df_numeric.sum(axis=1)
df["Rata-rata"] = df_numeric.mean(axis=1)

# ==========================================================
# KPI
# ==========================================================
col1, col2, col3 = st.columns(3)

col1.metric("👥 Jumlah Siswa", len(df))
col2.metric("📈 Rata-rata Kelas", f"{df['Total Nilai'].mean():.2f}")
col3.metric("🏆 Nilai Tertinggi", df["Total Nilai"].max())

st.divider()

# ==========================================================
# ANALISIS GAP (Soal Sulit)
# ==========================================================
st.header("📉 Analisis Tingkat Kesulitan Soal")

mean_per_soal = df_numeric.mean()
gap_soal = mean_per_soal.max() - mean_per_soal
soal_tersulit = mean_per_soal.idxmin()

fig_gap, ax_gap = plt.subplots(figsize=(8,4))
ax_gap.bar(mean_per_soal.index, mean_per_soal.values)
ax_gap.set_ylabel("Rata-rata Skor")
ax_gap.set_title("Rata-rata Skor per Soal")
ax_gap.set_xticklabels(mean_per_soal.index, rotation=45)

st.pyplot(fig_gap)
st.info(f"Soal paling sulit: **{soal_tersulit}**")

st.divider()

# ==========================================================
# KORELASI ANTAR SOAL
# ==========================================================
st.header("📊 Korelasi Antar Soal")

corr = df_numeric.corr()

fig_corr, ax_corr = plt.subplots(figsize=(6,5))
im = ax_corr.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax_corr)

ax_corr.set_xticks(range(len(corr.columns)))
ax_corr.set_yticks(range(len(corr.columns)))
ax_corr.set_xticklabels(corr.columns, rotation=90)
ax_corr.set_yticklabels(corr.columns)

st.pyplot(fig_corr)

st.divider()

# ==========================================================
# REGRESI (Pengaruh Soal ke Total Nilai)
# ==========================================================
st.header("📈 Analisis Regresi Linear")

X = sm.add_constant(df_numeric)
y = df["Total Nilai"]

model = sm.OLS(y, X, missing="drop").fit()
coef = model.params[1:]

fig_reg, ax_reg = plt.subplots(figsize=(8,4))
ax_reg.bar(coef.index, coef.values)
ax_reg.axhline(0, linestyle="--")
ax_reg.set_title("Koefisien Regresi terhadap Total Nilai")
ax_reg.set_xticklabels(coef.index, rotation=45)

st.pyplot(fig_reg)
st.info(f"Nilai R²: **{model.rsquared:.3f}**")

st.divider()

# ==========================================================
# SEGMENTASI SISWA (CLUSTERING)
# ==========================================================
st.header("🎯 Segmentasi Performa Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_numeric.fillna(df_numeric.mean()))

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_mean = df.groupby("Cluster")["Total Nilai"].mean().sort_values(ascending=False)

segment_label = {
    cluster_mean.index[0]: "Tinggi",
    cluster_mean.index[1]: "Sedang",
    cluster_mean.index[2]: "Rendah"
}

df["Kategori"] = df["Cluster"].map(segment_label)

st.dataframe(df[["Total Nilai", "Rata-rata", "Kategori"]])

fig_cluster, ax_cluster = plt.subplots()
ax_cluster.bar(cluster_mean.index.astype(str), cluster_mean.values)
ax_cluster.set_xlabel("Cluster")
ax_cluster.set_ylabel("Rata-rata Total Nilai")

st.pyplot(fig_cluster)

st.success("Dashboard Lengkap Siap Digunakan 🚀")