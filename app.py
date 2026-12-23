import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="EPL Player Clustering",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ EPL Player Performance Clustering")
st.caption(
    "Analisis Segmentasi Pemain English Premier League "
    "Menggunakan K-Means Clustering"
)

# ==========================================
# 2. MEMUAT DATA DAN MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("dataset/dataset.csv")

@st.cache_resource
def load_model():
    model = joblib.load("models/kmeans_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

df = load_data()
model, scaler = load_model()

# ==========================================
# 3. PREPROCESSING DATA
# ==========================================

features = [
    'Age',
    'Appearances',
    'Goals',
    'Assists',
    'Passes per match',
    'Tackles',
    'Interceptions',
    'Fouls'
]

df_field = df[
    df['Position'].isin(
        ['Midfielder', 'Defender', 'Forward']
    )
].copy()

imputer = SimpleImputer(strategy='median')

X = pd.DataFrame(
    imputer.fit_transform(df_field[features]),
    columns=features,
    index=df_field.index
)

X_scaled = scaler.transform(X)

df_field['Cluster'] = model.predict(X_scaled)

silhouette = silhouette_score(
    X_scaled,
    df_field['Cluster']
)

# ==========================================
# 4. NAVIGASI SIDEBAR
# ==========================================

st.sidebar.title("Menu Navigasi")

menu = st.sidebar.radio(
    "Pilih Halaman",
    [
        "Dashboard",
        "Exploratory Data Analysis",
        "Hasil Clustering",
        "Perbandingan Model",
        "Profil Cluster",
        "Data Pemain"
    ]
)

# ==========================================
# 5. DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.header("Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Pemain",
        len(df_field)
    )

    col2.metric(
        "Jumlah Posisi",
        df_field['Position'].nunique()
    )

    col3.metric(
        "Jumlah Cluster",
        model.n_clusters
    )

    col4.metric(
        "Silhouette Score",
        f"{silhouette:.4f}"
    )

    st.subheader("Distribusi Posisi Pemain")

    position_count = (
        df_field['Position']
        .value_counts()
        .reset_index()
    )

    position_count.columns = ['Position', 'Jumlah']

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.barplot(
        data=position_count,
        x='Position',
        y='Jumlah',
        ax=ax
    )

    ax.set_title("Jumlah Pemain Berdasarkan Posisi")

    st.pyplot(fig)

    st.subheader("Distribusi Anggota Cluster")

    cluster_count = (
        df_field['Cluster']
        .value_counts()
        .sort_index()
    )

    st.bar_chart(cluster_count)

    st.write(
        "Aplikasi ini mengelompokkan pemain lapangan "
        "berdasarkan delapan atribut statistik performa "
        "menggunakan algoritma K-Means dengan dua cluster."
    )

# ==========================================
# 6. EXPLORATORY DATA ANALYSIS
# ==========================================

elif menu == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis (EDA)")

    st.subheader("Informasi Dataset")

    col1, col2 = st.columns(2)

    col1.metric("Jumlah Baris", len(df_field))
    col2.metric("Jumlah Atribut", len(df_field.columns))

    st.subheader("Distribusi Posisi Pemain")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=df_field,
        x='Position',
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Statistik Performa Berdasarkan Posisi")

    position_profile = (
        df_field.groupby('Position')[features]
        .mean()
        .round(2)
    )

    st.dataframe(position_profile)

    st.subheader("Distribusi Statistik Pemain")

    selected_feature = st.selectbox(
        "Pilih atribut",
        features
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.histplot(
        df_field[selected_feature],
        kde=True,
        ax=ax
    )

    ax.set_title(
        f"Distribusi {selected_feature}"
    )

    st.pyplot(fig)

    st.subheader("Korelasi Antaratribut")

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        df_field[features].corr(),
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        ax=ax
    )

    st.pyplot(fig)

# ==========================================
# 7. HASIL CLUSTERING
# ==========================================

elif menu == "Hasil Clustering":

    st.header("Hasil K-Means Clustering")

    st.write(
        "Model menggunakan K-Means dengan jumlah cluster K=2."
    )

    cluster_count = (
        df_field['Cluster']
        .value_counts()
        .sort_index()
    )

    st.subheader("Jumlah Anggota Cluster")

    st.dataframe(
        cluster_count.rename("Jumlah Pemain")
    )

    st.subheader("Visualisasi PCA")

    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame({
        'PC1': X_pca[:, 0],
        'PC2': X_pca[:, 1],
        'Cluster': df_field['Cluster'].values
    })

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.scatterplot(
        data=pca_df,
        x='PC1',
        y='PC2',
        hue='Cluster',
        palette='Set1',
        s=60,
        ax=ax
    )

    ax.set_title("Visualisasi K-Means Clustering (K=2)")

    st.pyplot(fig)

    st.subheader("Hasil Pengelompokan Pemain")

    st.dataframe(
        df_field[
            ['Name', 'Club', 'Position', 'Cluster']
        ]
    )

# ==========================================
# 8. PERBANDINGAN MODEL
# ==========================================

elif menu == "Perbandingan Model":

    st.header("Perbandingan Algoritma Clustering")

    comparison = pd.DataFrame({
        'K': [2, 3, 4, 5, 6, 7],
        'K-Means': [
            0.5069, 0.3108, 0.3279,
            0.3212, 0.3066, 0.2873
        ],
        'Hierarchical': [
            0.4854, 0.4828, 0.2893,
            0.2981, 0.2959, 0.2232
        ]
    })

    st.dataframe(
        comparison.round(4)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        comparison['K'],
        comparison['K-Means'],
        marker='o',
        label='K-Means'
    )

    ax.plot(
        comparison['K'],
        comparison['Hierarchical'],
        marker='s',
        label='Hierarchical'
    )

    ax.set_title("Perbandingan Silhouette Score")
    ax.set_xlabel("Jumlah Cluster")
    ax.set_ylabel("Silhouette Score")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    st.success(
        "Model terpilih: K-Means dengan K=2 "
        "dan Silhouette Score 0.5069."
    )

# ==========================================
# 9. PROFIL CLUSTER
# ==========================================

elif menu == "Profil Cluster":

    st.header("Profil Karakteristik Cluster")

    profile = (
        df_field.groupby('Cluster')[features]
        .mean()
        .round(2)
    )

    st.subheader("Rata-rata Statistik Pemain")

    st.dataframe(profile)

    st.subheader("Distribusi Posisi Setiap Cluster")

    position_table = pd.crosstab(
        df_field['Cluster'],
        df_field['Position']
    )

    st.dataframe(position_table)

    st.subheader("Interpretasi")

    st.write(
        "Cluster 0 memiliki rata-rata statistik kumulatif "
        "yang lebih rendah dibandingkan Cluster 1."
    )

    st.write(
        "Cluster 1 memiliki rata-rata penampilan dan "
        "statistik kumulatif yang lebih tinggi."
    )

    st.warning(
        "Perbedaan cluster juga dipengaruhi oleh jumlah "
        "penampilan pemain. Hasil ini tidak secara langsung "
        "menunjukkan kualitas atau kemampuan pemain."
    )

# ==========================================
# 10. DATA PEMAIN
# ==========================================

elif menu == "Data Pemain":

    st.header("Data Pemain dan Hasil Clustering")

    search = st.text_input(
        "Cari nama pemain"
    )

    filtered_df = df_field.copy()

    if search:
        filtered_df = filtered_df[
            filtered_df['Name']
            .str.contains(
                search,
                case=False,
                na=False
            )
        ]

    selected_cluster = st.selectbox(
        "Filter Cluster",
        ["Semua Cluster", 0, 1]
    )

    if selected_cluster != "Semua Cluster":
        filtered_df = filtered_df[
            filtered_df['Cluster'] == selected_cluster
        ]

    st.dataframe(
        filtered_df[
            [
                'Name',
                'Club',
                'Position',
                'Age',
                'Appearances',
                'Goals',
                'Assists',
                'Cluster'
            ]
        ],
        use_container_width=True
    )

    csv = filtered_df.to_csv(
        index=False
    ).encode('utf-8')

    st.download_button(
        "Download Data CSV",
        data=csv,
        file_name="hasil_clustering_pemain.csv",
        mime="text/csv"
    )

# ==========================================
# 11. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "UAS Data Mining | EPL Player Clustering"
)
