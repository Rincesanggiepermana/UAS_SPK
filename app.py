# Aplikasi web Streamlit untuk menjalankan rekomendasi ikan predator menggunakan model CBR (.pkl)
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
import joblib

df = joblib.load("model_cbr_ikan.pkl")

st.title("Sistem Rekomendasi Ikan Predator (Metode CBR)")
st.write("Pilih kriteria yang Anda inginkan (skala 1–5) untuk mendapatkan rekomendasi ikan.")

c1 = st.selectbox(
    "C1 - Harga Bibit",
    options=[1, 2, 3, 4, 5],
    format_func=lambda x: {1: "1 - Sangat Murah", 2: "2 - Murah", 3: "3 - Sedang", 4: "4 - Mahal", 5: "5 - Sangat Mahal"}[x]
)
c2 = st.selectbox(
    "C2 - Tingkat Perawatan",
    options=[1, 2, 3, 4, 5],
    format_func=lambda x: {1: "1 - Sangat Mudah", 2: "2 - Mudah", 3: "3 - Sedang", 4: "4 - Sulit", 5: "5 - Sangat Sulit"}[x]
)
c3 = st.selectbox(
    "C3 - Ketahanan Ikan",
    options=[1, 2, 3, 4, 5],
    index=4,
    format_func=lambda x: {1: "1 - Sangat Rentan", 2: "2 - Rentan", 3: "3 - Sedang", 4: "4 - Tahan", 5: "5 - Sangat Tahan"}[x]
)
c4 = st.selectbox(
    "C4 - Kemudahan Pakan",
    options=[1, 2, 3, 4, 5],
    index=4,
    format_func=lambda x: {1: "1 - Sangat Sulit", 2: "2 - Sulit", 3: "3 - Lumayan", 4: "4 - Mudah", 5: "5 - Sangat Mudah"}[x]
)

if st.button("Proses Rekomendasi"):
    profil_kasus = {'C1': c1, 'C2': c2, 'C3': c3, 'C4': c4}

    rating = df.set_index('ikan')[list(profil_kasus.keys())]
    rating.loc['KASUS BARU'] = pd.Series(profil_kasus)

    distances = euclidean_distances(rating)
    df_distances = pd.DataFrame(distances, index=rating.index, columns=rating.index)

    target = 'KASUS BARU'
    jarak_seri = df_distances[target].drop(target)

    tabel_retrieve = pd.DataFrame({
        'ikan': jarak_seri.index,
        'jarak': jarak_seri.values,
    })

    tabel_retrieve = tabel_retrieve.sort_values(by='jarak', ascending=True).reset_index(drop=True)
    tabel_retrieve.index = tabel_retrieve.index + 1

    rekomendasi_utama = tabel_retrieve.iloc[0]['ikan']
    jarak_utama = tabel_retrieve.iloc[0]['jarak']

    st.subheader("Hasil Rekomendasi Ikan")
    st.success(f"Ikan yang Direkomendasikan: **{rekomendasi_utama}** (Jarak Euclidean: {jarak_utama:.4f})")

    st.subheader("Detail Peringkat Jarak Semua Ikan")
    st.dataframe(tabel_retrieve.round(4))