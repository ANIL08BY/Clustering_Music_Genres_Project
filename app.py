import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="Spotify Müzik Segmentasyonu",
    page_icon="🎵",
    layout="centered"
)

REPO_ID = "Anl08By/Clustering_Music_Genres_Project"

CLUSTER_PROFILES = {
    0: {
        "name": "Yüksek Enerjili & Neşeli Dans / Pop Hitleri",
        "icon": "💃",
        "description": (
            "Yüksek dans edilebilirlik (Danceability), pozitif müzikal atmosfer (Valence) "
            "ve güçlü ritim yapısına sahip popüler radyo ve parti hitlerini temsil eder."
        ),
        "examples": "Dance Monkey - Tones and I | bad guy - Billie Eilish | Shape of You - Ed Sheeran"
    },
    1: {
        "name": "Akustik & Duygusal Baladlar",
        "icon": "🎸",
        "description": (
            "Akustik enstrümanların baskın olduğu, düşük enerjili ve yumuşak ses şiddetine (dB) "
            "sahip sakin, dinlendirici ve duygusal parçaları temsil eder."
        ),
        "examples": "All of Me - John Legend | Someone You Loved - Lewis Capaldi | The Scientist - Coldplay"
    },
    2: {
        "name": "Uzun Süreli & Melodik Rock / Pop Parçaları",
        "icon": "🎼",
        "description": (
            "Ortalamanın üzerinde şarkı süresine (~5 dakika), orta düzey enerjiye ve "
            "daha dramatik/melodik müzikal dokuya sahip eserleri temsil eder."
        ),
        "examples": "Shallow - Lady Gaga | Perfect - Ed Sheeran | Christmas Lights - Coldplay"
    },
    3: {
        "name": "Yüksek Tempolu & Sahne Enerjili Rock / Alternatif Marşlar",
        "icon": "⚡",
        "description": (
            "En yüksek tempo (BPM), enerji, ses yüksekliği (Loudness) ve canlı performans (Liveness) "
            "karakterine sahip dinamik rock ve alternatif marşları temsil eder."
        ),
        "examples": "Believer - Imagine Dragons | High Hopes - Panic! At The Disco | Thunder - Imagine Dragons"
    }
}


def download_artifact(repo_id, filename, subfolder):
    try:
        file_path = hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception:
        file_path = hf_hub_download(repo_id=repo_id, filename=f"{subfolder}/{filename}")
    return joblib.load(file_path)


@st.cache_resource
def load_models():
    scaler = download_artifact(REPO_ID, "scaler.pkl", "saved_models_music")
    kmeans_model = download_artifact(REPO_ID, "kmeans_model.pkl", "saved_models_music")
    return scaler, kmeans_model


st.title("🎵 Spotify Müzik Türü ve Akustik Atmosfer Segmentasyonu")
st.markdown(
    "Şarkının akustik özelliklerini girerek hangi **müzikal segment ve çalma listesi (playlist) "
    "karakterine** ait olduğunu tahmin edebilirsiniz."
)

scaler, kmeans_model = load_models()

col1, col2 = st.columns(2)

with col1:
    bpm = st.slider("Tempo - Beats Per Minute (BPM)", min_value=40, max_value=210, value=120)
    energy = st.slider("Enerji (Energy)", min_value=0, max_value=100, value=65)
    danceability = st.slider("Dans Edilebilirlik (Danceability)", min_value=0, max_value=100, value=65)
    loudness = st.slider("Ses Şiddeti - Loudness (dB)", min_value=-30, max_value=-1, value=-8)
    liveness = st.slider("Canlı Kayıt Oranı (Liveness)", min_value=0, max_value=100, value=15)

with col2:
    valence = st.slider("Müzikal Pozitiflik / Neşe (Valence)", min_value=0, max_value=100, value=70)
    duration = st.number_input("Şarkı Süresi - Length (Saniye)", min_value=60, max_value=1500, value=240, step=5)
    acousticness = st.slider("Akustiklik (Acousticness)", min_value=0, max_value=100, value=20)
    speechiness = st.slider("Konuşma / Vokal Yoğunluğu (Speechiness)", min_value=0, max_value=100, value=5)
    popularity = st.slider("Popülerlik (Popularity)", min_value=0, max_value=100, value=65)

# Feature Engineering (Notebook ile birebir aynı formüller)
mood_energy_index = (energy + valence + danceability) / 3.0
acoustic_dominance = acousticness - energy

if st.button("🎧 Müzikal Segmenti Tahmin Et", use_container_width=True):
    input_df = pd.DataFrame([{
        "Beats Per Minute (BPM)": float(bpm),
        "Energy": float(energy),
        "Danceability": float(danceability),
        "Loudness (dB)": float(loudness),
        "Liveness": float(liveness),
        "Valence": float(valence),
        "Length (Duration)": float(duration),
        "Acousticness": float(acousticness),
        "Speechiness": float(speechiness),
        "Popularity": float(popularity),
        "Mood_Energy_Index": float(mood_energy_index),
        "Acoustic_Dominance": float(acoustic_dominance)
    }])

    x_scaled = scaler.transform(input_df)
    cluster_id = int(kmeans_model.predict(x_scaled)[0])
    segment = CLUSTER_PROFILES[cluster_id]

    st.divider()
    st.subheader("Tahmin Sonucu")
    st.success(f"{segment['icon']} **{segment['name']}**")
    st.write(segment["description"])
    st.info(f"**Benzer Akustik Dokudaki Örnek Şarkılar:** {segment['examples']}")

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Neşe-Enerji Endeksi", f"{mood_energy_index:.1f}")
    m_col2.metric("Akustik Baskınlık Farkı", f"{acoustic_dominance:+.1f}")
    m_col3.metric("Segment Kodu", f"Küme {cluster_id}")