# 🎵 Clustering Music Genres (Spotify Audio Features)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil08by-clustering-music-genre.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-yellow)](https://huggingface.co/Anl08By/Clustering_Music_Genres_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Clustering_Music_Genres_Project)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Clustering-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

Spotify üzerinde yer alan popüler şarkıların akustik ve müzikal özelliklerini (`Beats Per Minute`, `Energy`, `Danceability`, `Loudness`, `Valence`, `Acousticness`, `Speechiness` vb.) analiz ederek şarkıları dinleyici atmosferine ve çalma listesi (playlist) karakterine göre gruplayan uçtan uca bir **Denetimsiz Öğrenme (Unsupervised Learning / Clustering)** projesidir.

---

## 🔗 Canlı Bağlantılar

- 🚀 **Canlı Streamlit Uygulaması:** [https://anil08by-clustering-music-genre.streamlit.app/](https://anil08by-clustering-music-genre.streamlit.app/)
- 🤗 **Hugging Face Model Deposu:** [https://huggingface.co/Anl08By/Clustering_Music_Genres_Project/tree/main](https://huggingface.co/Anl08By/Clustering_Music_Genres_Project/tree/main)
- 💻 **GitHub Kaynak Kodu:** [https://github.com/ANIL08BY/Clustering_Music_Genres_Project](https://github.com/ANIL08BY/Clustering_Music_Genres_Project)

---

## 📌 Proje Özeti ve Metodoloji

1. **Veri Seti ve Temizlik:** Kaggle (`iamsumat/spotify-top-2000s-mega-dataset`) üzerinden çekilen **1.994 şarkılık** veri setinde kimlik niteliğindeki `Index` sütunu kaldırılmış, binlik virgül ayracı nedeniyle metin olarak okunan `Length (Duration)` sütunu sayısal `float` formatına dönüştürülmüştür.
2. **Özellik Mühendisliği (Feature Engineering):**
   - `Song_Age`: Şarkının yayın yılı üzerinden dönem yaşı (`2026 - Year`).
   - `Mood_Energy_Index`: `(Energy + Valence + Danceability) / 3.0` formülüyle şarkının neşe ve hareketlilik endeksi.
   - `Acoustic_Dominance`: `Acousticness - Energy` farkıyla akustik enstrüman baskınlığı.
3. **Alan Bilgisine Göre Aykırı Değer (Outlier) Yönetimi:** Müzik kataloglarında uzun süreli progresif rock parçalarını veya yüksek konuşma oranlı eserleri silmek katalog bütünlüğünü bozacağından, uç değerler **IQR yöntemiyle alt ve üst sınırlara baskılanmış (`clip`)** ve tüm şarkılar korunmuştur.
4. **Ölçeklendirme ve Modelleme:** `StandardScaler` ile ölçeklendirilen 12 akustik özellik üzerinde **WCSS Elbow Method**, **Yellowbrick `KElbowVisualizer`** ve **Silhouette Score** analizleri yapılarak optimal küme sayısı **`k = 4`** seçilmiştir. `KMeans` (`Silhouette: 0.1408`), `AgglomerativeClustering (Ward)` (`Silhouette: 0.1143`) ve `DBSCAN` modelleri karşılaştırılmış ve tüm ön işleme/model nesneleri `joblib` (`compress=3`) ile Hugging Face Hub'a aktarılmıştır.

---

## 🎧 Müzikal Küme Profilleri (`k = 4`)

|    Küme    | Segment / Playlist Karakteri                                     | Şarkı Sayısı |  Ort. BPM  | Ort. Energy | Ort. Danceability | Ort. Valence | Ort. Acousticness | Örnek Şarkılar                                                                            |
| :--------: | :--------------------------------------------------------------- | :----------: | :--------: | :---------: | :---------------: | :----------: | :---------------: | :---------------------------------------------------------------------------------------- |
| **Küme 0** | 💃 **Yüksek Enerjili & Neşeli Dans / Pop Hitleri**               |     601      |   115.55   |    65.95    |     **66.61**     |  **73.10**   |       20.92       | _Dance Monkey - Tones and I, bad guy - Billie Eilish, Shape of You - Ed Sheeran_          |
| **Küme 1** | 🎸 **Akustik & Duygusal Baladlar**                               |     442      |   114.16   |    30.88    |       47.31       |    32.28     |     **70.69**     | _All of Me - John Legend, Someone You Loved - Lewis Capaldi, The Scientist - Coldplay_    |
| **Küme 2** | 🎼 **Uzun Süreli & Melodik Rock / Pop Parçaları**                |     492      |   121.95   |    56.07    |       43.95       |    31.34     |       18.99       | _Shallow - Lady Gaga, Perfect - Ed Sheeran, Christmas Lights - Coldplay_                  |
| **Küme 3** | ⚡ **Yüksek Tempolu & Sahne Enerjili Rock / Alternatif Marşlar** |     459      | **130.29** |  **83.07**  |       51.40       |    54.24     |       9.55        | _Believer - Imagine Dragons, High Hopes - Panic! At The Disco, Thunder - Imagine Dragons_ |

---

## 🗂️ Proje Dizin Yapısı

```text
Clustering_Music_Genres_Project/
├── app.py                                               # Hugging Face Hub entegreli Streamlit web uygulaması
├── Clustering_Music_Genres_Project_Solution.ipynb       # Veri analizi, görselleştirme ve model eğitimi Notebook'u
├── requirements.txt                                     # Uygulama bağımlılıkları
├── .gitignore                                           # Git takip dışı dosya kuralları
└── README.md                                            # Proje dokümantasyonu
```

---

## ⚙️ Yerel Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için:

```bash
git clone [https://github.com/ANIL08BY/Clustering_Music_Genres_Project.git](https://github.com/ANIL08BY/Clustering_Music_Genres_Project.git)
cd Clustering_Music_Genres_Project
pip install -r requirements.txt
streamlit run app.py
```

Uygulama çalıştırıldığında `scaler.pkl` ve `kmeans_model.pkl` dosyaları `huggingface_hub` aracılığıyla otomatik olarak indirilir ve önbelleğe alınır.

---

## 👤 Geliştirici

**Anıl Bilgehan Yüzgeç**

- GitHub: [@ANIL08BY](https://github.com/ANIL08BY)
- Hugging Face: [@Anl08By](https://huggingface.co/Anl08By)
