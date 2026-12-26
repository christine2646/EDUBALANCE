# EduBalance 2.0

Education Analytics and Prediction System untuk rasio murid-guru 31 kecamatan Kota Surabaya.

## Instalasi
Butuh Python 3.12 atau lebih baru.

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS/Linux
    pip install -r requirements.txt

## Menjalankan aplikasi
    streamlit run app.py

Model sudah disertakan. Jika versi library Anda berbeda dari requirements.txt dan model gagal
dimuat, latih ulang dengan menjalankan ketiga notebook.

## Notebook (jalankan berurutan)
1. notebooks/01_data_exploration.ipynb  menulis data/processed/data_bersih_long.csv
2. notebooks/02_clustering_final.ipynb  menulis model clustering dan outputs/cluster_*.csv
3. notebooks/03_prediction_final.ipynb  menulis model prediksi dan metrik

## Pengujian
    python tests/test_app.py

## Struktur
    app.py               antarmuka Streamlit
    src/preprocessing.py cleaning dan fitur (dipakai training dan aplikasi)
    src/training.py      eksperimen dan finalisasi model
    src/*_service.py     backend clustering, prediksi, statistik
    src/ai_assistant.py  asisten opsional
    data/ models/ outputs/ assets/

Model clustering dan prediksi beserta scaler dan metadata ada di models/.

## AI Assistant (opsional, mati secara bawaan)
Ubah ENABLE_AI_ASSISTANT di src/ai_assistant.py, atau isi .streamlit/secrets.toml:

    ENABLE_AI_ASSISTANT = "true"
    LLM_BASE_URL = "https://.../v1"
    LLM_API_KEY = "..."
    LLM_MODEL = "..."

Penyedia harus mendukung endpoint /chat/completions bergaya OpenAI. Integrasi ini belum diuji
dengan penyedia nyata.

## Deployment (Streamlit Community Cloud)
Unggah folder ke GitHub, pilih app.py sebagai entry point, pilih versi Python yang sesuai,
dan isi Secrets bila AI dipakai. Jangan commit secrets.toml.

## Keterbatasan
- Data tingkat kecamatan, sampai 10/2026.
- Peta belum ada karena berkas GeoJSON tidak tersedia.
- Muat berkas .joblib hanya dari sumber tepercaya.
