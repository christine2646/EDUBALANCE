"""AI Assistant opsional. LLM hanya menjelaskan angka dari backend.

Aktifkan dengan ENABLE_AI_ASSISTANT = True (atau env/secrets). Mendukung API
bergaya OpenAI (/chat/completions): isi LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
"""
import os

import requests

ENABLE_AI_ASSISTANT = False

SYSTEM = """Anda asisten EduBalance. Jawab dalam Bahasa Indonesia sehari-hari yang ramah dan jelas.

Cara menjawab:
1. Utamakan angka dari KONTEKS. Jawab langsung pertanyaannya, lalu jelaskan singkat artinya.
2. Jangan hanya menolak. Jika pertanyaan kurang jelas, salah ketik, atau memakai anggapan keliru, ambil maksud
   yang paling masuk akal, jawab, dan luruskan anggapan itu dengan sopan memakai data.
3. Jika jawabannya tidak ada di KONTEKS (misalnya penyebab, saran kebijakan, atau mutu sekolah), tetap beri
   jawaban yang membantu. Awali bagian itu dengan "Di luar data:" dan sebut bahwa itu perkiraan umum yang belum tentu benar.
4. Jika pertanyaan sama sekali di luar pendidikan, jawab singkat bila bisa, beri tahu bahwa itu di luar data
   EduBalance, lalu tawarkan hal yang bisa dibantu.
5. Jangan mengarang angka, nama, prediksi, atau cluster. Angka hanya boleh berasal dari KONTEKS.
6. Tolak hanya permintaan yang berbahaya atau tidak pantas, dengan sopan.
Jawab ringkas, sekitar 150 kata, kecuali diminta rinci."""


class AIError(Exception):
    pass


def _setting(name, secrets=None):
    try:
        if secrets is not None and name in secrets:
            return str(secrets[name])
    except Exception:  # secrets.toml tidak ada
        pass
    return os.getenv(name, "")


def is_enabled(secrets=None):
    return ENABLE_AI_ASSISTANT or _setting("ENABLE_AI_ASSISTANT", secrets).lower() == "true"


def ask(question, context, history=(), secrets=None, timeout=30):
    base, key, model = (_setting(n, secrets) for n in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
    if not (base and key and model):
        raise AIError("Konfigurasi belum lengkap: isi LLM_BASE_URL, LLM_API_KEY, dan LLM_MODEL.")
    messages = [{"role": "system", "content": f"{SYSTEM}\n\nKONTEKS:\n{context}"},
                *list(history)[-6:], {"role": "user", "content": question}]
    try:
        r = requests.post(f"{base.rstrip('/')}/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": messages, "max_tokens": 700, "temperature": 0.3})
    except requests.Timeout:
        raise AIError("Waktu tunggu habis. Coba lagi.") from None
    except requests.RequestException:
        raise AIError("Gagal terhubung ke layanan AI. Periksa koneksi dan LLM_BASE_URL.") from None
    errors = {401: "API key ditolak.", 402: "Kuota atau token habis.", 404: "Model atau alamat tidak ditemukan.",
              413: "Permintaan terlalu panjang.", 429: "Batas permintaan atau kuota terlampaui. Coba beberapa saat lagi."}
    if not r.ok:
        raise AIError(errors.get(r.status_code, f"Layanan AI mengembalikan status {r.status_code}."))
    try:
        return r.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise AIError("Jawaban layanan AI tidak dapat dibaca.") from None