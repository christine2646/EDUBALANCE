"""AI Assistant opsional. LLM hanya menjelaskan angka dari backend.

Aktifkan dengan ENABLE_AI_ASSISTANT = True (atau env/secrets). Mendukung API
bergaya OpenAI (/chat/completions): isi LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
"""
import os

import requests

ENABLE_AI_ASSISTANT = False

SYSTEM = ("Anda asisten EduBalance. Jawab dalam Bahasa Indonesia, singkat, hanya berdasarkan KONTEKS. "
          "Jangan membuat angka, prediksi, atau label cluster sendiri. Jika tidak ada di konteks, katakan begitu. "
          "Rasio murid-guru bukan ukuran mutu pendidikan.")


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
                          json={"model": model, "messages": messages, "max_tokens": 600})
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
