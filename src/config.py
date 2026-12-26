"""Konfigurasi tunggal yang dipakai notebook dan aplikasi."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data/raw/new-sekolah-murid-guru-dan-rasio-murid-guru-menurut-jenjang-pendidikan-per-kecamatan.csv"
CLEAN_CSV = ROOT / "data/processed/data_bersih_long.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

SEED = 42
JENJANG = ["SD", "SMP", "MI", "MTs"]
HORIZONS = [1, 2, 3, 4, 5, 6]
TARGET_HORIZON = 6
TRAIN_LAST_YEAR, VAL_YEAR, TEST_YEAR = 2024, 2025, 2026
CLUSTER_CUTOFF = "2024-12-01"
BULAN = {b: i for i, b in enumerate(
    "januari februari maret april mei juni juli agustus september oktober november desember".split(), 1)}
