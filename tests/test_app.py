"""Uji asap: python tests/test_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

from src import data_loader as D
from src.prediction_service import PredictionService


def test_pages():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    for page in ["Dashboard", "Clustering", "Prediksi", "Dataset"]:
        at.radio(key="nav").set_value(page).run()
        assert not at.exception, (page, at.exception)


def test_filters_and_actions():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.multiselect(key="dash_kec").set_value(["Bulak"]).run()
    assert at.metric[0].value == "1" and not at.exception
    at.radio(key="nav").set_value("Clustering").run()
    name = at.multiselect(key="clu_cluster").options[-1]
    at.multiselect(key="clu_cluster").set_value([name]).run()
    assert not at.exception
    at.radio(key="nav").set_value("Prediksi").run()
    next(b for b in at.button if b.label == "Jalankan prediksi").click().run()
    next(b for b in at.button if b.label == "Hitung Simulasi").click().run()
    assert not at.exception and not at.error


def test_services():
    pred = PredictionService(D.load_clean())
    for kec, levels in pred.options().items():
        for jen in levels:
            _, table = pred.forecast(kec, jen)
            assert len(table) == 6 and (table["prediksi"] >= 0).all()
    kec = "Bulak"
    base = pred.history(kec, "SD").query("not imputed").iloc[-1]
    _, a = pred.forecast(kec, "SD")
    _, b, _ = pred.simulate(kec, "SD", int(base.murid), int(base.guru), int(base.sekolah))
    assert (abs(a.prediksi - b.prediksi) < 1e-9).all()
    try:
        pred.simulate(kec, "SD", 100, 0, 1)
        raise AssertionError("guru=0 harus ditolak")
    except ValueError:
        pass


if __name__ == "__main__":
    for test in (test_services, test_pages, test_filters_and_actions):
        test()
        print("LULUS", test.__name__)
