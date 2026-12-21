"""Testovi za RT-DETR s template slikom: imena varijanti i putanje (bez GPU-a i Ultralyticsa)."""
from src.experiment_4_rtdetr.rtdetr_template import TEMPLATE_MODES, variant_name


def test_variant_names():
    assert variant_name("ttd") == "rtdetr_template_ttd"
    assert variant_name("tt", "960") == "rtdetr_template_tt_960"
    assert TEMPLATE_MODES == ("ttd", "tt")
