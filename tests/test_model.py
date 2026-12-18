import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import (Match, TeamForm, fuse_lambda, p_half_time_draw,  # noqa: E402
                   p_total_3_4, scheme_f, shrunk_lambda)


def test_p34_peaks_near_3_5():
    assert p_total_3_4(3.5) > p_total_3_4(2.0)
    assert p_total_3_4(3.5) > p_total_3_4(5.5)
    assert 0.35 < p_total_3_4(3.13) < 0.45


def test_shrinkage_pulls_to_prior():
    assert shrunk_lambda(0, 0, 0) == 2.65
    small = shrunk_lambda(20, 20, 4)     # observed 10.0, tiny sample
    large = shrunk_lambda(500, 500, 100)
    assert small < large < 10.0


def test_fusion_clamp():
    assert fuse_lambda(9.0, 3.0, "full") == 3.0 * 1.12
    assert fuse_lambda(0.5, 3.0, "full") == 3.0 * 0.88


def test_ht_draw_decreases_with_lambda():
    assert p_half_time_draw(2.0) > p_half_time_draw(3.5)


def test_scheme_f():
    ms = [Match(TeamForm("A", 18, 34, 20), TeamForm("B", 18, 28, 26), 3.05),
          Match(TeamForm("C", 18, 15, 14), TeamForm("D", 18, 16, 15), 2.30)]
    picks = scheme_f(ms)
    assert picks["total_3_4"].home.name == "A"
    assert picks["half_time_draw"].home.name == "C"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
