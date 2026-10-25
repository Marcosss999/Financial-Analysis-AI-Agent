"""辩论机制检查的统计函数自检：用手算得出答案的小例子，防止检查脚本本身写错。"""
import numpy as np

from experiments.debate_mechanism_check import (adj_stats, band_index, flip_exposure, noise_scenario,
                                                 rank_stats, realized_flip_rate)

EDGES = [4.8, 6.3, 7.5]


def test_band_index():
    assert [band_index(s, EDGES) for s in (4.0, 4.8, 6.29, 6.3, 7.5, 9.0)] == [0, 1, 1, 2, 3, 3]


def test_flip_exposure_by_hand():
    # 5.0: 距 4.8 档线 0.2 且在其上 -> 下调 0.8 会跌破 -> 可能下跌档；距 6.3 为 1.3 > 0.8 -> 不会上跨
    # 6.0: 距 6.3 为 0.3 -> 可能上跨档
    # 5.7: 距 4.8 为 0.9（大于 0.8，下调不会跌破）；距 6.3 为 0.6 -> 可能上跨档
    # 9.5: 远离所有档线 -> 都不可能
    r = flip_exposure([5.0, 6.0, 5.7, 9.5], EDGES, 0.8)
    assert r["up_possible"] == 0.5 and r["down_possible"] == 0.25 and r["any_possible"] == 0.75


def test_flip_exposure_zero_when_adjust_zero():
    assert flip_exposure([4.8, 6.3, 7.5, 5.5], EDGES, 0.0)["any_possible"] == 0.0


def test_realized_flip_rate():
    assert realized_flip_rate([5.0, 6.0, 9.0], [4.7, 6.1, 9.0], EDGES) == 1 / 3


def test_adj_stats_and_rank_stats_identity():
    rows = {"d1": {"off": list(np.linspace(3, 8, 10)), "on": list(np.linspace(3, 8, 10) + 0.3)}}
    assert adj_stats([0.0, 0.0, 0.5, -0.5])["abs_max"] == 0.5
    rk = rank_stats(rows)
    assert rk["mean_spearman_on_vs_off"] > 0.9999 and rk["share_dates_rank_identical"] == 1.0  # 整体平移不改排序
    assert rk["mean_cross_section_sd_adj"] < 1e-9


def test_noise_scenario_zero_noise_keeps_everything():
    rows = {"d1": {"off": list(np.linspace(3, 8, 10)), "on": []}}
    r = noise_scenario(rows, EDGES, 0.0)
    assert r["flip_rate"] == 0.0 and r["mean_spearman_vs_base"] > 0.9999
