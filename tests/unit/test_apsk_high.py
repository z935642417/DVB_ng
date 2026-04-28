"""Tests for high-order APSK constellations (64/128/256)."""
import numpy as np
from dvb_ng.core.types import CodeRate
from dvb_ng.demapping.apsk_high import get_64apsk_constellation, get_128apsk_constellation, get_256apsk_constellation


class Test64APSK:
    def test_constellation_has_64_points(self):
        points, _ = get_64apsk_constellation(CodeRate.R_3_4)
        assert len(points) == 64

    def test_all_points_unique(self):
        points, _ = get_64apsk_constellation(CodeRate.R_3_4)
        assert len(np.unique(points)) == 64

    def test_power_normalized(self):
        points, _ = get_64apsk_constellation(CodeRate.R_3_4)
        power = np.abs(points) ** 2
        avg_power = np.mean(power)
        assert abs(avg_power - 1.0) < 0.05

    def test_bit_mapping_shape(self):
        _, bits = get_64apsk_constellation(CodeRate.R_3_4)
        assert bits.shape == (64, 6)


class Test128APSK:
    def test_constellation_has_128_points(self):
        points, _ = get_128apsk_constellation(CodeRate.R_3_4)
        assert len(points) == 128

    def test_power_normalized(self):
        points, _ = get_128apsk_constellation(CodeRate.R_3_4)
        avg_power = np.mean(np.abs(points) ** 2)
        assert abs(avg_power - 1.0) < 0.05

    def test_bit_mapping_shape(self):
        _, bits = get_128apsk_constellation(CodeRate.R_3_4)
        assert bits.shape == (128, 7)


class Test256APSK:
    def test_constellation_has_256_points(self):
        points, _ = get_256apsk_constellation(CodeRate.R_3_4)
        assert len(points) == 256

    def test_power_normalized(self):
        points, _ = get_256apsk_constellation(CodeRate.R_3_4)
        avg_power = np.mean(np.abs(points) ** 2)
        assert abs(avg_power - 1.0) < 0.05

    def test_bit_mapping_shape(self):
        _, bits = get_256apsk_constellation(CodeRate.R_3_4)
        assert bits.shape == (256, 8)


class TestCrossRateGamma:
    def test_different_rates_give_different_constellations(self):
        points_r34, _ = get_64apsk_constellation(CodeRate.R_3_4)
        points_r56, _ = get_64apsk_constellation(CodeRate.R_5_6)
        assert not np.array_equal(points_r34, points_r56)
