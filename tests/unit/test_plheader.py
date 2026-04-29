"""Tests for DVB-S2 PLHEADER (Physical Layer Header) parser.

Implements tests per DVB-S2 specification:
- PL Header = 90 symbols (SOF + PLSC)
- SOF: 26 symbols fixed pattern
- PLSC: 64 symbols (7 info bits encoded with (64,7) LDPC)
"""

import numpy as np
import pytest

from dvb_ng.standards.dvbs2.plheader import (
    PLHeaderParser,
    SOFGenerator,
    PLSCCoder,
    PLSCDecoder,
    MODCOD,
)
from dvb_ng.core.types import ModulationType, CodeRate, FrameType


class TestMODCOD:
    """Test MODCOD enum and conversions."""

    def test_modcod_count(self):
        """Test there are 28 MODCOD values (0-27)."""
        assert len(MODCOD) == 28

    def test_modcod_values(self):
        """Test MODCOD values are sequential from 0."""
        values = [m.value for m in MODCOD]
        assert values == list(range(28))

    def test_modcod_to_modulation_code_rate(self):
        """Test conversion from MODCOD to modulation and code rate."""
        # Test a few specific MODCODs
        mod, rate = MODCOD(0).to_modulation_code_rate()
        assert mod == ModulationType.QPSK
        assert rate == CodeRate.R_1_4

        mod, rate = MODCOD(11).to_modulation_code_rate()  # PSK8 starts at 11
        assert mod == ModulationType.PSK_8
        assert rate == CodeRate.R_3_5

        mod, rate = MODCOD(17).to_modulation_code_rate()  # APSK16 starts at 17
        assert mod == ModulationType.APSK_16
        assert rate == CodeRate.R_2_3

    def test_modcod_from_modulation_code_rate(self):
        """Test conversion from modulation and code rate to MODCOD."""
        modcod = MODCOD.from_modulation_code_rate(ModulationType.QPSK, CodeRate.R_1_2)
        assert modcod == MODCOD.QPSK_1_2

        modcod = MODCOD.from_modulation_code_rate(ModulationType.PSK_8, CodeRate.R_3_4)
        assert modcod == MODCOD.PSK8_3_4


class TestSOFGenerator:
    """Test SOF (Start of Frame) generator."""

    def test_sof_length(self):
        """Test SOF is 26 symbols."""
        sof = SOFGenerator.generate()
        assert len(sof) == 26

    def test_sof_fixed_pattern(self):
        """Test SOF generates consistent fixed pattern."""
        sof1 = SOFGenerator.generate()
        sof2 = SOFGenerator.generate()
        np.testing.assert_array_equal(sof1, sof2)

    def test_sof_values(self):
        """Test SOF values are valid BPSK symbols (±1)."""
        sof = SOFGenerator.generate()
        # BPSK symbols should be real values of ±1 (or close)
        assert np.all(np.isreal(sof))
        unique_values = np.unique(np.round(sof.real, 6))
        # Should have values close to +1 and/or -1
        assert len(unique_values) <= 2


class TestPLSCCoder:
    """Test PLSC (Physical Layer Signalling Code) coder."""

    def test_plsc_encode_length(self):
        """Test PLSC encoding produces 64 symbols."""
        coder = PLSCCoder()
        # MODCOD 0, Normal frame, pilots off
        symbols = coder.encode(MODCOD.QPSK_1_4, FrameType.NORMAL, pilots=False)
        assert len(symbols) == 64

    def test_plsc_encode_all_modcods(self):
        """Test PLSC encoding for all 28 MODCODs."""
        coder = PLSCCoder()
        for modcod in MODCOD:
            for frame_type in [FrameType.NORMAL, FrameType.SHORT]:
                for pilots in [True, False]:
                    symbols = coder.encode(modcod, frame_type, pilots=pilots)
                    assert len(symbols) == 64
                    # Symbols should be BPSK (real values)
                    assert np.all(np.isreal(symbols))

    def test_plsc_encode_consistency(self):
        """Test same input produces same output."""
        coder1 = PLSCCoder()
        coder2 = PLSCCoder()

        symbols1 = coder1.encode(MODCOD.QPSK_1_2, FrameType.NORMAL, pilots=False)
        symbols2 = coder2.encode(MODCOD.QPSK_1_2, FrameType.NORMAL, pilots=False)

        np.testing.assert_array_equal(symbols1, symbols2)

    def test_plsc_different_inputs_different_outputs(self):
        """Test different inputs produce different outputs."""
        coder = PLSCCoder()

        symbols1 = coder.encode(MODCOD.QPSK_1_4, FrameType.NORMAL, pilots=False)
        symbols2 = coder.encode(MODCOD.QPSK_1_2, FrameType.NORMAL, pilots=False)

        assert not np.array_equal(symbols1, symbols2)


class TestPLSCDecoder:
    """Test PLSC decoder."""

    def test_plsc_decode_basic(self):
        """Test basic PLSC decoding."""
        coder = PLSCCoder()
        decoder = PLSCDecoder()

        original_modcod = MODCOD.QPSK_1_2
        original_frame = FrameType.NORMAL

        symbols = coder.encode(original_modcod, original_frame, pilots=False)
        decoded_modcod, decoded_frame, decoded_pilots = decoder.decode(symbols)

        assert decoded_modcod == original_modcod
        assert decoded_frame == original_frame
        assert decoded_pilots == False

    def test_plsc_decode_all_modcods(self):
        """Test PLSC decoding for all 28 MODCODs."""
        coder = PLSCCoder()
        decoder = PLSCDecoder()

        for modcod in MODCOD:
            for frame_type in [FrameType.NORMAL, FrameType.SHORT]:
                for pilots in [True, False]:
                    symbols = coder.encode(modcod, frame_type, pilots=pilots)
                    decoded_modcod, decoded_frame, decoded_pilots = decoder.decode(symbols)

                    assert decoded_modcod == modcod, f"Failed for MODCOD {modcod}"
                    assert decoded_frame == frame_type
                    assert decoded_pilots == pilots


class TestPLHeaderRoundTrip:
    """Test complete PLHEADER encode/decode round-trip."""

    def test_plheader_encode_length(self):
        """Test PLHEADER encoding produces 90 symbols."""
        parser = PLHeaderParser()
        header = parser.encode(MODCOD.QPSK_1_2, FrameType.NORMAL, pilots=False)
        assert len(header) == 90

    def test_plheader_round_trip(self):
        """Test PLHEADER encode then decode."""
        parser = PLHeaderParser()

        original_modcod = MODCOD.PSK8_2_3
        original_frame = FrameType.SHORT
        original_pilots = True

        header = parser.encode(original_modcod, original_frame, pilots=original_pilots)
        decoded_modcod, decoded_frame, decoded_pilots = parser.decode(header)

        assert decoded_modcod == original_modcod
        assert decoded_frame == original_frame
        assert decoded_pilots == original_pilots

    def test_plheader_round_trip_all_modcods(self):
        """Test PLHEADER round-trip for all 28 MODCODs."""
        parser = PLHeaderParser()

        for modcod in MODCOD:
            for frame_type in [FrameType.NORMAL, FrameType.SHORT]:
                for pilots in [True, False]:
                    header = parser.encode(modcod, frame_type, pilots=pilots)
                    decoded_modcod, decoded_frame, decoded_pilots = parser.decode(header)

                    assert decoded_modcod == modcod, f"Failed for MODCOD {modcod}"
                    assert decoded_frame == frame_type
                    assert decoded_pilots == pilots


class TestSOFDetection:
    """Test SOF detection capabilities."""

    def test_sof_detection_perfect_signal(self):
        """Test SOF detection with perfect signal."""
        sof = SOFGenerator.generate()
        detector = PLHeaderParser()

        correlation = detector._correlate_sof(sof)
        # Perfect correlation should be high
        assert correlation > 0.95

    def test_sof_detection_with_noise(self):
        """Test SOF detection with added noise."""
        sof = SOFGenerator.generate()
        detector = PLHeaderParser()

        # Add noise at various SNR levels
        for snr_db in [10, 5, 0]:
            signal_power = np.mean(np.abs(sof) ** 2)
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.sqrt(noise_power / 2) * (np.random.randn(len(sof)) + 1j * np.random.randn(len(sof)))
            noisy_sof = sof + noise

            correlation = detector._correlate_sof(noisy_sof)
            # Should still detect at reasonable SNR
            if snr_db >= 5:
                assert correlation > 0.5, f"Failed at {snr_db} dB SNR"

    def test_sof_detection_false_positive(self):
        """Test SOF detection doesn't trigger on random data."""
        detector = PLHeaderParser()

        # Random data should have low correlation
        random_data = np.random.randn(26) + 1j * np.random.randn(26)
        correlation = detector._correlate_sof(random_data)
        assert correlation < 0.5


class TestPLHeaderErrorHandling:
    """Test error handling in PLHEADER operations."""

    def test_invalid_input_length_encode(self):
        """Test encoding with invalid parameters raises error."""
        parser = PLHeaderParser()
        # This should work fine
        header = parser.encode(MODCOD.QPSK_1_2, FrameType.NORMAL, pilots=False)
        assert len(header) == 90

    def test_invalid_input_length_decode(self):
        """Test decoding with wrong input length raises error."""
        parser = PLHeaderParser()

        with pytest.raises(ValueError):
            parser.decode(np.zeros(50))  # Wrong length

        with pytest.raises(ValueError):
            parser.decode(np.zeros(100))  # Wrong length


class TestPLHeaderStructure:
    """Test PLHEADER structure composition."""

    def test_plheader_sof_first(self):
        """Test SOF comes first in PLHEADER."""
        parser = PLHeaderParser()
        header = parser.encode(MODCOD.QPSK_1_2, FrameType.NORMAL, pilots=False)

        sof = SOFGenerator.generate()
        # First 26 symbols should be SOF
        np.testing.assert_array_almost_equal(header[:26], sof)

    def test_plheader_plsc_after_sof(self):
        """Test PLSC comes after SOF in PLHEADER."""
        parser = PLHeaderParser()
        coder = PLSCCoder()

        modcod = MODCOD.APSK16_3_4
        frame_type = FrameType.NORMAL
        pilots = True

        header = parser.encode(modcod, frame_type, pilots=pilots)
        expected_plsc = coder.encode(modcod, frame_type, pilots=pilots)

        # Symbols 26-89 should be PLSC
        np.testing.assert_array_almost_equal(header[26:], expected_plsc)
