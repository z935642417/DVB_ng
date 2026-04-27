"""Benchmark tests for DVB-ng performance evaluation.

Measures execution time for key pipeline components:
- DDC (Digital Down Converter)
- RRC Filter
- Timing Recovery
- Carrier Recovery
- Demapper
- LDPC Encoder/Decoder
"""

import time
import numpy as np
import pytest

from dvb_ng.core.types import ModulationType, CodeRate, FrameType, RollOff
from dvb_ng.core.config import DVBS2Config
from dvb_ng.dsp.ddc import DigitalDownConverter
from dvb_ng.dsp.rrc_filter import RRCFilter
from dvb_ng.dsp.timing_recovery import GardnerTimingRecovery
from dvb_ng.dsp.carrier_recovery import CostasLoop
from dvb_ng.demapping.demapper import Demapper
from dvb_ng.fec.ldpc_matrix import LDPCCodeParameters, CodeRate as LDPCCodeRate, FrameType as LDPCFrameType
from dvb_ng.fec.ldpc_decoder import LDPCDecoder, LDPCEncoder


class BenchmarkResult:
    """Store benchmark result."""
    def __init__(self, name: str, duration: float, items_processed: int):
        self.name = name
        self.duration = duration
        self.items_processed = items_processed
        self.throughput = items_processed / duration if duration > 0 else 0
    
    def __str__(self):
        return f"{self.name}: {self.duration:.3f}s ({self.throughput:.0f} items/sec)"


def benchmark(func, *args, iterations=1, **kwargs):
    """Run benchmark and return result."""
    start = time.time()
    for _ in range(iterations):
        result = func(*args, **kwargs)
    end = time.time()
    return result, end - start


class TestBenchmarkDDC:
    """Benchmark Digital Down Converter."""
    
    def test_ddc_frequency_shift(self):
        """Benchmark frequency shift operation."""
        ddc = DigitalDownConverter(sample_rate=4e6)
        signal = np.random.randn(100000) + 1j * np.random.randn(100000)
        
        _, result = benchmark(ddc.frequency_shift, signal, 100e3, iterations=10)
        
        bench = BenchmarkResult("DDC Frequency Shift", result, 100000 * 10)
        print(f"\n{bench}")
    
    def test_ddc_lowpass_filter(self):
        """Benchmark lowpass filter."""
        ddc = DigitalDownConverter(sample_rate=4e6)
        signal = np.random.randn(100000) + 1j * np.random.randn(100000)
        
        _, result = benchmark(ddc.lowpass_filter, signal, 1e6, iterations=5)
        
        bench = BenchmarkResult("DDC Lowpass Filter", result, 100000 * 5)
        print(f"\n{bench}")


class TestBenchmarkRRC:
    """Benchmark RRC Filter."""
    
    def test_rrc_matched_filter(self):
        """Benchmark matched filtering."""
        rrc = RRCFilter(sample_rate=4e6, symbol_rate=1e6, rolloff=0.20)
        signal = np.random.randn(100000) + 1j * np.random.randn(100000)
        
        _, result = benchmark(rrc.matched_filter, signal, iterations=5)
        
        bench = BenchmarkResult("RRC Matched Filter", result, 100000 * 5)
        print(f"\n{bench}")


class TestBenchmarkTimingRecovery:
    """Benchmark Timing Recovery."""
    
    def test_gardner_timing_recovery(self):
        """Benchmark Gardner timing recovery."""
        tr = GardnerTimingRecovery(sps=4)
        samples = np.random.randn(10000) + 1j * np.random.randn(10000)
        
        tr.reset()
        _, result = benchmark(tr.process_block, samples, iterations=3)
        
        bench = BenchmarkResult("Gardner Timing Recovery", result, 10000 * 3)
        print(f"\n{bench}")


class TestBenchmarkCarrierRecovery:
    """Benchmark Carrier Recovery."""
    
    def test_costas_loop(self):
        """Benchmark Costas loop."""
        costas = CostasLoop(modulation=ModulationType.QPSK, sample_rate=1e6)
        symbols = np.random.randn(5000) + 1j * np.random.randn(5000)
        
        costas.reset()
        _, result = benchmark(costas.process_block, symbols, iterations=3)
        
        bench = BenchmarkResult("Costas Loop", result, 5000 * 3)
        print(f"\n{bench}")


class TestBenchmarkDemapper:
    """Benchmark Demapper."""
    
    def test_qpsk_hard_demap(self):
        """Benchmark QPSK hard demapping."""
        demapper = Demapper(modulation=ModulationType.QPSK)
        symbols = np.random.randn(10000) + 1j * np.random.randn(10000)
        
        _, result = benchmark(demapper.demap_hard, symbols, iterations=10)
        
        bench = BenchmarkResult("QPSK Hard Demap", result, 10000 * 10)
        print(f"\n{bench}")
    
    def test_qpsk_soft_demap(self):
        """Benchmark QPSK soft demapping."""
        demapper = Demapper(modulation=ModulationType.QPSK)
        symbols = np.random.randn(10000) + 1j * np.random.randn(10000)
        
        _, result = benchmark(demapper.demap_soft, symbols, 0.1, iterations=10)
        
        bench = BenchmarkResult("QPSK Soft Demap", result, 10000 * 10)
        print(f"\n{bench}")
    
    def test_8psk_hard_demap(self):
        """Benchmark 8PSK hard demapping."""
        demapper = Demapper(modulation=ModulationType.PSK_8)
        symbols = np.random.randn(10000) + 1j * np.random.randn(10000)
        
        _, result = benchmark(demapper.demap_hard, symbols, iterations=10)
        
        bench = BenchmarkResult("8PSK Hard Demap", result, 10000 * 10)
        print(f"\n{bench}")


class TestBenchmarkLDPC:
    """Benchmark LDPC Encoder/Decoder."""
    
    def test_ldpc_encode_short_frame(self):
        """Benchmark LDPC encoding for short frame."""
        params = LDPCCodeParameters(
            frame_type=LDPCFrameType.SHORT,
            code_rate=LDPCCodeRate.R_1_2
        )
        encoder = LDPCEncoder(params)
        message = np.random.randint(0, 2, size=params.k, dtype=np.uint8)
        
        _, result = benchmark(encoder.encode, message, iterations=5)
        
        bench = BenchmarkResult("LDPC Encode (Short, 1/2)", result, 5)
        print(f"\n{bench}")
    
    def test_ldpc_decode_short_frame(self):
        """Benchmark LDPC decoding for short frame."""
        params = LDPCCodeParameters(
            frame_type=LDPCFrameType.SHORT,
            code_rate=LDPCCodeRate.R_1_2
        )
        decoder = LDPCDecoder(params)
        
        # Create random LLRs
        llrs = np.random.randn(params.n).astype(np.float32)
        
        _, result = benchmark(decoder.decode, llrs, iterations=3)
        
        bench = BenchmarkResult("LDPC Decode (Short, 1/2)", result, 3)
        print(f"\n{bench}")
        
        # Performance target: < 0.5s per frame
        assert result / 3 < 0.5, f"Decoding too slow: {result/3:.3f}s per frame"
    
    @pytest.mark.skip(reason="Normal frame encoding may be slow without optimization")
    def test_ldpc_encode_normal_frame(self):
        """Benchmark LDPC encoding for normal frame."""
        params = LDPCCodeParameters(
            frame_type=LDPCFrameType.NORMAL,
            code_rate=LDPCCodeRate.R_1_2
        )
        encoder = LDPCEncoder(params)
        message = np.random.randint(0, 2, size=params.k, dtype=np.uint8)
        
        _, result = benchmark(encoder.encode, message, iterations=1)
        
        bench = BenchmarkResult("LDPC Encode (Normal, 1/2)", result, 1)
        print(f"\n{bench}")


def run_all_benchmarks():
    """Run all benchmarks and print report."""
    print("=" * 60)
    print("DVB-ng Performance Benchmarks")
    print("=" * 60)
    
    # Run each benchmark
    test_classes = [
        TestBenchmarkDDC,
        TestBenchmarkRRC,
        TestBenchmarkTimingRecovery,
        TestBenchmarkCarrierRecovery,
        TestBenchmarkDemapper,
        TestBenchmarkLDPC,
    ]
    
    for cls in test_classes:
        print(f"\n{cls.__name__}:")
        instance = cls()
        for name in dir(instance):
            if name.startswith('test_'):
                try:
                    getattr(instance, name)()
                except Exception as e:
                    print(f"  {name}: FAILED - {e}")


if __name__ == '__main__':
    run_all_benchmarks()
