"""Phase 1 端到端冒烟测试

验证里程碑1: Infrastructure complete, can read and preprocess IQ data
"""

import numpy as np
import tempfile
import os

print("=" * 60)
print("Phase 1 端到端冒烟测试")
print("=" * 60)

# 1. 创建测试IQ数据文件
print("\n[1/5] 创建 16-bit IQ 测试文件...")
# 创建一个简单的QPSK-like信号
fs = 1e6  # 1MHz采样率
symbol_rate = 100e3  # 100k符号率
num_samples = 10000

# 生成一些测试IQ样本
i_samples = np.random.randint(-10000, 10000, num_samples, dtype=np.int16)
q_samples = np.random.randint(-10000, 10000, num_samples, dtype=np.int16)
interleaved = np.empty(num_samples * 2, dtype=np.int16)
interleaved[0::2] = i_samples
interleaved[1::2] = q_samples

with tempfile.NamedTemporaryFile(delete=False, suffix='.iq') as f:
    interleaved.tofile(f.name)
    test_file = f.name
    
print(f"  ✓ 创建测试文件: {test_file}")
print(f"  ✓ 文件大小: {os.path.getsize(test_file)} bytes")
print(f"  ✓ IQ样本数: {num_samples}")

# 2. 用 IQReader 读取
print("\n[2/5] 用 IQReader 读取数据...")
from dvb_ng.io.iq_reader import IQReader

reader = IQReader()
iq_data = reader.read_int16_iq(test_file)

print(f"  ✓ 读取成功")
print(f"  ✓ 数据形状: {iq_data.shape}")
print(f"  ✓ 数据类型: {iq_data.dtype}")
print(f"  ✓ 数据范围: [{iq_data.real.min():.3f}, {iq_data.real.max():.3f}] + j[{iq_data.imag.min():.3f}, {iq_data.imag.max():.3f}]")
assert iq_data.dtype == np.complex64, "数据类型必须是 complex64"
assert len(iq_data) == num_samples, "样本数不匹配"

# 3. 用 DVBS2Config 配置
print("\n[3/5] 配置 DVB-S2 参数...")
from dvb_ng.core.config import DVBS2Config
from dvb_ng.core.types import ModulationType, CodeRate, RollOff, FrameType

config = DVBS2Config(
    modulation=ModulationType.QPSK,
    code_rate=CodeRate.R_1_2,
    rolloff=RollOff.R_0_20,
    frame_type=FrameType.NORMAL,
    symbol_rate=symbol_rate,
    sample_rate=fs,
    pilot_blocks=True
)

print(f"  ✓ 调制方式: {config.modulation.value}")
print(f"  ✓ 码率: {config.code_rate.name}")
print(f"  ✓ 滚降系数: {config.rolloff.value}")
print(f"  ✓ 帧类型: {config.frame_type.value}")
print(f"  ✓ 符号率: {config.symbol_rate/1e6:.2f} MHz")
print(f"  ✓ 采样率: {config.sample_rate/1e6:.2f} MHz")
print(f"  ✓ 每符号比特数: {config.get_bits_per_symbol()}")
print(f"  ✓ 帧长度: {config.get_frame_length()} bits")

assert config.is_valid_modcod(), "MODCOD组合必须有效"
assert config.get_bits_per_symbol() == 2, "QPSK必须是2 bits/symbol"

# 4. 用 DigitalDownConverter 处理
print("\n[4/5] 用 DigitalDownConverter 处理信号...")
from dvb_ng.dsp.ddc import DigitalDownConverter

ddc = DigitalDownConverter(sample_rate=fs)

# 应用频率校正和降采样
output_rate = symbol_rate * 2  # 2x符号率
ddc_output = ddc.process_complex(
    iq_data,
    frequency_offset=0.0,  # 无频偏
    output_rate=output_rate,
    bandwidth=symbol_rate * 1.2  # 1.2倍符号率带宽
)

print(f"  ✓ DDC处理成功")
print(f"  ✓ 输入样本数: {len(iq_data)}")
print(f"  ✓ 输出样本数: {len(ddc_output)}")
print(f"  ✓ 输出数据类型: {ddc_output.dtype}")
print(f"  ✓ 输出采样率: {output_rate/1e6:.2f} MHz")
print(f"  ✓ 降采样比: {len(iq_data)/len(ddc_output):.2f}x")

assert ddc_output.dtype == np.complex64, "输出必须是 complex64"
assert len(ddc_output) < len(iq_data), "必须完成降采样"

# 5. 验证输出
print("\n[5/5] 验证输出...")
print(f"  ✓ 输出 shape: {ddc_output.shape}")
print(f"  ✓ 输出 dtype: {ddc_output.dtype}")
print(f"  ✓ 输出实部范围: [{ddc_output.real.min():.4f}, {ddc_output.real.max():.4f}]")
print(f"  ✓ 输出虚部范围: [{ddc_output.imag.min():.4f}, {ddc_output.imag.max():.4f}]")
print(f"  ✓ 输出幅度均值: {np.abs(ddc_output).mean():.4f}")
print(f"  ✓ 输出相位范围: [{np.angle(ddc_output).min():.4f}, {np.angle(ddc_output).max():.4f}] rad")

# 清理
os.unlink(test_file)

print("\n" + "=" * 60)
print("✅ Phase 1 端到端冒烟测试通过!")
print("=" * 60)
print("\n验证的组件:")
print("  ✓ IQReader - 16-bit IQ文件读取")
print("  ✓ DVBS2Config - DVB-S2配置管理")
print("  ✓ DigitalDownConverter - 数字下变频")
print("\n验证的功能:")
print("  ✓ 文件I/O")
print("  ✓ 数据类型转换")
print("  ✓ 配置验证")
print("  ✓ 信号处理链")
print("  ✓ 降采样")
print("\n里程碑1达成: Infrastructure complete, can read and preprocess IQ data")
