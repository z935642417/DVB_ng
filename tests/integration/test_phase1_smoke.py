"""Phase 1 End-to-End Smoke Test

验证里程碑1：基础设施完成，能读取和预处理IQ数据
"""

import numpy as np
import tempfile
import os

from dvb_ng.io.iq_reader import IQReader
from dvb_ng.core.config import DVBS2Config
from dvb_ng.dsp.ddc import DigitalDownConverter
from dvb_ng.core.types import ModulationType, CodeRate, RollOff, FrameType


def test_phase1_milestone_smoke():
    """Phase 1 里程碑冒烟测试
    
    流程：
    1. 创建16-bit IQ测试文件
    2. 用IQReader读取
    3. 用DVBS2Config配置
    4. 用DigitalDownConverter处理
    5. 验证输出shape和数据类型
    """
    print("\n=== Phase 1 里程碑冒烟测试 ===")
    
    # Step 1: 创建测试IQ数据（16-bit交错格式）
    print("1. 创建测试IQ文件...")
    num_samples = 10000
    
    # 生成一个带频率偏移的测试信号（模拟IF信号）
    fs = 10e6  # 10MHz采样率
    fc = 1e6   # 1MHz载波
    t = np.arange(num_samples) / fs
    
    # 创建QPSK调制的测试信号
    symbols = np.random.choice([1+1j, 1-1j, -1+1j, -1-1j], size=num_samples//10)
    # 上采样并应用RRC滤波器（简化版）
    from scipy import signal as sig
    upsampled = np.zeros(num_samples, dtype=np.complex64)
    upsampled[::10] = symbols[:len(upsampled[::10])]
    
    # 添加载波
    test_signal = upsampled * np.exp(1j * 2 * np.pi * fc * t)
    
    # 转换为16-bit整数
    i_data = (test_signal.real * 30000).astype(np.int16)
    q_data = (test_signal.imag * 30000).astype(np.int16)
    interleaved = np.empty(2 * num_samples, dtype=np.int16)
    interleaved[0::2] = i_data
    interleaved[1::2] = q_data
    
    # 写入临时文件
    with tempfile.NamedTemporaryFile(suffix='.iq', delete=False) as f:
        interleaved.tofile(f.name)
        temp_path = f.name
    
    try:
        # Step 2: 用IQReader读取
        print("2. 用IQReader读取...")
        reader = IQReader()
        iq_data = reader.read_int16_iq(temp_path)
        
        print(f"   - 输入文件大小: {os.path.getsize(temp_path)} bytes")
        print(f"   - 读取样本数: {len(iq_data)}")
        print(f"   - 数据类型: {iq_data.dtype}")
        assert len(iq_data) == num_samples, "样本数不匹配"
        assert iq_data.dtype == np.complex64, "数据类型错误"
        
        # Step 3: 配置DVB-S2
        print("3. 配置DVB-S2...")
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.NORMAL,
            symbol_rate=1e6,
            sample_rate=fs,
        )
        
        print(f"   - 调制方式: {config.modulation.value}")
        print(f"   - 码率: {config.code_rate.name}")
        print(f"   - 滚降系数: {config.rolloff.value}")
        assert config.is_valid_modcod(), "无效的MODCOD组合"
        
        # Step 4: 用DDC处理
        print("4. 用DigitalDownConverter处理...")
        ddc = DigitalDownConverter(sample_rate=fs)
        
        # 下变频到基带
        baseband = ddc.process_complex(
            iq_data,
            frequency_offset=fc,  # 移除1MHz载波
            output_rate=5e6,      # 降采样到5MHz
            bandwidth=2e6,        # 2MHz带宽
        )
        
        print(f"   - 输出样本数: {len(baseband)}")
        print(f"   - 输出数据类型: {baseband.dtype}")
        print(f"   - 输出幅度范围: [{np.abs(baseband).min():.4f}, {np.abs(baseband).max():.4f}]")
        
        # Step 5: 验证输出
        print("5. 验证输出...")
        assert baseband.dtype == np.complex64, "输出数据类型错误"
        assert len(baseband) < len(iq_data), "未降采样"
        assert len(baseband) > 0, "输出为空"
        assert np.isfinite(baseband).all(), "输出包含非有限值"
        
        print("\n[PASS] Phase 1 里程碑冒烟测试通过！")
        print("   - 能读取16-bit IQ文件")
        print("   - 能配置DVB-S2参数")
        print("   - 能进行数字下变频")
        print("   - 输出数据格式正确")
        
    finally:
        os.unlink(temp_path)


def test_if_signal_workflow():
    """测试IF实数信号处理流程"""
    print("\n=== IF实数信号测试 ===")
    
    # 创建IF测试信号
    fs = 10e6
    fc = 2e6  # 2MHz IF
    t = np.arange(10000) / fs
    if_signal = np.cos(2 * np.pi * fc * t)
    
    # 转换为16-bit
    int_signal = (if_signal * 32767).astype(np.int16)
    
    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
        int_signal.tofile(f.name)
        temp_path = f.name
    
    try:
        reader = IQReader()
        complex_data = reader.read_int16_real_to_complex(
            temp_path,
            sample_rate=fs,
            if_frequency=fc
        )
        
        print(f"   - IF信号长度: {len(if_signal)}")
        print(f"   - 基带信号长度: {len(complex_data)}")
        print(f"   - 数据类型: {complex_data.dtype}")
        
        assert complex_data.dtype == np.complex64
        assert len(complex_data) == len(if_signal)
        
        print("\n[PASS] IF信号处理测试通过！")
        
    finally:
        os.unlink(temp_path)


if __name__ == "__main__":
    test_phase1_milestone_smoke()
    test_if_signal_workflow()
    print("\n[DONE] 所有冒烟测试通过！Phase 1 达标！")
