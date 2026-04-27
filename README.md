# DVB-ng

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

DVB-ng 是一个 Python 实现的 DVB-S2 信号解调与译码库，用于将 IQ 采样数据或中频信号处理为 MPEG 传输流或二进制数据。

## 功能特性

- **完整信号处理流水线**: IQ 采样 → 数字下变频 → 匹配滤波 → 定时恢复 → 载波恢复 → 解映射 → LDPC 译码 → BBFrame 提取
- **支持的调制方式**: QPSK, 8PSK, 16APSK, 32APSK
- **支持的码率**: 1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 4/5, 5/6, 8/9, 9/10
- **帧格式**: Normal (64800 bits) 和 Short (16200 bits)
- **信号同步**: Gardner 定时恢复算法、Costas 环载波恢复
- **前向纠错**: Min-Sum LDPC 译码器，BCH 直通模式
- **CLI 工具**: 命令行接口支持批处理
- **纯 Python 实现**: 易于理解和扩展，基于 NumPy/SciPy

## 安装

### 从源码安装

```bash
git clone <repository-url>
cd DVB_ng
pip install -e ".[dev]"
```

### 依赖项

- Python >= 3.8
- NumPy >= 1.20.0
- SciPy >= 1.7.0
- Click >= 8.0.0

## 快速开始

### CLI 使用

接收 IQ 数据文件并输出解码数据：

```bash
# 基本使用（QPSK, 码率 1/2）
dvbs2-receive --input signal.iq --output output.bin

# 指定调制和码率
dvbs2-receive -i signal.iq -o output.bin -m 8PSK -r 3/4

# 处理 IF 信号（指定中频频率）
dvbs2-receive -i signal.iq -o output.bin --if-freq 1000000

# 启用详细输出
dvbs2-receive -i signal.iq -o output.bin -v
```

### Python API

```python
import numpy as np
from dvb_ng.core.types import ModulationType, CodeRate, FrameType, RollOff
from dvb_ng.core.config import DVBS2Config
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver
from dvb_ng.io.iq_reader import IQReader

# 读取 IQ 数据
reader = IQReader()
iq_data = reader.read_int16_iq("signal.iq")

# 配置接收机
config = DVBS2Config(
    modulation=ModulationType.QPSK,
    code_rate=CodeRate.R_1_2,
    rolloff=RollOff.R_0_20,
    frame_type=FrameType.NORMAL,
    symbol_rate=1e6,
    sample_rate=4e6,
)

# 创建接收机并处理信号
receiver = DVB_S2_Receiver(config)
result = receiver.process(iq_data, if_frequency=0.0)

print(f"SNR: {result['snr_db']:.1f} dB")
print(f"Symbols: {result['num_symbols']}")
```

## 项目结构

```
dvb_ng/
├── core/               # 核心类型和配置
│   ├── types.py       # 枚举类型（ModulationType, CodeRate 等）
│   └── config.py      # DVBS2Config 配置类
├── dsp/               # 数字信号处理
│   ├── ddc.py         # 数字下变频
│   ├── rrc_filter.py  # 根升余弦滤波器
│   ├── timing_recovery.py   # Gardner 定时恢复
│   └── carrier_recovery.py  # Costas 环载波恢复
├── fec/               # 前向纠错
│   ├── ldpc_decoder.py      # LDPC 编解码器
│   ├── ldpc_matrix.py       # LDPC 矩阵生成
│   ├── bit_deinterleaver.py # 比特解交织
│   ├── bch.py               # BCH 编解码器
│   ├── bch_gf.py            # BCH 伽罗瓦域实现
│   ├── scrambler.py         # 加扰/解扰器
│   └── gf.py                # 伽罗瓦域运算
├── demapping/         # 解映射
│   └── demapper.py    # 硬/软判决解映射 (QPSK/8PSK/16APSK/32APSK)
├── framing/           # 帧处理
│   └── bbframe.py     # BBFrame 组装/解析
├── transport/         # 传输流处理
│   └── ts_parser.py   # MPEG-TS 包提取
├── io/                # 输入/输出
│   └── iq_reader.py   # IQ 数据文件读取
├── standards/         # 标准实现
│   └── dvbs2/
│       ├── receiver.py # DVB-S2 完整接收机
│       └── plheader.py # PLHEADER 解析
└── cli/
    └── main.py        # 命令行接口
```

## 支持的调制方式和码率

### QPSK 支持码率
1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 4/5, 5/6, 8/9

### 8PSK 支持码率
3/5, 2/3, 3/4, 5/6, 8/9

### 16APSK 支持码率
2/3, 3/4, 4/5, 5/6, 8/9, 9/10

### 32APSK 支持码率
3/4, 4/5, 5/6, 8/9, 9/10

## 实现状态

### 已完成功能 ✓

- **调制解调**: QPSK, 8PSK, 16APSK, 32APSK 硬/软判决解映射
- **前向纠错**: LDPC 译码器（Min-Sum 算法）
- **帧处理**: BBFrame 组装/解析
- **信号同步**: Gardner 定时恢复、Costas 环载波恢复
- **传输流**: MPEG-TS 包提取（188字节）
- **伽罗瓦域**: BCH 的完整伽罗瓦域实现

### 已知限制

- **BCH 译码器**: 当前为直通模式，纠错功能需进一步集成
- **帧同步**: PLSC/SOF 检测未实现，需要外部提供帧边界
- **NORMAL 帧 LDPC 编码**: 大矩阵操作较慢，建议使用 SHORT 帧进行测试
- **导频块处理**: 导频辅助同步暂未实现

## 开发指南

### 运行测试

```bash
# 运行所有测试
pytest tests/

# 运行单元测试
pytest tests/unit/

# 运行特定模块测试
pytest tests/unit/test_demapper.py        # 解映射测试
pytest tests/unit/test_demapper_apsk.py   # APSK 测试 (52 tests)
pytest tests/unit/test_ts_parser.py       # TS 解析器测试 (23 tests)
pytest tests/unit/test_bbframe.py         # BBFrame 测试

# 运行集成测试
pytest tests/integration/

# 带覆盖率报告
pytest --cov=dvb_ng tests/
```

**当前测试状态**: 106+ 单元测试通过

### 代码风格

项目使用 Black 格式化代码：

```bash
black dvb_ng/ tests/
```

### 添加新功能

1. 使用 TDD 流程：先写测试，再写实现
2. 保持模块文档完整（模块、类、函数级 docstring）
3. 更新架构文档说明数据流变化

## 架构说明

详见 [docs/architecture.md](docs/architecture.md) 了解详细架构设计和信号处理流程。

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

## 致谢

- DVB-S2 标准: ETSI EN 302 307
- 信号处理算法参考: "Digital Communications" by John G. Proakis
