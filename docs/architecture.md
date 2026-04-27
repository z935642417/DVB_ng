# DVB-ng 架构说明

本文档详细描述 DVB-ng 的架构设计和信号处理流水线。

## 信号处理流水线

DVB-S2 接收机将 IQ 采样数据逐步处理为解码后的基带帧：

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   IQ Input  │───>│     DDC     │───>│    RRC      │───>│   Timing    │
│   (File)    │    │  (IF->BB)   │    │   Filter    │    │  Recovery   │
└─────────────┘    └─────────────┘    └─────────────┘    └──────┬──────┘
                                                                 │
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐       │
    │   BBFrame   │<───│    BCH      │<───│    LDPC     │<──────┘
    │   Output    │    │   Decoder   │    │   Decoder   │
    └─────────────┘    └─────────────┘    └──────┬──────┘
                                                 │
    ┌─────────────┐    ┌─────────────┐    ┌─────┴─────┐
    │  Deinter-   │<───│   Soft      │<───│  Carrier  │
    │   leaver    │    │  Demapper   │    │ Recovery  │
    └─────────────┘    └─────────────┘    └───────────┘
```

## 各模块职责

### 1. IO 模块 (`dvb_ng/io/`)

**职责**: 原始数据文件读取

**主要类**:
- `IQReader`: 读取 16-bit 交错 IQ 数据或 16-bit 实数 IF 信号

**接口**:
```python
reader = IQReader()
iq_data = reader.read_int16_iq("signal.iq")  # 返回 complex64 数组
```

### 2. DSP 模块 (`dvb_ng/dsp/`)

#### 2.1 数字下变频 (`ddc.py`)

**职责**: 将 IF 信号转换为复基带，支持重采样

**主要功能**:
- Hilbert 变换创建解析信号
- 频率搬移（混频）
- 低通滤波
- 采样率转换

**接口**:
```python
ddc = DigitalDownConverter(sample_rate=4e6)
baseband = ddc.process_if_signal(if_signal, if_frequency=1e6)
```

#### 2.2 RRC 滤波器 (`rrc_filter.py`)

**职责**: 脉冲成形和匹配滤波

**主要功能**:
- 设计根升余弦滤波器
- 脉冲成形（插值 + 滤波）
- 匹配滤波（相关接收）

**接口**:
```python
rrc = RRCFilter(sample_rate=4e6, symbol_rate=1e6, rolloff=0.20)
filtered = rrc.matched_filter(signal)
```

#### 2.3 定时恢复 (`timing_recovery.py`)

**职责**: 符号定时同步

**算法**: Gardner 算法（二阶 PLL）

**接口**:
```python
tr = GardnerTimingRecovery(sps=4)  # 4 samples per symbol
symbols = tr.process_block(samples)  # 返回符号速率采样
```

#### 2.4 载波恢复 (`carrier_recovery.py`)

**职责**: 载波频率和相位同步

**算法**: Costas 环（判决导向相位检测）

**接口**:
```python
costas = CostasLoop(modulation=ModulationType.QPSK)
corrected = costas.process_block(symbols)
```

### 3. 解映射模块 (`dvb_ng/demapping/`)

**职责**: 复数符号转换为比特或 LLR

**支持**:
- 硬判决：最近星座点判决
- 软判决：Max-Log 近似 LLR 计算

**接口**:
```python
demapper = Demapper(modulation=ModulationType.QPSK)
bits = demapper.demap_hard(symbols)      # 硬判决
llrs = demapper.demap_soft(symbols, sigma2)  # 软判决
```

### 4. FEC 模块 (`dvb_ng/fec/`)

#### 4.1 LDPC 编解码器 (`ldpc_decoder.py`)

**职责**: 低密度奇偶校验编解码

**算法**: Min-Sum 消息传递

**特性**:
- 准循环矩阵结构（DVB-S2 标准）
- 早停机制（验证码字即退出）
- 短帧（16200 bits）和 Normal 帧（64800 bits）

**接口**:
```python
params = LDPCCodeParameters(frame_type=FrameType.SHORT, code_rate=CodeRate.R_1_2)
decoder = LDPCDecoder(params)
result = decoder.decode(llrs)
```

#### 4.2 比特解交织器 (`bit_deinterleaver.py`)

**职责**: 逆转发送端的比特交织

**接口**:
```python
deinterleaver = BitDeinterleaver(modulation=ModulationType.PSK_8)
unscrambled = deinterleaver.deinterleave(bits)
```

#### 4.3 BCH 编解码器 (`bch.py`)

**职责**: BCH 外码处理（当前为直通模式）

### 5. 帧处理模块 (`dvb_ng/framing/`)

**职责**: BBFrame 组装和解析

**结构**:
- BBHeader (80 bits): 模式、长度、同步信息
- Data Field: 用户数据
- Padding: 可选填充

**接口**:
```python
assembler = BBFrameAssembler(frame_type=FrameType.NORMAL)
bbframe = assembler.assemble(data_bytes)
```

### 6. 标准实现 (`dvb_ng/standards/`)

#### DVB-S2 接收机 (`dvbs2/receiver.py`)

**职责**: 整合所有模块的完整接收流水线

**功能**:
- 配置管理
- 流水线编排
- 状态监控
- SNR 估计

**接口**:
```python
config = DVBS2Config(...)
receiver = DVB_S2_Receiver(config)
result = receiver.process(iq_data)
```

### 7. CLI 模块 (`dvb_ng/cli/`)

**职责**: 命令行接口

**命令**: `dvbs2-receive`

**参数**:
- `--input`: 输入 IQ 文件
- `--output`: 输出文件
- `--modulation`: QPSK/8PSK/16APSK/32APSK
- `--code-rate`: 1/4 ... 9/10
- `--frame-type`: NORMAL/SHORT
- `--if-freq`: IF 中心频率
- `--verbose`: 详细输出

## 数据流说明

### 数据类型定义

```python
# dvb_ng/core/types.py
IQSample = NewType("IQSample", np.ndarray)    # complex64, shape (N,)
Symbol = NewType("Symbol", np.ndarray)        # complex64, shape (M,)
BitLLR = NewType("BitLLR", np.ndarray)        # float32, shape (M*bits_per_symbol,)
```

### 采样率变化

| 阶段 | 采样率 | 说明 |
|------|--------|------|
| IQ Input | Fs | 原始采样率（如 4 MHz） |
| DDC Output | Fs | 基带信号，相同采样率 |
| RRC Output | Fs | 滤波后，相同采样率 |
| Timing Recovery | Fs/sps | 符号速率（如 1 MHz） |
| 后续处理 | Fs/sps | 保持符号速率 |

### 数据结构变化

```
IQ samples (complex64, N samples)
    ↓
Baseband (complex64, N samples)
    ↓
Filtered (complex64, N samples)
    ↓
Symbols (complex64, N/sps symbols)
    ↓
LLRs (float32, N/sps * bits_per_symbol)
    ↓
Bits (uint8, N/sps * bits_per_symbol)
    ↓
BBFrame (bytes)
```

## 配置系统

### DVBS2Config

配置对象贯穿整个流水线：

```python
@dataclass
class DVBS2Config:
    modulation: ModulationType     # 调制方式
    code_rate: CodeRate            # 码率
    rolloff: RollOff               # 滚降因子
    frame_type: FrameType          # 帧类型
    symbol_rate: float             # 符号率
    sample_rate: float             # 采样率
    frequency: float = 0.0         # IF 频率
    pilot_blocks: bool = True      # 导频块
```

### 配置验证

配置自动验证：
- MODCOD 组合有效性
- 采样率 >= 2×符号率（奈奎斯特）
- 正采样率

## 错误处理

各模块定义特定异常：

```python
class ConfigValidationError(ValueError): ...
class ReceiverError(ValueError): ...
class DemapperError(ValueError): ...
class InvalidDataError(ValueError): ...
```

## 性能考虑

### 当前优化

- LDPC 解码器使用向量化 NumPy 操作
- 矩阵预计算和缓存
- 稀疏矩阵表示

### 待优化项

- LDPC 编码器：利用准循环结构避免完整矩阵存储
- LDPC 解码器：进一步优化向量化程度
- 流水线：批处理减少 Python 开销
