# 基于LSL流的实时警觉度监测系统使用指南

## 概述

本系统通过LSL (Lab Streaming Layer) 实时接收EEG数据流，使用训练好的VigilanceNet模型预测PERCLOS值（警觉度指标），并将结果通过TCP连接发送到服务器。

## 系统架构

```
fake_eeg_LSL.py          client_alertness_result.py       test_server.py
(模拟EEG数据源)    →    (实时预测客户端)           →    (接收预测结果)
    ↓                          ↓                              ↓
发送9通道500Hz         接收→降采样→特征提取→模型预测      显示PERCLOS值
的模拟EEG信号          选择6通道，降采样到300Hz
```

## 文件说明

### 1. `fake_eeg_LSL.py` - EEG数据源模拟器
- **功能**：通过LSL协议发送模拟的EEG数据流
- **参数**：
  - 通道数：9通道
  - 采样率：500 Hz
  - 数据类型：float32
  - 流名称：FakeEEG

### 2. `client_alertness_result.py` - 实时预测客户端
- **功能**：接收LSL流，实时预测PERCLOS值并发送到服务器
- **核心流程**：
  1. 从LSL流接收9通道500Hz的EEG数据
  2. 选择前6个通道（对应Fz, F3, F4, Cz, P3, P4）
  3. 降采样到300Hz（与训练数据一致）
  4. 每1秒窗口提取特征（频域+时域）
  5. 使用VigilanceNet模型预测PERCLOS值
  6. 通过TCP发送预测结果到服务器

### 3. `test_server.py` - 测试服务器
- **功能**：接收并显示客户端发送的PERCLOS预测值

## 使用步骤

### 前置要求

1. **安装依赖包**：
```bash
pip install torch numpy scipy pylsl
```

2. **确保文件存在**：
- `model.pth` - 训练好的模型权重
- `model.py` - VigilanceNet模型定义
- `dataset.py` - 包含 `extract_comprehensive_features` 函数

### 运行步骤

#### 步骤1：启动测试服务器（终端1）
```bash
python test_server.py
```

预期输出：
```
============================================================
[服务器] 测试服务器已启动
[服务器] 监听地址: 127.0.0.1:8888
[服务器] 等待客户端连接...
============================================================
```

#### 步骤2：启动EEG数据流模拟器（终端2）
```bash
python fake_eeg_LSL.py
```

预期输出：
```
============================================================
Fake EEG LSL Stream Started
============================================================
Stream Name: FakeEEG
Type: EEG
Channels: 9
Sampling Rate: 500 Hz
正在发送模拟EEG数据...
============================================================
已发送 2500 个样本 (5.0 秒)
已发送 5000 个样本 (10.0 秒)
...
```

#### 步骤3：启动实时预测客户端（终端3）
```bash
python client_alertness_result.py
```

预期输出：
```
============================================================
初始化模型...
============================================================
[Model] 正在加载模型: ./model.pth
[Model] 模型加载成功！设备: cpu

[LSL] 正在查找EEG LSL流...
[LSL] EEG流已连接: FakeEEG
[LSL] 通道数: 9, 采样率: 500.0 Hz
============================================================
[ALERTNESS] 客户端已连接到服务器。
[ALERTNESS] 已发送身份信息，等待服务器确认...
[ALERTNESS] 注册成功: alertness client registered
[ALERTNESS] 开始接收LSL流并发送实时预测数据...
[Info] 窗口大小: 500 采样点 (1.0秒)
[Info] 使用通道索引: [0, 1, 2, 3, 4, 5] (共6个通道)
[Info] 降采样: 500 Hz -> 300 Hz
============================================================
[ALERTNESS] t=1.23s | 预测PERCLOS: 0.2845
[ALERTNESS] t=2.23s | 预测PERCLOS: 0.3012
[ALERTNESS] t=3.23s | 预测PERCLOS: 0.2756
...
```

同时，服务器端会显示：
```
[服务器] 新客户端连接: ('127.0.0.1', 54321)
[服务器] 客户端类型: alertness
[服务器] 已向 alertness 发送注册确认
[服务器] 收到 alertness 数据 #1: PERCLOS=0.2845
[服务器] 收到 alertness 数据 #2: PERCLOS=0.3012
[服务器] 收到 alertness 数据 #3: PERCLOS=0.2756
...
```

## 参数配置

在 `client_alertness_result.py` 中可以修改以下参数：

```python
# 采样率设置
FS = 500                       # LSL流采样率
TARGET_FS = 300                # 目标采样率（降采样）

# 通道选择
CHANNEL_INDICES = [0, 1, 2, 3, 4, 5]  # 选择前6个通道

# 窗口设置
WINDOW_SEC = 1.0               # 窗口时长（秒）
STEP_SIZE = int(1 * FS)        # 滑动步长（1秒）

# 服务器配置
SERVER_HOST = '127.0.0.1'      # 服务器地址
SERVER_PORT = 8888             # 服务器端口
```

## 技术细节

### 数据处理流程

1. **LSL数据接收**：
   - 从LSL流逐个采样点接收数据
   - 使用 `deque` 缓冲区存储最近的500个采样点（1秒窗口）

2. **通道选择**：
   - 从9通道中选择前6个通道
   - 对应位置：Fz, F3, F4, Cz, P3, P4

3. **降采样**：
   - 使用 `scipy.signal.resample` 从500Hz降采样到300Hz
   - 确保与训练数据的采样率一致

4. **特征提取**：
   - 频域特征：Delta, Theta, Alpha, Beta, Gamma 5个频带功率
   - 时域特征：均值、标准差、偏度、峰度等统计特征
   - 输出：(6通道, 25特征) 的特征矩阵

5. **模型预测**：
   - 输入：(1, 6, 25) 的特征张量
   - 输出：PERCLOS值（0.0-1.0）

6. **结果发送**：
   - JSON格式：`{"value": 0.2845}`
   - 通过TCP socket发送到服务器

### 滑动窗口机制

```
时间轴: ---|-------|-------|-------|-------|-------|---
窗口1:     [500点]
窗口2:             [500点]
窗口3:                     [500点]
           ↓       ↓       ↓
        预测1   预测2   预测3
```

- 窗口大小：500个采样点（1秒）
- 滑动步长：500个采样点（1秒，无重叠）
- 预测频率：每秒1次

## 与 client_cog_load.py 的对比

| 特性 | client_cog_load.py | client_alertness_result.py |
|------|-------------------|---------------------------|
| **数据源** | LSL流（8通道） | LSL流（9通道，选择6通道） |
| **采样率** | 500 Hz | 500 Hz → 降采样到300 Hz |
| **模型** | Graph_CSPNet_Basic | VigilanceNet |
| **预测目标** | 认知负荷等级（分类） | PERCLOS值（回归） |
| **输出范围** | Low/Medium/High/VeryHigh | 0.0 - 1.0 |
| **缓冲机制** | deque滑动窗口 | deque滑动窗口 |
| **预处理** | 带通滤波+陷波 | 降采样 |

## 故障排查

### 问题1：找不到LSL流
```
RuntimeError: 未找到EEG流！请先运行 fake_eeg_LSL.py
```
**解决方案**：先启动 `fake_eeg_LSL.py`，等待几秒后再启动客户端

### 问题2：pylsl导入错误
```
ModuleNotFoundError: No module named 'pylsl'
```
**解决方案**：安装pylsl库
```bash
pip install pylsl
```

### 问题3：连接服务器失败
```
[ALERTNESS] 未收到服务器响应，连接失败
```
**解决方案**：确保 `test_server.py` 已启动并监听8888端口

### 问题4：模型加载失败
```
FileNotFoundError: [Errno 2] No such file or directory: './model.pth'
```
**解决方案**：确保 `model.pth` 文件存在于当前目录

## 扩展应用

### 使用真实EEG设备

如果有真实的EEG设备（如OpenBCI、Emotiv等），只需：

1. 确保设备通过LSL协议发送数据
2. 修改 `CHANNEL_INDICES` 以匹配设备的通道映射
3. 根据设备采样率调整 `FS` 参数
4. 移除 `fake_eeg_LSL.py`，直接使用设备数据

### 修改通道选择

如果需要使用不同的通道组合：

```python
# 例如：选择通道 0, 2, 4, 6, 7, 8
CHANNEL_INDICES = [0, 2, 4, 6, 7, 8]
```

### 调整预测频率

修改滑动步长以改变预测频率：

```python
# 每0.5秒预测一次（50%重叠）
STEP_SIZE = int(0.5 * FS)

# 每2秒预测一次
STEP_SIZE = int(2 * FS)
```

## 性能指标

- **延迟**：约1秒（窗口大小）
- **吞吐量**：每秒1次预测
- **CPU使用率**：约5-10%（取决于硬件）
- **内存占用**：约200-300 MB（包括模型）

## 许可和引用

本系统基于SEED_VLA_VRW数据集开发。如果在研究中使用，请引用相关论文。

---

**最后更新**：2025-12-12
**版本**：1.0



