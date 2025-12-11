import pylsl
from pylsl import StreamInlet, resolve_streams
from collections import deque
import numpy as np
import mne
from scipy.signal import butter, filtfilt
import time
import torch
import config
from model import VigilanceNet

# 常量定义
USEFUL_CHANNELS = 6  # 只使用前8个通道
TARGET_SAMPLE_RATE = 200  # 目标采样率
BUFFER_DURATION = 4  # 缓冲区时长(秒)
BUFFER_SIZE = int(TARGET_SAMPLE_RATE * BUFFER_DURATION)  # 200Hz * 4s = 800样本


def debug_print(data, stage_name, max_display=5):
    """调试信息输出"""
    print(f"\n=== {stage_name} ===")
    if isinstance(data, np.ndarray):
        print(f"形状: {data.shape}")
        print("前{}个样本:".format(max_display))
        print(data[:, :max_display] if data.ndim == 2 else data[:max_display])


def load_model(model_path=config.args.finish_weights_path, n_channels=8):
    """加载预训练的PyTorch模型"""
    try:
        debug_print(None, "开始加载模型")
        model = VigilanceNet(n_channels=n_channels)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        debug_print(None, f"使用设备: {device}")

        checkpoint = torch.load(model_path, map_location=device)
        debug_print(None, f"加载检查点成功，包含键: {checkpoint.keys()}")

        model.load_state_dict(checkpoint['net'])
        model.to(device)
        model.eval()

        debug_print(None, f"模型加载完成，参数数量: {sum(p.numel() for p in model.parameters())}")
        return model, device

    except Exception as e:
        debug_print(None, f"模型加载出错: {str(e)}")
        raise


# def preprocess(data, original_sfreq=500, target_sfreq=200):
#     """
#     纯降采样预处理函数
#     输入: data形状为(channels, 500Hz*4s=2000点)
#     输出: 形状为(8, 200Hz*4s=800点)的降采样数据
#     """
#     # 1. 输入验证
#     print(data.shape)
#     expected_input_points = original_sfreq * 4
#     assert data.shape[1] == expected_input_points, \
#         f"需要{expected_input_points}个采样点(500Hz×4s)，当前得到{data.shape[1]}点"
#
#     # 2. 取前8通道
#     data = data[:8] if data.shape[0] > 8 else data
#
#     # 3. 创建原始数据对象
#     info = mne.create_info(
#         ch_names=[f'ch{i}' for i in range(data.shape[0])],
#         sfreq=original_sfreq,
#         ch_types='eeg'
#     )
#     raw = mne.io.RawArray(data, info)
#
#     # 4. 关键步骤：仅执行降采样
#     raw.resample(
#         target_sfreq,
#         npad='auto',  # 自动处理边界
#         verbose=False  # 关闭提示信息
#     )
#
#     # 5. 获取数据并验证长度
#     processed_data = raw.get_data()
#     assert processed_data.shape == (8, 800), \
#         f"输出形状应为(8,800)，实际得到{processed_data.shape}"
#
#     return processed_data


def extract_de_features(data, sfreq=TARGET_SAMPLE_RATE):
    """特征提取（8通道）"""
    n_channels = data.shape[0]
    bands = np.arange(1, 50, 2)  # 1-49Hz，步长2Hz
    features = np.zeros((n_channels, len(bands)))

    for i, (low, high) in enumerate(zip(bands, bands + 2)):
        b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
        for ch in range(n_channels):
            filtered = filtfilt(b, a, data[ch])
            features[ch, i] = 0.5 * np.log(2 * np.pi * np.e * np.var(filtered))

    # debug_print(features, "特征矩阵")
    return features


if __name__ == "__main__":
    # 加载模型
    model, device = load_model(n_channels=6)  # 改为6通道

    # 连接EEG流
    print("搜索LSL流...")
    streams = [s for s in resolve_streams() if s.type() == 'EEG']
    if not streams:
        raise RuntimeError("未找到EEG流")

    inlet = StreamInlet(streams[0])
    print(f"已连接: {streams[0].name()} (通道数: {inlet.info().channel_count()}, 采样率: {inlet.info().nominal_srate()}Hz)")

    # 初始化缓冲区和计时器
    buffer = deque(maxlen=BUFFER_SIZE)
    last_process_time = time.time()
    print(f"缓冲区就绪 (目标: {BUFFER_SIZE}样本 @ {TARGET_SAMPLE_RATE}Hz)")

    try:
        while True:
            # 获取数据（非阻塞）
            sample, timestamp = inlet.pull_sample(timeout=0.1)
            if sample is None:
                # 检查是否到4秒周期
                if time.time() - last_process_time >= 4.0:
                    if len(buffer) > 0:  # 如果有数据就处理
                        data = np.array(buffer).T
                        features = extract_de_features(data)
                        features = np.ascontiguousarray(features, dtype=np.float32)
                        input_tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)
                        with torch.no_grad():
                            pred = model(input_tensor).item()
                        print(f"{time.strftime('%H:%M:%S')} 警觉度: {pred:.4f}")
                        last_process_time = time.time()
                        buffer.clear()  # 清空缓冲区重新积累
                continue

            # 只保留前8通道
            buffer.append(sample[:USEFUL_CHANNELS])

            # 严格4秒定时处理
            if time.time() - last_process_time >= 4.0:
                if len(buffer) >= BUFFER_SIZE:
                    data = np.array(buffer).T
                    features = extract_de_features(data)
                    features = np.ascontiguousarray(features, dtype=np.float32)
                    input_tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred = model(input_tensor).item()
                    print(f"{time.strftime('%H:%M:%S')} 警觉度: {pred:.4f}")
                    last_process_time = time.time()
                    buffer.clear()  # 清空缓冲区重新积累

    except KeyboardInterrupt:
        print("\n停止采集")