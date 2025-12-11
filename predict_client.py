"""
VigilanceNet 实时预测客户端
整合了PERCLOS预测和TCP通信功能
"""
import json
import socket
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

# =================================
# 参数设置
# =================================
USEFUL_CHANNELS = 6  # 只使用前8个通道
TARGET_SAMPLE_RATE = 200  # 目标采样率
BUFFER_DURATION = 4  # 缓冲区时长(秒)
BUFFER_SIZE = int(TARGET_SAMPLE_RATE * BUFFER_DURATION)  # 200Hz * 4s = 800样本

# TCP服务器参数（如果不需要TCP功能，设置为None）
USE_TCP = True  # 是否启用TCP通信
SERVER_HOST = '127.0.0.1'  # 修改为您的服务器地址
SERVER_PORT = 8888         # 修改为您的服务器端口


def load_model(model_path=config.args.finish_weights_path, n_channels=8):
    """加载预训练的PyTorch模型"""
    try:
        print("开始加载模型...")
        model = VigilanceNet(n_channels=n_channels)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {device}")

        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['net'])
        model.to(device)
        model.eval()

        print(f"模型加载完成，参数数量: {sum(p.numel() for p in model.parameters())}")
        return model, device

    except Exception as e:
        print(f"模型加载出错: {str(e)}")
        raise


def extract_de_features(data, sfreq=TARGET_SAMPLE_RATE):
    """特征提取（8通道差分熵）"""
    n_channels = data.shape[0]
    bands = np.arange(1, 50, 2)  # 1-49Hz，步长2Hz
    features = np.zeros((n_channels, len(bands)))

    for i, (low, high) in enumerate(zip(bands, bands + 2)):
        b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
        for ch in range(n_channels):
            filtered = filtfilt(b, a, data[ch])
            features[ch, i] = 0.5 * np.log(2 * np.pi * np.e * np.var(filtered))

    return features


def perclos_to_level(perclos):
    """将PERCLOS连续值转换为警觉度等级"""
    if perclos < 0.2:
        return "HighAlert", "高度警觉"
    elif perclos < 0.4:
        return "Normal", "正常警觉"
    elif perclos < 0.6:
        return "MildFatigue", "轻度疲劳"
    elif perclos < 0.8:
        return "ModerateFatigue", "中度疲劳"
    else:
        return "SevereFatigue", "重度疲劳"


# =================================
# TCP 通信函数
# =================================
def send_message(sock, message_dict):
    """将字典编码为JSON，加上换行符后发送"""
    try:
        message_bytes = (json.dumps(message_dict, ensure_ascii=False) + '\n').encode('utf-8')
        sock.sendall(message_bytes)
        return True
    except Exception as e:
        print(f"发送消息失败: {e}")
        return False


def receive_message(sock):
    """从socket接收一行JSON消息"""
    try:
        data = sock.recv(1024).decode('utf-8')
        if data:
            return json.loads(data.strip())
    except Exception as e:
        print(f"接收消息失败: {e}")
    return None


def connect_to_server(host, port, client_type="vigilance"):
    """连接到服务器并注册"""
    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((host, port))
        print(f"[TCP] 已连接到服务器 {host}:{port}")

        # 发送身份识别信息
        identity = {"type": client_type}
        send_message(client_socket, identity)
        print(f"[TCP] 已发送身份信息，等待服务器确认...")

        # 等待注册结果
        response = receive_message(client_socket)
        if response and response.get('status') == 'success':
            print(f"[TCP] 注册成功: {response.get('message')}")
            return client_socket
        else:
            print(f"[TCP] 注册失败: {response.get('message') if response else '无响应'}")
            client_socket.close()
            return None

    except Exception as e:
        print(f"[TCP] 连接失败: {e}")
        return None


# =================================
# 主程序
# =================================
def main():
    # 1. 加载模型
    model, device = load_model()

    # 2. 连接EEG流
    print("搜索LSL流...")
    streams = [s for s in resolve_streams() if s.type() == 'EEG']
    if not streams:
        raise RuntimeError("未找到EEG流")

    inlet = StreamInlet(streams[0])
    print(f"已连接: {streams[0].name()} (通道数: {inlet.info().channel_count()}, 采样率: {inlet.info().nominal_srate()}Hz)")

    # 3. 连接TCP服务器（可选）
    client_socket = None
    if USE_TCP:
        client_socket = connect_to_server(SERVER_HOST, SERVER_PORT)
        if not client_socket:
            print("[警告] TCP连接失败，将仅在本地显示结果")

    # 4. 初始化缓冲区
    buffer = deque(maxlen=BUFFER_SIZE)
    last_process_time = time.time()
    prediction_count = 0
    print(f"缓冲区就绪 (目标: {BUFFER_SIZE}样本 @ {TARGET_SAMPLE_RATE}Hz)")
    print("=" * 60)

    try:
        while True:
            # 获取数据（非阻塞）
            sample, timestamp = inlet.pull_sample(timeout=0.1)
            if sample is None:
                # 检查是否到4秒周期
                if time.time() - last_process_time >= 4.0:
                    if len(buffer) > 0:  # 如果有数据就处理
                        # 数据处理
                        data = np.array(buffer).T
                        features = extract_de_features(data)
                        features = np.ascontiguousarray(features, dtype=np.float32)
                        input_tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)
                        
                        # 模型预测
                        with torch.no_grad():
                            pred = model(input_tensor).item()
                        
                        # 结果解析
                        level_en, level_cn = perclos_to_level(pred)
                        prediction_count += 1
                        
                        # 本地打印
                        print(f"[{prediction_count}] {time.strftime('%H:%M:%S')} | PERCLOS: {pred:.4f} | 状态: {level_cn}")
                        
                        # 发送到服务器
                        if client_socket:
                            message = {
                                "type": "vigilance",
                                "perclos": round(pred, 4),
                                "level": level_en,
                                "level_cn": level_cn,
                                "timestamp": time.time(),
                                "count": prediction_count
                            }
                            if not send_message(client_socket, message):
                                print("[警告] 发送失败，TCP连接可能已断开")
                        
                        last_process_time = time.time()
                        buffer.clear()
                continue

            # 只保留前8通道
            buffer.append(sample[:USEFUL_CHANNELS])

            # 严格4秒定时处理
            if time.time() - last_process_time >= 4.0:
                if len(buffer) >= BUFFER_SIZE:
                    # 数据处理
                    data = np.array(buffer).T
                    features = extract_de_features(data)
                    features = np.ascontiguousarray(features, dtype=np.float32)
                    input_tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)
                    
                    # 模型预测
                    with torch.no_grad():
                        pred = model(input_tensor).item()
                    
                    # 结果解析
                    level_en, level_cn = perclos_to_level(pred)
                    prediction_count += 1
                    
                    # 本地打印
                    print(f"[{prediction_count}] {time.strftime('%H:%M:%S')} | PERCLOS: {pred:.4f} | 状态: {level_cn}")
                    
                    # 发送到服务器
                    if client_socket:
                        message = {
                            "type": "vigilance",
                            "perclos": round(pred, 4),
                            "level": level_en,
                            "level_cn": level_cn,
                            "timestamp": time.time(),
                            "count": prediction_count
                        }
                        if not send_message(client_socket, message):
                            print("[警告] 发送失败，TCP连接可能已断开")
                    
                    last_process_time = time.time()
                    buffer.clear()

    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("用户中断，正在退出...")
    except Exception as e:
        print(f"\n程序异常: {e}")
    finally:
        if client_socket:
            client_socket.close()
            print(f"TCP连接已关闭，总共发送了 {prediction_count} 条预测结果")
        print("程序已停止")


if __name__ == "__main__":
    main()

