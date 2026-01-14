import socket
import json
import time
import torch
import numpy as np
from collections import deque
from scipy.signal import resample
from pylsl import StreamInlet, resolve_streams
from model import VigilanceNet
from dataset import extract_comprehensive_features

# =================================
# 参数设置
# =================================
FS = 500                       # LSL流采样率
TARGET_FS = 300                # 目标采样率（降采样到300Hz，与训练数据一致）
N_CHANNEL_LSL = 9              # LSL流通道数
CHANNEL_INDICES = [0, 1, 2, 3, 4, 5]  # 选择前6个通道（对应Fz, F3, F4, Cz, P3, P4）
N_CHANNEL = len(CHANNEL_INDICES)      # 实际使用的通道数

WINDOW_SEC = 1.0               # 窗口时长（秒）
WINDOW_SIZE = int(WINDOW_SEC * FS)    # 窗口长度（原始采样率）
TARGET_WINDOW_SIZE = int(WINDOW_SEC * TARGET_FS)  # 降采样后的窗口长度
STEP_SIZE = int(1 * FS)        # 滑动步长（1秒）

# 模型参数
MODEL_PATH = "./model.pth"     # 模型权重路径

# TCP 服务器连接参数
SERVER_HOST = '127.0.0.1'      # 服务器地址
SERVER_PORT = 8888             # 服务器端口


# =================================
# 网络通信函数
# =================================
def send_message(sock, message_dict):
    """将字典编码为JSON，加上换行符后发送。"""
    message_bytes = (json.dumps(message_dict, ensure_ascii=False) + '\n').encode('utf-8')
    sock.sendall(message_bytes)


def receive_message(sock):
    """从socket接收一行JSON消息"""
    try:
        data = sock.recv(1024).decode('utf-8')
        if data:
            return json.loads(data.strip())
    except Exception as e:
        print(f"接收消息失败: {e}")
    return None


# =================================
# 模型加载
# =================================
def load_model(model_path, n_channels):
    """
    加载训练好的VigilanceNet模型
    :param model_path: 模型权重文件路径
    :param n_channels: EEG通道数
    :return: 加载好的模型和设备
    """
    print(f"[Model] 正在加载模型: {model_path}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(model_path, map_location=device)
    model = VigilanceNet(n_channels=n_channels)
    model.load_state_dict(checkpoint['net'])
    model.eval()
    model.to(device)
    
    print(f"[Model] 模型加载成功！设备: {device}")
    return model, device


# =================================
# 数据降采样
# =================================
def downsample_data(data, original_fs, target_fs):
    """
    对EEG数据进行降采样
    :param data: 原始数据 (n_channels, n_samples)
    :param original_fs: 原始采样率
    :param target_fs: 目标采样率
    :return: 降采样后的数据
    """
    if original_fs == target_fs:
        return data
    
    n_channels, n_samples = data.shape
    target_samples = int(n_samples * target_fs / original_fs)
    
    # 对每个通道进行降采样
    downsampled_data = np.zeros((n_channels, target_samples))
    for ch in range(n_channels):
        downsampled_data[ch, :] = resample(data[ch, :], target_samples)
    
    return downsampled_data


# =================================
# 主程序：连接到服务器并持续发送模型预测结果
# =================================
def client_program(client_type, host, port):
    # 连接到服务器
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        # =================================
        # 初始化：加载模型
        # =================================
        print("=" * 60)
        print("初始化模型...")
        print("=" * 60)
        
        model, device = load_model(MODEL_PATH, N_CHANNEL)
        
        # =================================
        # 连接LSL流
        # =================================
        print("\n[LSL] 正在查找EEG LSL流...")
        streams = [s for s in resolve_streams() if s.type() == 'EEG']
        if not streams:
            raise RuntimeError("未找到EEG流！请先运行 fake_eeg_LSL.py")
        else:
            inlet = StreamInlet(streams[0])
            print(f"[LSL] EEG流已连接: {streams[0].name()}")
            print(f"[LSL] 通道数: {streams[0].channel_count()}, 采样率: {streams[0].nominal_srate()} Hz")
        
        print("=" * 60)
        
        # 连接服务器
        client_socket.connect((host, port))
        print(f"[{client_type.upper()}] 客户端已连接到服务器。")

        # 1. 发送身份识别信息
        identity = {"type": client_type}
        send_message(client_socket, identity)
        print(f"[{client_type.upper()}] 已发送身份信息，等待服务器确认...")

        # 2. 等待注册结果
        registration_response = receive_message(client_socket)
        if not registration_response:
            print(f"[{client_type.upper()}] 未收到服务器响应，连接失败")
            return

        if registration_response.get('status') == 'success':
            print(f"[{client_type.upper()}] 注册成功: {registration_response.get('message')}")
        else:
            print(f"[{client_type.upper()}] 注册失败: {registration_response.get('message')}")
            return  # 注册失败，退出

        # =================================
        # EEG 数据处理缓冲区
        # =================================
        buffer = deque(maxlen=WINDOW_SIZE)
        timestamps = deque(maxlen=WINDOW_SIZE)
        sample_count = 0
        
        print(f"[{client_type.upper()}] 开始接收LSL流并发送实时预测数据...")
        print(f"[Info] 窗口大小: {WINDOW_SIZE} 采样点 ({WINDOW_SEC}秒)")
        print(f"[Info] 使用通道索引: {CHANNEL_INDICES} (共{N_CHANNEL}个通道)")
        print(f"[Info] 降采样: {FS} Hz -> {TARGET_FS} Hz")
        print("=" * 60)
        message_count = 0

        # 3. 注册成功，开始循环处理EEG数据并发送结果
        while True:
            # 从LSL读取EEG数据
            sample, ts = inlet.pull_sample()
            
            # 选择指定的通道（前6个通道）
            sample_selected = [sample[i] for i in CHANNEL_INDICES]
            
            buffer.append(sample_selected)
            timestamps.append(ts)
            sample_count += 1
            
            # 每当缓存满一个窗口并达到滑动步长，就进行一次预测
            if len(buffer) == WINDOW_SIZE and (sample_count % STEP_SIZE == 0):
                # 转换为numpy数组: (n_channels, window_size)
                data_raw = np.array(buffer).T  # Shape: (n_channels, window_size)
                
                # 降采样到目标采样率（300Hz）
                data_downsampled = downsample_data(data_raw, FS, TARGET_FS)
                
                # 提取特征（频域+时域综合特征）
                features = extract_comprehensive_features(data_downsampled, TARGET_FS, target_length=25)
                
                # 转换为模型输入格式: (1, n_channels, feature_length)
                data = torch.from_numpy(features).float().unsqueeze(0).to(device)
                
                # 模型推理：预测PERCLOS值
                with torch.no_grad():
                    predicted_perclos = model(data).item()
                
                # 限制PERCLOS值在合理范围内并保留4位小数
                value = round(max(0.0, min(1.0, predicted_perclos)), 4)
                
                # 打印推理结果
                print(f"[{client_type.upper()}] t={timestamps[-1]:.2f}s | 预测PERCLOS: {value:.4f}")
                
                # 构建发送消息
                message = {
                    "value": value
                }
                
                # 发送到服务器
                send_message(client_socket, message)
                message_count += 1

    except KeyboardInterrupt:
        print(f"\n[{client_type.upper()}] 用户中断")
    except Exception as e:
        print(f"[{client_type.upper()}] 客户端异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        client_socket.close()
        print(f"[{client_type.upper()}] 连接已关闭，总共发送了 {message_count} 条消息")


# =================================
# 程序入口
# =================================
if __name__ == '__main__':
    client_type = "alertness"
    host = SERVER_HOST
    port = SERVER_PORT

    client_program(client_type, host, port)