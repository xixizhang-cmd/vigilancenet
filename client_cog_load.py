import json
import socket
import numpy as np
import torch
import joblib
from collections import deque
from scipy.signal import butter, iirnotch, filtfilt
from pylsl import StreamInlet, resolve_streams
from pyriemann.utils.covariance import covariances
from RSTGNN import Graph_CSPNet_Basic
from adj_generate import *

# =================================
# 参数设置
# =================================
FS = 500                       # 采样率
N_CHANNEL = 8                  # EEG 通道数
WINDOW_SEC = 4                 # 窗口时长
WINDOW_SIZE = WINDOW_SEC * FS  # 窗口长度
STEP_SIZE = int(1 * FS)        # 滑动步长

# 预处理参数
HP_FREQ = 1.0                  # 高通
LP_FREQ = 40.0                 # 低通
NOTCH_FREQS = 50               # 工频陷波

# 网络参数
NODES_NUM = 15                 # 图节点数
FILTER_DIM = N_CHANNEL         # 空间滤波维度
GNN_DIM = 16                   # GNN中间层维度
CLASSES = 4                    # 类别数

# 加载参数
scaler = joblib.load('./params/scaler_8channels.pkl')    # 标准化参数
W = np.load('./params/filter_W_8channels.npy')           # 空间滤波器

level_map = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: 'VeryHigh'
}


# =================================
# TCP 服务器连接参数
# =================================
server_host = '100.79.90.98'  # 服务器地址
server_port = 8888            # 服务器端口


# =================================
# 数据预处理
# =================================
def preprocess(data_raw):
    # 带通滤波：[1Hz, 40Hz]
    bp_b, bp_a = butter(
        N=4,
        Wn=[1 / (0.5 * FS), 40 / (0.5 * FS)],
        btype='bandpass',
    )

    data = filtfilt(bp_b, bp_a, data_raw, axis=1)

    # 50Hz 陷波
    notch_b, notch_a = iirnotch(w0=NOTCH_FREQS, Q=30, fs=FS)
    data = filtfilt(notch_b, notch_a, data, axis=1)

    return data


# =================================
# 提取协方差特征
# =================================
def feature_extract(data_raw):
    """
    输入: (n_channels, n_samples)
    输出: shape = (n_windows, filter_dim, filter_dim)
    """

    # 1) 标准化
    data_normed = scaler.transform(data_raw.reshape(1, -1)).reshape(data_raw.shape)  # (n_channels, n_samples)

    # 2) 空间滤波
    data_filtered = W.T @ data_normed        # (filter_dim, n_samples)

    # 3) 划分窗口
    winlen = 250
    step = winlen // 2
    C, T = data_filtered.shape
    n_windows = (T - winlen) // step + 1  # 窗口数量，即图节点数

    data_win = np.stack([        # (n_windows, filter_dim, winlen)
        data_filtered[:, i * step: i * step + winlen]
        for i in range(n_windows)
    ], axis=0)

    # 4) 计算协方差矩阵
    data_cov = covariances(data_win, estimator="lwf")  # (n_windows, filter_dim, filter_dim)

    return data_cov


# =================================
# 模型加载
# =================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = Graph_CSPNet_Basic(
    channel_num=NODES_NUM,
    dim_in=FILTER_DIM,
    dim_out=GNN_DIM,
    classes=CLASSES
).float().to(device)

model.load_state_dict(torch.load("./params/model_weights_8channels.pth", map_location=device))
model.eval()

print("[Model] Loaded and ready.")


# =================================
# LSL 读取 EEG 数据
# =================================
print("Looking for EEG LSL stream...")
streams = [s for s in resolve_streams() if s.type() == 'EEG']
if not streams:
    raise RuntimeError("No EEG stream found")
else:
    inlet = StreamInlet(streams[0])
    print("[LSL] EEG stream connected.")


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
# 主程序：连接到服务器并持续发送模型结果
# =================================
def client_program(client_type, host, port):
    # 连接到服务器
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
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

        print(f"[{client_type.upper()}] 开始发送数据...")
        message_count = 0

        # 3. 注册成功，开始循环处理EEG数据并发送结果
        while True:
            # 从LSL读取EEG数据
            sample, ts = inlet.pull_sample()
            sample = sample[:N_CHANNEL]     # 念通8通道脑电设备实时获取的脑电数据（LSL流）有9个通道，最后一个通道全0所以需要删掉

            buffer.append(sample)
            timestamps.append(ts)
            sample_count += 1

            # 每当缓存满一个窗口并达到滑动步长，就进行一次预测
            if len(buffer) == WINDOW_SIZE and (sample_count % STEP_SIZE == 0):
                # 预处理并调整输入数据形状
                data_raw = np.array(buffer).T
                data_filtered = preprocess(data_raw)
                data_cov = feature_extract(data_filtered)  # (n_windows, C, C)
                data = torch.from_numpy(data_cov).float().unsqueeze(0).to(device)

                # 计算邻接矩阵
                dist = riemann_distance_matrix(data)
                sim = distance2similarity(dist)
                _, P = knn_graph(sim, k=4)
                P = P.to(device)

                # 推理
                with torch.no_grad():
                    pred, _, _ = model(data, P)
                    label = int(torch.argmax(pred, dim=1).item())
                    confidence = float(torch.max(torch.softmax(pred, dim=1)).item())

                # 映射标签
                mapped_value = level_map.get(label)

                # 打印推理结果
                print(f"[EEG] t={timestamps[-1]:.2f}s | Cognitive Load={mapped_value} (label={label}, conf={confidence:.2f})")

                # # 构建发送消息
                # message = {
                #     "value": mapped_value,
                #     "confidence": confidence,
                #     "label": label,
                #     "timestamp": timestamps[-1]
                # }
                # 构建发送消息

                message = {
                    "value": mapped_value
                }

                # 发送到服务器
                send_message(client_socket, message)
                message_count += 1

    except KeyboardInterrupt:
        print(f"[{client_type.upper()}] 用户中断")
    except Exception as e:
        print(f"[{client_type.upper()}] 客户端异常: {e}")
    finally:
        client_socket.close()
        print(f"[{client_type.upper()}] 连接已关闭，总共发送了 {message_count} 条消息")


# =================================
# 程序入口
# =================================
if __name__ == '__main__':
    client_type = "cog_load"
    host = server_host
    port = server_port

    client_program(client_type, host, port)