"""
对比预测PERCLOS值与真实标签，并绘制对比图
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import mne
import os
from model import VigilanceNet
from dataset import extract_comprehensive_features

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# =================================
# 参数设置
# =================================
N_CHANNEL = 6
WINDOW_SEC = 1.0
MODEL_PATH = "./model.pth"
EEG_FOLDER = "./data/SEED_VLA_VRW/lab/EEG"
PERCLOS_FOLDER = "./data/SEED_VLA_VRW/lab/perclos"
CHANNELS = ['EEG Fz - Pz', 'EEG F3 - Pz', 'EEG F4 - Pz', 
            'EEG Cz - Pz', 'EEG P3 - Pz', 'EEG P4 - Pz']
SUBJECT_ID = "1"

# 对比的时间范围（秒）
MAX_TIME = 500  # 对比前200秒的数据


def load_model(model_path, n_channels):
    """加载模型"""
    print(f"正在加载模型: {model_path}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    model = VigilanceNet(n_channels=n_channels)
    model.load_state_dict(checkpoint['net'])
    model.eval()
    model.to(device)
    print("模型加载成功！")
    return model, device


def load_eeg_data(eeg_folder, subject_id, channels):
    """加载EEG数据"""
    edf_file = os.path.join(eeg_folder, f"{subject_id}.edf")
    print(f"正在加载EEG数据: {edf_file}")
    
    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)
    
    # 匹配通道名称
    available_channels = raw.ch_names
    matched_channels = []
    for target_ch in channels:
        for avail_ch in available_channels:
            if avail_ch.replace(' ', '').replace('-', '').upper() == target_ch.replace(' ', '').replace('-', '').upper():
                matched_channels.append(avail_ch)
                break
    
    if len(matched_channels) == 0:
        raise ValueError(f"无法找到匹配的通道！")
    
    print(f"匹配到的通道: {matched_channels}")
    raw.pick(matched_channels)
    
    sfreq = raw.info['sfreq']
    eeg_data = raw.get_data()
    
    # 丢弃前24秒
    discard_samples = int(24 * sfreq)
    eeg_data = eeg_data[:, discard_samples:]
    
    print(f"EEG数据加载成功！采样率: {sfreq} Hz, 数据形状: {eeg_data.shape}")
    return eeg_data, sfreq


def load_true_labels(perclos_folder, subject_id):
    """加载真实PERCLOS标签"""
    perclos_file = os.path.join(perclos_folder, f"{subject_id}.mat")
    print(f"正在加载真实标签: {perclos_file}")
    
    if not os.path.exists(perclos_file):
        raise FileNotFoundError(f"未找到标签文件: {perclos_file}")
    
    perclos_data = loadmat(perclos_file)
    
    # 尝试找到标签数据
    if 'perclos' in perclos_data:
        labels = perclos_data['perclos'].flatten()
    elif 'label' in perclos_data:
        labels = perclos_data['label'].flatten()
    else:
        keys = [k for k in perclos_data.keys() if not k.startswith('__')]
        labels = perclos_data[keys[0]].flatten()
    
    print(f"真实标签加载成功！标签数量: {len(labels)}")
    return labels


def predict_perclos(model, device, eeg_data, sfreq, max_windows):
    """对EEG数据进行PERCLOS预测"""
    predictions = []
    window_size = int(WINDOW_SEC * sfreq)
    total_samples = eeg_data.shape[1]
    
    print(f"开始预测，最多处理 {max_windows} 个窗口...")
    
    sample_idx = 0
    window_count = 0
    
    while sample_idx + window_size <= total_samples and window_count < max_windows:
        # 提取窗口
        eeg_window = eeg_data[:, sample_idx:sample_idx + window_size]
        
        # 提取特征
        features = extract_comprehensive_features(eeg_window, sfreq, target_length=25)
        
        # 模型预测
        data = torch.from_numpy(features).float().unsqueeze(0).to(device)
        with torch.no_grad():
            predicted_perclos = model(data).item()
        
        # 限制范围
        value = max(0.0, min(1.0, predicted_perclos))
        predictions.append(value)
        
        sample_idx += window_size
        window_count += 1
        
        if (window_count % 50) == 0:
            print(f"已预测 {window_count} 个窗口...")
    
    print(f"预测完成！共预测 {len(predictions)} 个窗口")
    return np.array(predictions)


def plot_comparison(predictions, true_labels, subject_id, save_path="comparison_plot.png"):
    """绘制预测值与真实值的对比图"""
    # 确保两者长度一致
    min_length = min(len(predictions), len(true_labels))
    predictions = predictions[:min_length]
    true_labels = true_labels[:min_length]
    
    # 计算评估指标
    rmse = np.sqrt(np.mean((predictions - true_labels) ** 2))
    mae = np.mean(np.abs(predictions - true_labels))
    corr = np.corrcoef(predictions, true_labels)[0, 1]
    
    # 创建图表
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    time_points = np.arange(1, min_length + 1)
    
    # 子图1: 预测值与真实值对比
    axes[0].plot(time_points, true_labels, 'b-', label='真实值 (True Labels)', linewidth=1.5, alpha=0.7)
    axes[0].plot(time_points, predictions, 'r-', label='预测值 (Predictions)', linewidth=1.5, alpha=0.7)
    axes[0].set_xlabel('时间 (秒)', fontsize=12)
    axes[0].set_ylabel('PERCLOS值', fontsize=12)
    axes[0].set_title(f'受试者 {subject_id} - PERCLOS预测值与真实值对比', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # 添加评估指标文本
    metrics_text = f'RMSE: {rmse:.4f}\nMAE: {mae:.4f}\nCorr: {corr:.4f}'
    axes[0].text(0.02, 0.98, metrics_text, transform=axes[0].transAxes,
                fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 子图2: 预测误差
    errors = predictions - true_labels
    axes[1].plot(time_points, errors, 'g-', linewidth=1, alpha=0.7)
    axes[1].axhline(y=0, color='k', linestyle='--', linewidth=1)
    axes[1].fill_between(time_points, errors, 0, alpha=0.3, color='green')
    axes[1].set_xlabel('时间 (秒)', fontsize=12)
    axes[1].set_ylabel('预测误差', fontsize=12)
    axes[1].set_title('预测误差 (预测值 - 真实值)', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # 子图3: 散点图（预测值 vs 真实值）
    axes[2].scatter(true_labels, predictions, alpha=0.5, s=20, c=time_points, cmap='viridis')
    axes[2].plot([0, 1], [0, 1], 'r--', linewidth=2, label='理想预测线')
    axes[2].set_xlabel('真实PERCLOS值', fontsize=12)
    axes[2].set_ylabel('预测PERCLOS值', fontsize=12)
    axes[2].set_title('预测值 vs 真实值散点图', fontsize=13, fontweight='bold')
    axes[2].legend(loc='upper left', fontsize=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim([0, 1])
    axes[2].set_ylim([0, 1])
    axes[2].set_aspect('equal')
    
    # 添加颜色条
    cbar = plt.colorbar(axes[2].collections[0], ax=axes[2], label='时间 (秒)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n对比图已保存至: {save_path}")
    plt.show()
    
    # 打印详细评估指标
    print("\n" + "="*60)
    print("评估指标")
    print("="*60)
    print(f"RMSE (均方根误差):        {rmse:.4f}")
    print(f"MAE (平均绝对误差):       {mae:.4f}")
    print(f"相关系数 (Correlation):   {corr:.4f}")
    print(f"最大正误差:               {errors.max():.4f}")
    print(f"最大负误差:               {errors.min():.4f}")
    print(f"误差标准差:               {errors.std():.4f}")
    print("="*60)


def main():
    print("="*60)
    print("PERCLOS预测值与真实值对比分析")
    print("="*60)
    
    # 1. 加载模型
    model, device = load_model(MODEL_PATH, N_CHANNEL)
    
    # 2. 加载EEG数据
    eeg_data, sfreq = load_eeg_data(EEG_FOLDER, SUBJECT_ID, CHANNELS)
    
    # 3. 加载真实标签
    true_labels = load_true_labels(PERCLOS_FOLDER, SUBJECT_ID)
    
    # 4. 进行预测
    predictions = predict_perclos(model, device, eeg_data, sfreq, max_windows=MAX_TIME)
    
    # 5. 绘制对比图
    plot_comparison(predictions, true_labels, SUBJECT_ID)


if __name__ == '__main__':
    main()

