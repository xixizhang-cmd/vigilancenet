"""
数据集分析脚本
用于查看.mat文件的结构和内容
"""
import numpy as np
from scipy.io import loadmat

# 加载数据集
data_path = './data/v5.mat'
print(f"正在加载数据集: {data_path}")
print("=" * 60)

# 读取mat文件
mat_data = loadmat(data_path)

# 显示所有键
print("\n数据集包含的键:")
for key in mat_data.keys():
    if not key.startswith('__'):  # 过滤掉元数据键
        print(f"  - {key}")

# 分析EEG数据
if 'eeg' in mat_data:
    eeg_data = mat_data['eeg']
    print(f"\n脑电数据 (eeg):")
    print(f"  数据类型: {eeg_data.dtype}")
    print(f"  数据形状: {eeg_data.shape}")
    print(f"  说明: 样本数={eeg_data.shape[0]}, 通道数={eeg_data.shape[1]}, 特征维度={eeg_data.shape[2] if eeg_data.ndim > 2 else 'N/A'}")
    print(f"  数值范围: [{eeg_data.min():.4f}, {eeg_data.max():.4f}]")
    print(f"  平均值: {eeg_data.mean():.4f}")
    print(f"  标准差: {eeg_data.std():.4f}")
    print(f"\n  前3个样本的形状示例:")
    print(f"    样本0: {eeg_data[0].shape}")
    if eeg_data.ndim == 3:
        print(f"    前5个特征值: {eeg_data[0, 0, :5]}")

# 分析标签数据
if 'label' in mat_data:
    labels = mat_data['label']
    print(f"\n标签数据 (label):")
    print(f"  数据类型: {labels.dtype}")
    print(f"  数据形状: {labels.shape}")
    print(f"  样本数: {labels.shape[0]}")
    print(f"  数值范围: [{labels.min():.4f}, {labels.max():.4f}]")
    print(f"  平均值: {labels.mean():.4f}")
    print(f"  标准差: {labels.std():.4f}")
    print(f"\n  前10个标签值: {labels[:10].flatten()}")
    print(f"  标签说明: 通常表示 PERCLOS (眼睛闭合百分比) 或警觉度水平，范围在0-1之间")

# 检查是否有通道名称信息
channel_keys = ['channels', 'channel_names', 'ch_names', 'montage']
print(f"\n通道信息:")
found_channel_info = False
for key in channel_keys:
    if key in mat_data:
        print(f"  {key}: {mat_data[key]}")
        found_channel_info = True

if not found_channel_info:
    print("  未在数据集中找到明确的通道名称信息")
    print("  根据代码分析，使用的是 念通8通道脑电设备")
    print("  常见的8通道配置可能包括:")
    print("    - Fp1, Fp2, F3, F4, C3, C4, P3, P4 (国际10-20系统)")
    print("    - 或其他设备特定的配置")

# 其他可能的键
print(f"\n其他数据字段:")
for key in mat_data.keys():
    if not key.startswith('__') and key not in ['eeg', 'label']:
        data = mat_data[key]
        print(f"  {key}: 形状={data.shape if hasattr(data, 'shape') else 'N/A'}, 类型={type(data)}")

print("\n" + "=" * 60)
print("分析完成!")

