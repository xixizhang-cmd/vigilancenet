"""
验证client_alertness_result.py的预测结果与真实标签的对比
"""
import numpy as np
from scipy.io import loadmat
import os

# 加载真实PERCLOS标签
subject_id = "17"
perclos_file = f"./data/SEED_VLA_VRW/lab/perclos/{subject_id}.mat"

if os.path.exists(perclos_file):
    perclos_data = loadmat(perclos_file)
    
    # 尝试找到标签数据
    if 'perclos' in perclos_data:
        labels = perclos_data['perclos'].flatten()
    elif 'label' in perclos_data:
        labels = perclos_data['label'].flatten()
    else:
        keys = [k for k in perclos_data.keys() if not k.startswith('__')]
        labels = perclos_data[keys[0]].flatten()
    
    print("="*60)
    print(f"受试者 {subject_id} 的真实PERCLOS标签")
    print("="*60)
    print(f"标签数量: {len(labels)}")
    print(f"标签范围: [{labels.min():.4f}, {labels.max():.4f}]")
    print(f"标签均值: {labels.mean():.4f}")
    print(f"标签标准差: {labels.std():.4f}")
    print("\n前200秒的真实PERCLOS标签：")
    print("-"*60)
    
    for i in range(min(200, len(labels))):
        print(f"t={i+1:3d}s | 真实PERCLOS: {labels[i]:.4f}")
    
    print("\n对比您的预测结果，可以评估模型性能")
else:
    print(f"未找到标签文件: {perclos_file}")

