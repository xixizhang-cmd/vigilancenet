"""
检查SEED_VLA_VRW数据集的采样率
"""
import mne
import os

# 读取第一个EDF文件
edf_path = os.path.join("data", "SEED_VLA_VRW", "lab", "EEG", "1.edf")

print(f"正在读取: {edf_path}\n")
raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)

print("=" * 60)
print("SEED_VLA_VRW 数据集信息")
print("=" * 60)
print(f"\n采样率 (Sampling Rate): {raw.info['sfreq']} Hz")
print(f"通道数量: {len(raw.ch_names)}")
print(f"记录时长: {raw.times[-1]:.2f} 秒")
print(f"总采样点数: {len(raw.times)}")
print(f"\n通道名称 (前10个): {raw.ch_names[:10]}")
print("\n" + "=" * 60)

# 计算一些相关信息
sfreq = raw.info['sfreq']
print(f"\n基于采样率 {sfreq} Hz 的推导信息:")
print(f"  - 1秒窗口包含: {int(sfreq)} 个采样点")
print(f"  - 4秒窗口包含: {int(4 * sfreq)} 个采样点")
print(f"  - 丢弃前24秒: {int(24 * sfreq)} 个采样点")
print(f"  - Nyquist频率: {sfreq/2} Hz")
print("=" * 60)

