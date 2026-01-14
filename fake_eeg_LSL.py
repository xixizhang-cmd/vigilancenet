from pylsl import StreamInfo, StreamOutlet
import numpy as np
import time

# 模拟 9 通道，500 Hz（用于警觉度监测）
FS = 500
N_CHANNEL = 9

info = StreamInfo("FakeEEG", "EEG", N_CHANNEL, FS, "float32", "fake_eeg_alertness_001")
outlet = StreamOutlet(info)

print("="*60)
print("Fake EEG LSL Stream Started")
print("="*60)
print(f"Stream Name: FakeEEG")
print(f"Type: EEG")
print(f"Channels: {N_CHANNEL}")
print(f"Sampling Rate: {FS} Hz")
print(f"正在发送模拟EEG数据...")
print("="*60)

sample_count = 0
while True:
    # 生成模拟的EEG信号（随机噪声，可以改为更真实的信号）
    sample = np.random.randn(N_CHANNEL).astype(np.float32) * 10  # 放大幅度模拟真实EEG
    outlet.push_sample(sample.tolist())
    sample_count += 1
    
    # 每5秒打印一次状态
    if sample_count % (FS * 5) == 0:
        print(f"已发送 {sample_count} 个样本 ({sample_count/FS:.1f} 秒)")
    
    time.sleep(1.0 / FS)