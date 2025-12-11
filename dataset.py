
from scipy.io import loadmat
from torch.utils.data import Dataset
import torch
import mne
import numpy as np
import os
from scipy import signal


def load_data(path):
    """
    :param path: dataset path
    :return: EEG features, EOG features, PERCLOS labels
    """
    src = loadmat(path)

    data_eeg = src['eeg']
    labels = src['label']

    return data_eeg, labels


def extract_band_powers(eeg_window, sfreq):
    """
    Extract power spectral density features from EEG data in 5 frequency bands
    :param eeg_window: EEG data window, shape (n_channels, n_samples)
    :param sfreq: Sampling frequency
    :return: Band power features, shape (n_channels, 5)
    """
    # Define frequency bands
    bands = {
        'delta': (1, 4),
        'theta': (4, 8),
        'alpha': (8, 14),
        'beta': (14, 31),
        'gamma': (31, 50)
    }
    
    n_channels = eeg_window.shape[0]
    n_bands = len(bands)
    band_powers = np.zeros((n_channels, n_bands))
    
    for ch_idx in range(n_channels):
        # Compute power spectral density using Welch's method
        freqs, psd = signal.welch(eeg_window[ch_idx], fs=sfreq, nperseg=min(256, len(eeg_window[ch_idx])))
        
        # Calculate power in each band
        for band_idx, (band_name, (low_freq, high_freq)) in enumerate(bands.items()):
            # Find indices corresponding to the frequency band
            freq_mask = (freqs >= low_freq) & (freqs < high_freq)
            # Calculate mean power in the band
            band_powers[ch_idx, band_idx] = np.mean(psd[freq_mask])
    
    # Log transform to normalize the power values
    band_powers = np.log10(band_powers + 1e-10)
    
    return band_powers


def extract_comprehensive_features(eeg_window, sfreq, target_length=25):
    """
    Extract comprehensive EEG features including frequency and time domain features
    :param eeg_window: EEG data window, shape (n_channels, n_samples)
    :param sfreq: Sampling frequency
    :param target_length: Target feature length (default 25)
    :return: Feature array, shape (n_channels, target_length)
    """
    from scipy.stats import skew, kurtosis
    
    n_channels = eeg_window.shape[0]
    all_features = []
    
    for ch_idx in range(n_channels):
        channel_data = eeg_window[ch_idx]
        features = []
        
        # 1. Frequency domain features: 5 band powers
        bands = {
            'delta': (1, 4),
            'theta': (4, 8),
            'alpha': (8, 14),
            'beta': (14, 31),
            'gamma': (31, 50)
        }
        
        freqs, psd = signal.welch(channel_data, fs=sfreq, nperseg=min(256, len(channel_data)))
        
        for band_name, (low_freq, high_freq) in bands.items():
            freq_mask = (freqs >= low_freq) & (freqs < high_freq)
            band_power = np.mean(psd[freq_mask])
            features.append(np.log10(band_power + 1e-10))
        
        # 2. Time domain statistical features: 8 features
        features.append(np.mean(channel_data))  # Mean
        features.append(np.std(channel_data))   # Standard deviation
        
        # Calculate skewness and kurtosis with safety check
        data_std = np.std(channel_data)
        if data_std > 1e-6:  # Only calculate if data has sufficient variance
            channel_normalized = (channel_data - np.mean(channel_data)) / data_std
            features.append(skew(channel_normalized))
            features.append(kurtosis(channel_normalized))
        else:
            features.append(0.0)  # Default skewness for constant data
            features.append(0.0)  # Default kurtosis for constant data
        features.append(np.max(channel_data))   # Maximum
        features.append(np.min(channel_data))   # Minimum
        features.append(np.max(channel_data) - np.min(channel_data))  # Peak-to-peak
        features.append(np.sqrt(np.mean(channel_data**2)))  # RMS (Root Mean Square)
        
        # 3. Spectral features: 5 features
        features.append(np.sum(psd))  # Total power
        features.append(freqs[np.argmax(psd)])  # Dominant frequency
        
        # Relative band powers
        total_power = np.sum(psd)
        for band_name, (low_freq, high_freq) in list(bands.items())[:3]:  # delta, theta, alpha
            freq_mask = (freqs >= low_freq) & (freqs < high_freq)
            rel_power = np.sum(psd[freq_mask]) / (total_power + 1e-10)
            features.append(rel_power)
        
        # 4. Add more features to reach target_length (25)
        # Downsample raw signal to fill remaining slots
        remaining = target_length - len(features)
        if remaining > 0:
            downsampled = signal.resample(channel_data, remaining)
            features.extend(downsampled.tolist())
        
        # Ensure exactly target_length features
        features = features[:target_length]
        if len(features) < target_length:
            features.extend([0.0] * (target_length - len(features)))
        
        all_features.append(features)
    
    return np.array(all_features)  # Shape: (n_channels, target_length)


def load_seed_vla_vrw_data(eeg_folder, perclos_folder, channels=['Fz', 'F3', 'F4', 'Cz', 'P3', 'P4'],
                          subject_ids=None):
    """
    Load SEED_VLA_VRW dataset from lab folder
    :param eeg_folder: Path to EEG folder (containing .edf files)
    :param perclos_folder: Path to PERCLOS folder (containing .mat files)
    :param channels: List of EEG channels to extract
    :param subject_ids: List of subject IDs to load (for cross-subject validation). If None, load all subjects.
    :return: EEG data array and labels array
    """
    all_eeg_data = []
    all_labels = []
    
    # Get all edf files
    all_edf_files = sorted([f for f in os.listdir(eeg_folder) if f.endswith('.edf')])

    # Filter by subject IDs if specified
    if subject_ids is not None:
        edf_files = [f for f in all_edf_files if os.path.splitext(f)[0] in [str(sid) for sid in subject_ids]]
        print(f"\n加载受试者: {subject_ids}")
        print(f"对应文件: {edf_files}")
    else:
        edf_files = all_edf_files

    if len(edf_files) == 0:
        print(f"警告：没有找到匹配的EDF文件！")
        return np.array([]), np.array([])
    
    # First file: check available channels and print info
    first_file = True
    
    for edf_file in edf_files:
        # Extract subject ID from filename
        subject_id = os.path.splitext(edf_file)[0]
        
        # Load EEG data from edf file
        edf_path = os.path.join(eeg_folder, edf_file)
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        
        # Print channel info for first file
        if first_file:
            print(f"\n实际可用的通道列表（来自 {edf_file}）：")
            print(raw.ch_names)
            print(f"共 {len(raw.ch_names)} 个通道")
            first_file = False
            
            # Try to find matching channels (case-insensitive and with variations)
            available_channels = raw.ch_names
            matched_channels = []
            
            for target_ch in channels:
                # Try exact match first
                if target_ch in available_channels:
                    matched_channels.append(target_ch)
                else:
                    # Try case-insensitive match
                    found = False
                    for avail_ch in available_channels:
                        if avail_ch.upper() == target_ch.upper():
                            matched_channels.append(avail_ch)
                            found = True
                            break
                    if not found:
                        # Try with space or dash variations
                        for avail_ch in available_channels:
                            cleaned_avail = avail_ch.replace(' ', '').replace('-', '').upper()
                            cleaned_target = target_ch.replace(' ', '').replace('-', '').upper()
                            if cleaned_avail == cleaned_target:
                                matched_channels.append(avail_ch)
                                found = True
                                break
            
            if len(matched_channels) == 0:
                print(f"\n错误：无法在EDF文件中找到任何匹配的通道！")
                print(f"需要的通道：{channels}")
                print(f"请检查通道名称是否正确。")
                return np.array([]), np.array([])
            
            print(f"\n找到匹配的通道：{matched_channels}")
            channels = matched_channels  # Update channels list with actual names
        
        # Pick specified channels
        try:
            raw.pick(channels)
        except (ValueError, KeyError) as e:
            print(f"Warning: Cannot find channels in {edf_file}, skipping...")
            continue
        
        # Get data (channels x time_points)
        eeg_data = raw.get_data()  # Shape: (n_channels, n_timepoints)
        
        # Load corresponding PERCLOS labels
        perclos_file = os.path.join(perclos_folder, f"{subject_id}.mat")
        if not os.path.exists(perclos_file):
            print(f"Warning: PERCLOS file not found for {subject_id}, skipping...")
            continue
        
        perclos_data = loadmat(perclos_file)
        # PERCLOS labels might be stored with different key names, adjust as needed
        if 'perclos' in perclos_data:
            labels = perclos_data['perclos'].flatten()
        elif 'label' in perclos_data:
            labels = perclos_data['label'].flatten()
        else:
            # Try to find the data key
            keys = [k for k in perclos_data.keys() if not k.startswith('__')]
            if len(keys) > 0:
                labels = perclos_data[keys[0]].flatten()
            else:
                print(f"Warning: Cannot find labels in {perclos_file}, skipping...")
                continue
        
        # Discard initial 24 seconds as recommended in README
        sfreq = raw.info['sfreq']
        discard_samples = int(24 * sfreq)
        eeg_data = eeg_data[:, discard_samples:]
        
        # Align EEG and PERCLOS data to same length
        # Note: PERCLOS labels might be at different sampling rate
        # Assuming labels are sampled at 1Hz or need to be aligned
        min_length_seconds = min(eeg_data.shape[1] / sfreq, len(labels))
        eeg_samples = int(min_length_seconds * sfreq)
        label_samples = int(min_length_seconds)
        
        eeg_data = eeg_data[:, :eeg_samples]
        labels = labels[:label_samples]
        
        # Segment data into fixed-length windows
        # Using 1-second windows
        window_duration = 1.0  # seconds
        window_size = int(window_duration * sfreq)
        n_windows = eeg_data.shape[1] // window_size
        
        for i in range(n_windows):
            start_idx = i * window_size
            end_idx = start_idx + window_size
            window_eeg = eeg_data[:, start_idx:end_idx]  # Shape: (n_channels, window_size)
            
            # Extract comprehensive features (frequency + time domain)
            features = extract_comprehensive_features(window_eeg, sfreq, target_length=25)  # Shape: (n_channels, 25)
            
            # Get corresponding label (labels might be at 1Hz)
            if i < len(labels):
                window_label = labels[i]
            else:
                window_label = labels[-1]

            # Ensure window_label is a scalar
            if isinstance(window_label, np.ndarray):
                window_label = float(window_label.item()) if window_label.size == 1 else float(window_label.mean())
            else:
                window_label = float(window_label)

            all_eeg_data.append(features)
            all_labels.append(window_label)
    
    return np.array(all_eeg_data), np.array(all_labels)


class MyDataset(Dataset):
    def __init__(self, path):
        data_eeg, labels = load_data(path)
        self.inputs = data_eeg
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        inputs = self.inputs[idx]
        labels = self.labels[idx]

        return {'inputs': torch.from_numpy(inputs).float(),
                'labels': torch.from_numpy(labels).float()
                }


class SEEDVLAVRWDataset(Dataset):
    """Dataset class for SEED_VLA_VRW data"""
    def __init__(self, eeg_folder, perclos_folder, channels=['Fz', 'F3', 'F4', 'Cz', 'P3', 'P4'],
                 subject_ids=None):
        data_eeg, labels = load_seed_vla_vrw_data(eeg_folder, perclos_folder, channels, subject_ids)
        self.inputs = data_eeg
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        inputs = self.inputs[idx]
        labels = self.labels[idx]
        
        return {'inputs': torch.from_numpy(inputs).float(),
                'labels': torch.tensor(labels).float()
                }
