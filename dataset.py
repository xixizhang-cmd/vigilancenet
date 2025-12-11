
from scipy.io import loadmat
from torch.utils.data import Dataset
import torch
import mne
import numpy as np
import os


def load_data(path):
    """
    :param path: dataset path
    :return: EEG features, EOG features, PERCLOS labels
    """
    src = loadmat(path)

    data_eeg = src['eeg']
    labels = src['label']

    return data_eeg, labels


def load_seed_vla_vrw_data(eeg_folder, perclos_folder, channels=['Fz', 'F3', 'F4', 'Cz', 'P3', 'P4']):
    """
    Load SEED_VLA_VRW dataset from lab folder
    :param eeg_folder: Path to EEG folder (containing .edf files)
    :param perclos_folder: Path to PERCLOS folder (containing .mat files)
    :param channels: List of EEG channels to extract
    :return: EEG data array and labels array
    """
    all_eeg_data = []
    all_labels = []
    
    # Get all edf files
    edf_files = sorted([f for f in os.listdir(eeg_folder) if f.endswith('.edf')])
    
    for edf_file in edf_files:
        # Extract subject ID from filename
        subject_id = os.path.splitext(edf_file)[0]
        
        # Load EEG data from edf file
        edf_path = os.path.join(eeg_folder, edf_file)
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        
        # Pick specified channels
        try:
            raw.pick_channels(channels)
        except ValueError as e:
            print(f"Warning: Cannot find all channels in {edf_file}, skipping...")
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
        min_length = min(eeg_data.shape[1], len(labels))
        eeg_data = eeg_data[:, :min_length]
        labels = labels[:min_length]
        
        # Segment data into fixed-length windows for training
        # Using 1-second windows (adjust as needed)
        window_size = int(sfreq)
        n_windows = eeg_data.shape[1] // window_size
        
        for i in range(n_windows):
            start_idx = i * window_size
            end_idx = start_idx + window_size
            window_data = eeg_data[:, start_idx:end_idx]  # Shape: (n_channels, window_size)
            window_label = np.mean(labels[start_idx:end_idx])  # Average label for window
            
            all_eeg_data.append(window_data)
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
    def __init__(self, eeg_folder, perclos_folder, channels=['Fz', 'F3', 'F4', 'Cz', 'P3', 'P4']):
        data_eeg, labels = load_seed_vla_vrw_data(eeg_folder, perclos_folder, channels)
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
