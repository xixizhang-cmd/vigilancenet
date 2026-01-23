import os
import argparse

project_path = os.getcwd()
# Original dataset paths
train_dataset_path = project_path + os.sep + "data" + os.sep + "v5.mat"
test_dataset_path = project_path + os.sep + "data" + os.sep + "v5.mat"

# SEED_VLA_VRW dataset paths
seed_vla_vrw_eeg_path = project_path + os.sep + "data" + os.sep + "SEED_VLA_VRW" + os.sep + "lab" + os.sep + "EEG"
seed_vla_vrw_perclos_path = project_path + os.sep + "data" + os.sep + "SEED_VLA_VRW" + os.sep + "lab" + os.sep + "perclos"

save_weights_path = project_path + os.sep + "model.pth"

parser = argparse.ArgumentParser(description="Pytorch implementation of VigilanceNet")
parser.add_argument('--has-cuda', type=bool, default=False)
parser.add_argument('--train-data-path', type=str, default=train_dataset_path)
parser.add_argument('--test-data-path', type=str, default=test_dataset_path)
parser.add_argument('--eeg-folder', type=str, default=seed_vla_vrw_eeg_path, help="Path to SEED_VLA_VRW EEG folder")
parser.add_argument('--perclos-folder', type=str, default=seed_vla_vrw_perclos_path, help="Path to SEED_VLA_VRW PERCLOS folder")
parser.add_argument('--use-seed-vla-vrw', type=bool, default=True, help="Use SEED_VLA_VRW dataset")
parser.add_argument('--n-channels', type=int, default=6, help="Number of EEG channels")
parser.add_argument('--cross-subject', type=bool, default=True, help="Use cross-subject validation")
parser.add_argument('--train-subjects', type=str, default='1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16', help="Subject IDs for training (comma-separated)")
parser.add_argument('--test-subjects', type=str, default='17,18,19,20', help="Subject IDs for testing (comma-separated)")
parser.add_argument('--random-split', type=bool, default=False, help="Randomly split train/test subjects")
parser.add_argument('--test-ratio', type=float, default=0.2, help="Ratio of subjects for testing (0.0-1.0)")
parser.add_argument('--random-seed', type=int, default=30, help="Random seed for subject splitting")
parser.add_argument('--batch-size', type=int, default=64)
parser.add_argument('--num-epochs', type=int, default=400)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--num-workers', type=int, default=0)
parser.add_argument('--print-freq', type=int, default=4)
parser.add_argument('--save-epoch-freq', type=int, default=1)
parser.add_argument('--save-weights-path', type=str, default=save_weights_path)
parser.add_argument('--finish-weights-path', type=str, default=save_weights_path, help="Training from one checkpoint")
parser.add_argument('--start-epoch', type=int, default=0, help="Corresponding to the epoch of resume")
parser.add_argument('--network', type=str, default="VigilanceNet")
args = parser.parse_args()

