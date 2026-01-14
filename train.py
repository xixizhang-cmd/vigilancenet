import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.autograd import Variable
import numpy as np
import os

import config
from model import VigilanceNet
from dataset import MyDataset, SEEDVLAVRWDataset


def train_model(args, model, data_loader, criterion, optimizer):
    """
    :param args: Training process parameters
    :param model: The model
    :param data_loader: Training data
    :param criterion: Loss function
    :param optimizer: The optimizer
    """
    best_model_weights = model.state_dict()

    for epoch in range(args.num_epochs):
        # print('---------------------Training(epoch: {%d})----------------------' % (epoch + 1))
        # print('Training Epoch:%3d(%d per mini-batch)' % (epoch + 1, args.batch_size))
        model.train()
        running_loss = 0.0
        for i, data in enumerate(data_loader, 0):
            if args.has_cuda:
                inputs = Variable(data['inputs']).cuda()
                labels = Variable(data['labels']).cuda()
            else:
                inputs = Variable(data['inputs'])
                labels = Variable(data['labels'])
            optimizer.zero_grad()
            if args.has_cuda:
                output = model(inputs).cuda()
                loss = criterion(output, labels).cuda()
            else:
                output = model(inputs)
                loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            running_loss = running_loss + loss.item()
        print('Epoch [%d]     Loss:%8.4f'
              % (epoch + 1, float(running_loss / (i+1))))
    print('Finished training')


def random_split_subjects(eeg_folder, test_ratio=0.2, random_seed=42):
    """
    随机划分训练集和测试集受试者
    :param eeg_folder: EEG文件夹路径
    :param test_ratio: 测试集比例
    :param random_seed: 随机种子
    :return: train_subject_ids, test_subject_ids
    """
    # 获取所有受试者ID
    all_edf_files = sorted([f for f in os.listdir(eeg_folder) if f.endswith('.edf')])
    all_subject_ids = [int(os.path.splitext(f)[0]) for f in all_edf_files]
    
    if len(all_subject_ids) == 0:
        raise ValueError(f"在 {eeg_folder} 中未找到任何EDF文件")
    
    print(f"\n{'='*60}")
    print(f"可用受试者: {all_subject_ids}")
    print(f"总数: {len(all_subject_ids)}")
    
    # 设置随机种子
    np.random.seed(random_seed)
    print(f"随机种子: {random_seed}")
    
    # 随机打乱受试者顺序
    shuffled_subjects = np.array(all_subject_ids)
    np.random.shuffle(shuffled_subjects)
    
    # 计算测试集数量
    n_test = max(1, int(len(shuffled_subjects) * test_ratio))
    n_train = len(shuffled_subjects) - n_test
    
    # 划分训练集和测试集
    test_subject_ids = sorted(shuffled_subjects[:n_test].tolist())
    train_subject_ids = sorted(shuffled_subjects[n_test:].tolist())
    
    print(f"训练集受试者 ({n_train}个, {100*(1-test_ratio):.0f}%): {train_subject_ids}")
    print(f"测试集受试者 ({n_test}个, {100*test_ratio:.0f}%): {test_subject_ids}")
    print(f"{'='*60}\n")
    
    return train_subject_ids, test_subject_ids


if __name__ == '__main__':

    # Detect cuda status
    HAS_CUDA = torch.cuda.is_available()
    config.args.has_cuda = HAS_CUDA

    # Initialize training parameters
    if config.args.has_cuda:
        net = VigilanceNet(n_channels=config.args.n_channels).cuda()
    else:
        net = VigilanceNet(n_channels=config.args.n_channels)

    optimizer = optim.Adam(net.parameters(), lr=config.args.lr, weight_decay=1e-5)
    criterion = nn.MSELoss()

    # Load training set
    if config.args.use_seed_vla_vrw:
        if config.args.cross_subject:
            # 判断是否使用随机划分
            if config.args.random_split:
                # 随机划分训练集和测试集
                train_subject_ids, test_subject_ids = random_split_subjects(
                    config.args.eeg_folder,
                    test_ratio=config.args.test_ratio,
                    random_seed=config.args.random_seed
                )
                print(f"随机划分模式 - 训练受试者: {train_subject_ids}")
            else:
                # 使用固定的训练集和测试集
                train_subject_ids = [int(s.strip()) for s in config.args.train_subjects.split(',')]
                print(f"固定划分模式 - 训练受试者: {train_subject_ids}")
        else:
            # Within-subject: use all subjects
            train_subject_ids = None
            print("受试者内训练模式 - 使用所有受试者")

        train_dataset = SEEDVLAVRWDataset(
            eeg_folder=config.args.eeg_folder,
            perclos_folder=config.args.perclos_folder,
            channels=['EEG Fz - Pz', 'EEG F3 - Pz', 'EEG F4 - Pz', 'EEG Cz - Pz', 'EEG P3 - Pz', 'EEG P4 - Pz'],
            subject_ids=train_subject_ids
        )
    else:
        train_dataset = MyDataset(path=config.args.train_data_path)
    
    train_data_loader = DataLoader(train_dataset,
                                   batch_size=config.args.batch_size,
                                   shuffle=True,
                                   num_workers=config.args.num_workers
                                   )

    # Train the model
    train_model(config.args, net, train_data_loader, criterion, optimizer)

    # Save model weights
    state = {'net': net.state_dict(), 'optimizer': optimizer.state_dict()}
    torch.save(state, "./model.pth")
