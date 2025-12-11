import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.autograd import Variable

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
            # Cross-subject validation: use specific subjects for training
            train_subject_ids = [int(s.strip()) for s in config.args.train_subjects.split(',')]
            print(f"跨受试者训练模式 - 训练受试者: {train_subject_ids}")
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
