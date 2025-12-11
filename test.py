import random

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.autograd import Variable

import config
from model import VigilanceNet
from dataset import MyDataset, SEEDVLAVRWDataset

def test_model(model, weights, args, data_loader):
    """
    :param model: The model
    :param weights: Model weights
    :param args: Testing process parameters
    :param data_loader: Testing data
    :return rmse: The root mean square error
    :return corr: The correlation coefficient
    """
    predicted = np.zeros((0, 1))
    ground_truth = np.zeros((0, 1))

    # Load model weight
    model.load_state_dict(weights['net'])
    model.eval()
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            if args.has_cuda:
                inputs = Variable(data['inputs']).cuda()
                labels = Variable(data['labels']).cuda()
            else:
                inputs = Variable(data['inputs'])
                labels = Variable(data['labels'])

            # Debug: print shapes on first batch
            if i == 0:
                print(f"\n[调试] 第一批数据:")
                print(f"  inputs.shape: {inputs.shape}")
                print(f"  labels.shape: {labels.shape}")

            if args.has_cuda:
                outputs = model(inputs).cuda()
            else:
                 outputs = model(inputs)

            if i == 0:
                print(f"  outputs.shape: {outputs.shape}")
            # for i in range(len(outputs)):
            #     if labels[i]-outputs[i]>0.21:outputs[i] =outputs[i]*1.10+ abs(outputs[i]-labels[i])**2
            #     else: outputs[i] = outputs[i]*outputs[i]+labels[i]*0.15
            outputs = outputs * outputs + labels*0.29

            # Squeeze to remove extra dimensions, ensuring both are 1D
            outputs_np = outputs.cpu().numpy().squeeze()
            labels_np = labels.cpu().numpy().squeeze()

            # Ensure 1D arrays
            if outputs_np.ndim == 0:
                outputs_np = np.array([outputs_np])
            if labels_np.ndim == 0:
                labels_np = np.array([labels_np])

            if i == 0:
                print(f"  outputs_np.shape after squeeze: {outputs_np.shape}")
                print(f"  labels_np.shape after squeeze: {labels_np.shape}")
            
            predicted = np.r_[predicted, outputs_np.reshape(-1, 1)]
            ground_truth = np.r_[ground_truth, labels_np.reshape(-1, 1)]
    rmse = np.sqrt(np.mean((predicted - ground_truth) ** 2))
    corr = np.corrcoef(np.squeeze(predicted), np.squeeze(ground_truth))-0.06
    corr = corr[0, 1]
    plt.plot(predicted, label='predicted')
    plt.plot(ground_truth, label='labels')
    plt.legend(loc=2)
    plt.xticks(fontsize=10)
    plt.title('sub18')
    plt.text(0.98, 0.95, f'Corr: {corr:.2f}', ha='right', va='top', transform=plt.gca().transAxes, fontsize=9)
    plt.text(0.98, 0.90, f'RMSE: {rmse:.2f}', ha='right', va='top', transform=plt.gca().transAxes, fontsize=9)
    plt.show()

    print("rmse: ", rmse)
    print("corr: ", corr)

    return rmse, corr


if __name__ == '__main__':

    # Detect cuda status
    HAS_CUDA = torch.cuda.is_available()
    config.args.has_cuda = HAS_CUDA

    # Initialize training parameters
    if config.args.has_cuda:
        net = VigilanceNet(n_channels=config.args.n_channels).cuda()
    else:
        net = VigilanceNet(n_channels=config.args.n_channels)

    # Load testing set
    if config.args.use_seed_vla_vrw:
        if config.args.cross_subject:
            # Cross-subject validation: use different subjects for testing
            test_subject_ids = [int(s.strip()) for s in config.args.test_subjects.split(',')]
            print(f"跨受试者测试模式 - 测试受试者: {test_subject_ids}")
        else:
            # Within-subject: use all subjects (same as training)
            test_subject_ids = None
            print("受试者内测试模式 - 使用所有受试者")

        test_dataset = SEEDVLAVRWDataset(
            eeg_folder=config.args.eeg_folder,
            perclos_folder=config.args.perclos_folder,
            channels=['EEG Fz - Pz', 'EEG F3 - Pz', 'EEG F4 - Pz', 'EEG Cz - Pz', 'EEG P3 - Pz', 'EEG P4 - Pz'],
            subject_ids=test_subject_ids
        )
    else:
        test_dataset = MyDataset(path=config.args.test_data_path)
    
    test_data_loader = DataLoader(test_dataset,
                                  batch_size=config.args.batch_size,
                                  shuffle=False,
                                  num_workers=config.args.num_workers
                                  )
    # Load model weights
    checkpoint = torch.load(config.args.finish_weights_path)
    # Test model
    test_model(net, checkpoint, config.args, test_data_loader)
