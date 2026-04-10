import time
import os

from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchinfo import summary
from torchinfo import summary

from data import SMDGDataset
from loss import DiceBCELossSigmoid, JaccardBCELossSigmoid
# from model import Unet
# from matchShapeLoss import MatchShapeLoss
# from resnet_model import ResUnet
from dual_resnet_attention import DualAttentResnet
from utils import loadData, seeding, epoch_time
import matplotlib.pyplot as plt
from tqdm import tqdm

class Trainer():

    def __init__(self, sgmd, base, fold, scale, base_results, k):

        self.fold = fold
        self.base_results = base_results
        self.k = k
        self.model = DualAttentResnet(self.k)
        """ Seeding """
        seeding(42)

        self.base = base

        """ Dataset and loader """
        # self.train_seg_dataset = SMDGDataset(self.base, scale, SMDGDataset.SEGMENTATION, SMDGDataset.TRAIN)
        # self.valid_seg_dataset = SMDGDataset(self.base, scale, SMDGDataset.SEGMENTATION, SMDGDataset.VALID)
        # self.train_class_dataset = SMDGDataset(self.base, scale, SMDGDataset.CLASSIFICATION, SMDGDataset.TRAIN)
        # self.valid_class_dataset = SMDGDataset(self.base, scale, SMDGDataset.CLASSIFICATION, SMDGDataset.VALID)
        self.train_seg_dataset = SMDGDataset(sgmd, base, scale, "_train")
        self.valid_seg_dataset = SMDGDataset(sgmd, base, scale, "_test")

        data_str = f"Dataset Segmentation Size:\nTrain: {self.train_seg_dataset.n_samples} - Valid: {self.valid_seg_dataset.n_samples}\n"
        # data_str += f"Dataset Classification Size:\nTrain: {self.train_class_dataset.n_samples} - Valid: {self.valid_class_dataset.n_samples}\n"
        print(data_str)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') ## RTX 4060 Ti 16GB

        print(f"Select device {self.device}")
        self.model = self.model.to(self.device)

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/")

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/pretrained_ckpt/"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/pretrained_ckpt/")

        self.checkpoint_path = f"{self.base_results}fold/fold_{self.fold}/pretrained_ckpt/checkpoint.pth"

    def setHyperParam(self, lr, batch_size, epochs, alfa_loss, alfa_class):

        """ Hyperparameters """
        self.lr = lr
        self.batch_size = batch_size
        self.num_epochs = epochs
        self.alfa_loss = alfa_loss
        self.alfa_class = alfa_class

        self.model.setSegmentation(True)

        summary(self.model, (self.batch_size, 5, 256, 256), device=self.device, depth=4)

    def train(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        self.model.train()
        self.model.setSegmentation(True)

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, y, _ in tqdm(loader):

            x = x.to(device)
            y = y.to(device)

            y = y.transpose(1,3)

            total = torch.concatenate([x,y], dim=1)

            optimizer.zero_grad()

            fator = 0.3

            vet = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

            vet *= self.k

            vet_y_pred = self.model(total)

            y_pred = vet_y_pred.pop(0)

            peso = vet.pop(0)

            y_disc_pred, y_cup_pred = y_pred[0], y_pred[1]

            disc_loss = loss_fn(y_disc_pred, y[:,0,:,:]) * peso
            cup_loss = loss_fn(y_cup_pred, y[:,1,:,:]) * peso

            for y_pred in vet_y_pred:
                
                peso = vet.pop(0)

                y_disc_pred, y_cup_pred = y_pred[0], y_pred[1]

                disc_loss += loss_fn(y_disc_pred, y[:,0,:,:]) * peso
                cup_loss += loss_fn(y_cup_pred, y[:,1,:,:]) * peso

            loss = self.alfa_class * disc_loss + (1-self.alfa_class) * cup_loss

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
            
        return epoch_loss
    
    def trainClass_1(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        self.model.setSegmentation(False)

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, y, l in tqdm(loader):

            self.model.train()

            x = x.to(device)
            y = y.to(device)
            l = l.to(device)

            y = y.transpose(1,3)

            total = torch.concatenate([x,y], dim=1)

            optimizer.zero_grad()

            fator = 0.3

            vet = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

            vet *= self.k

            vet_y_pred = self.model(total)

            y_pred = vet_y_pred.pop(0)

            peso = vet.pop(0)

            y_pred = y_pred.reshape(-1)
            l = l.reshape(-1)

            loss = loss_fn(y_pred, l) * peso

            for y_pred in vet_y_pred:
                
                peso = vet.pop(0)

                y_pred = y_pred.reshape(-1)

                loss += loss_fn(y_pred, l) * peso

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
            
        return epoch_loss
    
    def trainClass_2(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, _, l in tqdm(loader, desc="Training"):

            x = x.to(device)
            l = l.to(device)
            self.model.setSegmentation(True)

            self.model.eval()

            with torch.no_grad():

                vet_pred_y = self.model(x)
                index = len(vet_pred_y) - 1

                pred_y = vet_pred_y[index]

                y_disc_pred = pred_y[0].squeeze()
                y_cup_pred = pred_y[1].squeeze()

                y_disc_pred = torch.sigmoid(y_disc_pred)
                y_cup_pred = torch.sigmoid(y_cup_pred)

                y_disc_pred = torch.reshape(y_disc_pred, (y_disc_pred.shape[0], 1, y_disc_pred.shape[1], y_disc_pred.shape[2]))
                y_cup_pred = torch.reshape(y_cup_pred, (y_cup_pred.shape[0], 1, y_cup_pred.shape[1], y_cup_pred.shape[2]))

                y = torch.concatenate([y_cup_pred, y_disc_pred], dim=1)
            
            self.model.setSegmentation(False)

            self.model.train()

            y = y.to(device)

            total = torch.concatenate([x,y], dim=1)

            optimizer.zero_grad()

            fator = 0.3

            vet = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

            vet *= self.k

            vet_y_pred = self.model(total)

            y_pred = vet_y_pred.pop(0)

            peso = vet.pop(0)

            loss = loss_fn(y_pred, l) * peso

            for y_pred in vet_y_pred:
                
                peso = vet.pop(0)

                loss += loss_fn(y_pred, l) * peso

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
            
        return epoch_loss

    def evaluate(self, loader: DataLoader, 
                 loss_fn: nn.Module, 
                 device: torch.device):
        epoch_loss = 0.0

        self.model.setSegmentation(True)

        self.model.eval()

        print(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            for x, y, _ in tqdm(loader):

                x = x.to(device)
                y = y.to(device)

                y = y.transpose(1,3)

                total = torch.concatenate([x,y], dim=1)

                fator = 0.3

                vet = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

                vet_y_pred = self.model(total)

                y_pred = vet_y_pred.pop(0)

                peso = vet.pop(0)

                y_disc_pred, y_cup_pred = y_pred[0], y_pred[1]

                disc_loss = loss_fn(y_disc_pred, y[:,0,:,:]) * peso
                cup_loss = loss_fn(y_cup_pred, y[:,1,:,:]) * peso

                for y_pred in vet_y_pred:
                    peso = vet.pop(0)

                    y_disc_pred, y_cup_pred = y_pred[0], y_pred[1]

                    disc_loss += loss_fn(y_disc_pred, y[:,0,:,:]) * peso
                    cup_loss += loss_fn(y_cup_pred, y[:,1,:,:]) * peso

                loss = disc_loss + cup_loss

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss

    def evaluateClass_1(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        self.model.setSegmentation(False)

        self.model.eval()

        print(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            
            for x, y, l in tqdm(loader):

                x = x.to(device)
                y = y.to(device)
                l = l.to(device)
                
                y = y.transpose(1,3)

                total = torch.concatenate([x,y], dim=1)

                fator = 0.3

                vet = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

                vet_y_pred = self.model(total)

                y_pred = vet_y_pred.pop(0)

                l = l.reshape(-1)
                y_pred = y_pred.reshape(-1)

                peso = vet.pop(0)

                loss = loss_fn(y_pred, l) * peso

                for y_pred in vet_y_pred:
                    
                    peso = vet.pop(0)

                    y_pred = y_pred.reshape(-1)

                    loss += loss_fn(y_pred, l) * peso

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss
    
    def evaluateClass_2(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        self.model.setSegmentation(False)

        self.model.eval()

        print(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            
            for x, _, l in tqdm(loader, desc="Validating"):

                x = x.to(device)
                l = l.to(device)

                self.model.setSegmentation(True)

                vet_pred_y = self.model(x)
                index = len(vet_pred_y) - 1

                pred_y = vet_pred_y[index]

                y_disc_pred = pred_y[0].squeeze()
                y_cup_pred = pred_y[1].squeeze()

                y_disc_pred = torch.sigmoid(y_disc_pred)
                y_cup_pred = torch.sigmoid(y_cup_pred)

                y_disc_pred = torch.reshape(y_disc_pred, (y_disc_pred.shape[0], 1, y_disc_pred.shape[1], y_disc_pred.shape[2]))
                y_cup_pred = torch.reshape(y_cup_pred, (y_cup_pred.shape[0], 1, y_cup_pred.shape[1], y_cup_pred.shape[2]))

                y = torch.concatenate([y_cup_pred, y_disc_pred], dim=1)
            
                self.model.setSegmentation(False)

                total = torch.concatenate([x,y], dim=1)

                fator = 0.3

                vet = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

                vet_y_pred = self.model(total)

                y_pred = vet_y_pred.pop(0)

                l = l.reshape(-1)
                y_pred = y_pred.reshape(-1)

                peso = vet.pop(0)

                loss = loss_fn(y_pred, l) * peso

                for y_pred in vet_y_pred:
                    
                    peso = vet.pop(0)

                    y_pred = y_pred.reshape(-1)

                    loss += loss_fn(y_pred, l) * peso

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss

    def run(self, segmentation: bool):

        self.model.setSegmentation(False)
        optimizer_class = torch.optim.Adam(self.model.parameters(), lr=self.lr*10)

        self.model.setSegmentation(True)
        optimizer_seg = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        loss_seg_fn = DiceBCELossSigmoid(alfa=self.alfa_loss)
        loss_cla_fn = nn.BCELoss(reduction='mean')

        if os.path.exists(self.checkpoint_path):
            self.model.load_state_dict(torch.load(self.checkpoint_path, map_location=self.device, weights_only=False))

        if segmentation:

            train_loader = DataLoader(
                dataset=self.train_seg_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=8
            )

            valid_loader = DataLoader(
                dataset=self.valid_seg_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=8
            )

            """ Training the model """
            best_valid_loss = float("inf")

            loss_seg_values = []
            loss_cla_values = []
            valid_seg_loss_values = []
            valid_cla_loss_values = []
            epocas = range(self.num_epochs)

            print("Iniciando Treinamento...")
            for epoch in epocas:
                start_time = time.time()
                print(f"Iniciando época {epoch+1} de {self.num_epochs}...")
                train_seg_loss = self.train(train_loader, optimizer_seg, loss_seg_fn, self.device)
                train_cla_loss = self.trainClass_1(train_loader, optimizer_class, loss_cla_fn, self.device)
                valid_seg_loss = self.evaluate(valid_loader, loss_seg_fn, self.device)
                valid_cla_loss = self.evaluateClass_1(valid_loader, loss_cla_fn, self.device)

                loss_seg_values.append(train_seg_loss)
                loss_cla_values.append(train_cla_loss)
                valid_seg_loss_values.append(valid_seg_loss)
                valid_cla_loss_values.append(valid_cla_loss)

                """ Saving the model """
                if (valid_seg_loss + valid_cla_loss) < best_valid_loss:
                    data_str = f"Valid loss improved from {best_valid_loss:2.4f} to {(valid_seg_loss + valid_cla_loss):2.4f}. Saving checkpoint: {self.checkpoint_path}"
                    print(data_str)

                    best_valid_loss = (valid_seg_loss + valid_cla_loss)
                    torch.save(self.model.state_dict(), self.checkpoint_path)

                end_time = time.time()
                epoch_mins, epoch_secs = epoch_time(start_time, end_time)

                data_str = f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n'
                data_str += f'\tTrain Seg. Loss: {train_seg_loss:2.4f}\n'
                data_str += f'\tTrain Cla. Loss: {train_cla_loss:2.4f}\n'
                data_str += f'\t Val. Seg. Loss: {valid_seg_loss:2.4f}\n'
                data_str += f'\t Val. Cla. Loss: {valid_cla_loss:2.4f}\n'
                print(data_str)

            figura = plt.figure()
            figura.add_subplot(111)
            plt.plot(epocas, loss_seg_values, color='r', label='train seg loss')
            plt.plot(epocas, loss_cla_values, color='g', label='train cla loss')
            plt.plot(epocas, valid_seg_loss_values, color='b', label='valid seg loss')
            plt.plot(epocas, valid_cla_loss_values, color='y', label='valid cla loss')
            plt.title('Loss Comparison Segmentation and Classification')
            plt.ylabel('Loss')
            plt.xlabel('Epocas')
            plt.legend()

            if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/lossGraf/"):
                os.mkdir(f"{self.base_results}fold/fold_{self.fold}/lossGraf/")

            plt.savefig(f'{self.base_results}fold/fold_{self.fold}/lossGraf/{self.base}.png', dpi=200)

        else:

            train_loader = DataLoader(
                dataset=self.train_class_dataset,
                batch_size=int(self.batch_size+(self.batch_size*0.3)),
                shuffle=True,
                num_workers=8
            )

            valid_loader = DataLoader(
                dataset=self.valid_class_dataset,
                batch_size=int(self.batch_size+(self.batch_size*0.3)),
                shuffle=False,
                num_workers=8
            )

            """ Training the model """
            best_valid_loss = float("inf")

            loss_cla_values = []
            valid_cla_loss_values = []
            epocas = range(self.num_epochs)

            print("Iniciando Treinamento...")
            for epoch in epocas:
                start_time = time.time()
                print(f"Iniciando época {epoch+1} de {self.num_epochs}...")
                train_cla_loss = self.trainClass_2(train_loader, optimizer_class, loss_cla_fn, self.device)
                valid_cla_loss = self.evaluateClass_2(valid_loader, loss_cla_fn, self.device)

                loss_cla_values.append(train_cla_loss)
                valid_cla_loss_values.append(valid_cla_loss)

                """ Saving the model """
                if valid_cla_loss < best_valid_loss:
                    data_str = f"Valid loss improved from {best_valid_loss:2.4f} to {valid_cla_loss:2.4f}. Saving checkpoint: {self.checkpoint_path}"
                    print(data_str)

                    best_valid_loss = valid_cla_loss
                    torch.save(self.model.state_dict(), self.checkpoint_path)

                end_time = time.time()
                epoch_mins, epoch_secs = epoch_time(start_time, end_time)

                data_str = f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n'
                data_str += f'\tTrain Cla. Loss: {train_cla_loss:2.4f}\n'
                data_str += f'\t Val. Cla. Loss: {valid_cla_loss:2.4f}\n'
                print(data_str)

            figura = plt.figure()
            figura.add_subplot(111)
            plt.plot(epocas, loss_cla_values, color='r', label='train cla loss')
            plt.plot(epocas, valid_cla_loss_values, color='b', label='valid cla loss')
            plt.title('Loss Comparison Classification')
            plt.ylabel('Loss')
            plt.xlabel('Epocas')
            plt.legend()

            if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/lossGraf/"):
                os.mkdir(f"{self.base_results}fold/fold_{self.fold}/lossGraf/")

            plt.savefig(f'{self.base_results}fold/fold_{self.fold}/lossGraf/grafico_classification_train.png', dpi=200)

       
if __name__ == '__main__':

    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/"
        base_results = "/backup/thiago.freire/results/cascade/"
    else:
        base = "C:\\Projetos\\Datasets\\thiago.freire\\"
        base_results = "E:\\results\\double_back_decoder\\"
        
    refuge = f"{base}REFUGE/other"
    origa = f"{base}ORIGA/"

    origa_paths, refuge_paths = loadData(Origa_path=origa, Refuge_path=refuge)

    train, test = train_test_split(origa_paths, test_size=0.2)

    batch_size = 5
    epochs = 3
    lr = 1e-3
    # base_results = "C:\\Projetos\\Timm_Testes\\"

    trainer = Trainer(train, test, 0, scale=1, base_results=base_results, k=3)
    trainer.setHyperParam(lr=lr, batch_size=batch_size, epochs=epochs, alfa_loss = 0.61, alfa_class=0.4)
    trainer.run()