import time
import os

from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchinfo import summary

from data import DriveDataset
from loss import DiceBCELoss, DiceBCELossSigmoid, JaccardBCELossSigmoid
# from model import Unet
# from matchShapeLoss import MatchShapeLoss
# from resnet_model import ResUnet
from dual_resnet_attention import DualAttentResnet
from utils import loadData, seeding, epoch_time
import matplotlib.pyplot as plt
from tqdm import tqdm

class Trainer():

    def __init__(self, train, val, fold, scale, base_results, k):

        self.fold = fold
        self.base_results = base_results
        self.k = k
        self.model = DualAttentResnet(self.k)
        """ Seeding """
        seeding(42)

        fator = 0.3

        self.pesos = (torch.softmax(torch.FloatTensor([(i+1)*fator for i in range(self.k)]), dim=0)).tolist()

        self.pesos = [peso * self.k for peso in self.pesos]

        """ Dataset and loader """
        self.train_set = DriveDataset(train, scale)
        self.val_set = DriveDataset(val, scale)

        data_str = f"Dataset Size:\nTrain: {self.train_set.n_samples} - Valid: {self.val_set.n_samples}\n"
        print(data_str)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Select device {self.device}") ## RTX 4060 Ti 16GB

        self.model = self.model.to(self.device)

        if torch.cuda.device_count() > 1:
            print(f"Usando {torch.cuda.device_count()} GPUs")
            self.net = nn.DataParallel(self.model)   # device_ids=None => todas as GPUs
        else:
            self.net = self.model

        os.makedirs(f"{self.base_results}pretrained_ckpt/", exist_ok=True)

        self.checkpoint_path = f"{self.base_results}pretrained_ckpt/checkpoint.pth"

    def _ponderar(self, preds, target, loss_fn):
        pesos = self.pesos  # calculado uma vez no __init__
        return sum(w * loss_fn(p, target) for w, p in zip(pesos, preds))

    def setHyperParam(self, lr: float, batch_size: int, epochs: int, alfa_loss: float, alfa_class: list[float]):

        """ Hyperparameters """
        self.lr = lr
        self.batch_size = batch_size
        self.num_epochs = epochs
        self.alfa_loss = alfa_loss
        self.alfa_class = alfa_class

        self.model.setSegmentation(True)

        summary(self.model, (self.batch_size, 3, 256, 256), device=self.device, depth=4)

    def train(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device, scaler: GradScaler):
        
        epoch_loss = 0.0

        self.model.train()
        self.model.setSegmentation(True)

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, y, _ in tqdm(loader):

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).transpose(1, 3)

            optimizer.zero_grad(set_to_none=True)

            # 2. Envolva o forward pass com autocast para usar FP16 onde for seguro
            with torch.amp.autocast('cuda'):
                
                preds = self.net(x)
                loss = self._ponderar(preds, y, loss_fn)

            # 3. Multiplica a loss pelo fator de escala e calcula os gradientes
            scaler.scale(loss).backward()

            # 4. Desescala os gradientes e chama optimizer.step()
            # (Pula a atualização se detectar NaNs ou Infs)
            scaler.step(optimizer)

            # 5. Atualiza o fator de escala para a próxima iteração
            scaler.update()
            # optimizer.zero_grad()

            epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
            
        return epoch_loss
    
    def trainSeg(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device, scaler: GradScaler):
        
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
    
    def trainClass(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, _, l in tqdm(loader, desc="Training"):

            x = x.to(device)
            l = l.to(device)
            self.model.setSegmentation(True)

            self.model.eval()

            with torch.no_grad():

                vet_pred_y = self.net(x)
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

            y_pred = y_pred.squeeze()

            loss = loss_fn(y_pred, l) * peso

            for y_pred in vet_y_pred:
                
                peso = vet.pop(0)

                y_pred = y_pred.squeeze()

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

                vet_y_pred = self.net(x)

                loss = self._ponderar(vet_y_pred, y, loss_fn)

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss

    def evaluateSeg(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):
        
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
    
    def evaluateClass(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        self.model.setSegmentation(False)

        self.model.eval()

        print(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            
            for x, _, l in tqdm(loader, desc="Validating"):

                x = x.to(device)
                l = l.to(device)

                self.model.setSegmentation(True)

                vet_pred_y = self.net(x)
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

                y_pred = y_pred.squeeze()

                peso = vet.pop(0)

                loss = loss_fn(y_pred, l) * peso

                for y_pred in vet_y_pred:
                    
                    peso = vet.pop(0)

                    y_pred = y_pred.squeeze()

                    loss += loss_fn(y_pred, l) * peso

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss

    def run(self):

        self.model.setSegmentation(False)
        optimizer_class = torch.optim.Adam(self.model.classParameters(), lr=self.lr)
        scheduler_class = ReduceLROnPlateau(optimizer_class, 'min', patience=8, factor=0.1)

        self.model.setSegmentation(True)
        optimizer_seg = torch.optim.Adam(self.model.segParameters(), lr=self.lr)
        scheduler_seg = ReduceLROnPlateau(optimizer_seg, 'min', patience=8, factor=0.1)
        
        # 1. Inicialize o GradScaler (use 'cuda' como dispositivo)
        scaler = GradScaler(self.device.type, enabled=self.device.type=='cuda')


        # loss_seg_fn = DiceBCELossSigmoid(alfa=self.alfa_loss)
        loss_seg_fn = DiceBCELoss(alfa=self.alfa_loss, alfa_class=self.alfa_class, num_classes=2)
        loss_cla_fn = nn.BCELoss(reduction='mean')

        # if os.path.exists(self.checkpoint_path):
        #     self.model.load_state_dict(torch.load(self.checkpoint_path, map_location=self.device, weights_only=False))

        n_gpus = max(1, torch.cuda.device_count())

        train_loader = DataLoader(
            dataset=self.train_set,
            batch_size=self.batch_size * n_gpus,
            shuffle=True,
            pin_memory=True,
            num_workers=8,
            persistent_workers=True,
            drop_last=True
        )

        valid_loader = DataLoader(
            dataset=self.val_set,
            batch_size=self.batch_size * n_gpus,
            shuffle=False,
            pin_memory=True,
            num_workers=8,
            persistent_workers=True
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
            print(f"Iniciando época {epoch+1} de {self.num_epochs} - Segmentação...")
            train_seg_loss = self.train(train_loader, optimizer_seg, loss_seg_fn, self.device, scaler=scaler)
            valid_seg_loss = self.evaluate(valid_loader, loss_seg_fn, self.device)

            loss_seg_values.append(train_seg_loss)
            valid_seg_loss_values.append(valid_seg_loss)

            """ Saving the model """
            if valid_seg_loss < best_valid_loss:
                data_str = f"Valid loss improved from {best_valid_loss:2.4f} to {valid_seg_loss:2.4f}. Saving checkpoint: {self.checkpoint_path}"
                print(data_str)

                best_valid_loss = valid_seg_loss
                torch.save(self.model.state_dict(), self.checkpoint_path)

            scheduler_seg.step(valid_seg_loss)
            end_time = time.time()
            epoch_mins, epoch_secs = epoch_time(start_time, end_time)

            data_str = f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n'
            data_str += f'\tTrain Seg. Loss: {train_seg_loss:2.4f}\n'
            data_str += f'\t Val. Seg. Loss: {valid_seg_loss:2.4f}\n'
            print(data_str)

        # for epoch in epocas:
        #     start_time = time.time()
        #     print(f"Iniciando época {epoch+1} de {self.num_epochs} - Classificação...")
        #     train_cla_loss = self.trainClass(train_loader, optimizer_class, loss_cla_fn, self.device)
        #     valid_cla_loss = self.evaluateClass(valid_loader, loss_cla_fn, self.device)

        #     loss_cla_values.append(train_cla_loss)
        #     valid_cla_loss_values.append(valid_cla_loss)

        #     """ Saving the model """
        #     if valid_cla_loss < best_valid_loss:
        #         data_str = f"Valid loss improved from {best_valid_loss:2.4f} to {valid_cla_loss:2.4f}. Saving checkpoint: {self.checkpoint_path}"
        #         print(data_str)

        #         best_valid_loss = valid_cla_loss
        #         torch.save(self.model.state_dict(), self.checkpoint_path)

        #     end_time = time.time()
        #     epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        #     data_str = f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n'
        #     data_str += f'\tTrain Cla. Loss: {train_cla_loss:2.4f}\n'
        #     data_str += f'\t Val. Cla. Loss: {valid_cla_loss:2.4f}\n'
        #     print(data_str)

        figura = plt.figure()
        figura.add_subplot(111)
        plt.plot(epocas, loss_seg_values, color='r', label='train seg loss')
        # plt.plot(epocas, loss_cla_values, color='g', label='train cla loss')
        plt.plot(epocas, valid_seg_loss_values, color='b', label='valid seg loss')
        # plt.plot(epocas, valid_cla_loss_values, color='y', label='valid cla loss')
        plt.title('Loss Comparison Segmentation and Classification')
        plt.ylabel('Loss')
        plt.xlabel('Epocas')
        plt.legend()

        os.makedirs(f"{self.base_results}fold/fold_{self.fold}/lossGraf/", exist_ok=True)

        plt.savefig(f'{self.base_results}fold/fold_{self.fold}/lossGraf/loss.png', dpi=200)

       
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