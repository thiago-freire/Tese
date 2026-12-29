import time
import os
import random
import shutil

import numpy as np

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

    def __init__(self, train, val, fold, scale, base_results, k, run_dir=None):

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

        # Melhor modelo no caminho original (usado pelo Tester)
        self.checkpoint_path = f"{self.base_results}pretrained_ckpt/checkpoint.pth"

        # Arquivos de retomada, separados por experimento
        self.run_dir = run_dir or f"{self.base_results}runs/fold_{fold}/"
        os.makedirs(self.run_dir, exist_ok=True)

    def _ponderar(self, preds, target, loss_fn) -> torch.Tensor:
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
              loss_fn: nn.Module, device: torch.device):#, scaler: GradScaler):
        
        epoch_loss = 0.0

        self.model.train()
        self.model.setSegmentation(True)

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, y, _ in tqdm(loader, desc="Training"):

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).transpose(1, 3)

            optimizer.zero_grad(set_to_none=True)

            # 2. Envolva o forward pass com autocast para usar FP16 onde for seguro
            # with torch.amp.autocast('cuda'):
                
            preds = self.net(x)
            loss = self._ponderar(preds, y, loss_fn)

            loss.backward()
            optimizer.step()

            # 3. Multiplica a loss pelo fator de escala e calcula os gradientes
            # scaler.scale(loss).backward()

            # 4. Desescala os gradientes e chama optimizer.step()
            # (Pula a atualização se detectar NaNs ou Infs)
            # scaler.step(optimizer)

            # 5. Atualiza o fator de escala para a próxima iteração
            # scaler.update()
            optimizer.zero_grad()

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

                preds = self.net(x)
                index = len(preds) - 1

                pred = preds[index]
                
                cup_pred, disc_pred = torch.split(pred, 1, dim=1)

                disc_pred = torch.sigmoid(disc_pred)
                cup_pred = torch.sigmoid(cup_pred)

                y = torch.concatenate([cup_pred, disc_pred], dim=1)

                y = (y > 0.5).long()
            
            self.model.setSegmentation(False)

            self.model.train()

            y = y.to(device)

            x = torch.concatenate([x,y], dim=1)

            optimizer.zero_grad()

            logits = self.net(x)

            loss = self._ponderar(logits, l.float().unsqueeze(1), loss_fn)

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
            for x, y, _ in tqdm(loader, desc="Validating"):

                x = x.to(device)
                y = y.to(device)

                y = y.transpose(1,3)

                vet_y_pred = self.net(x)

                loss = self._ponderar(vet_y_pred, y, loss_fn)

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

                preds = self.net(x)
                index = len(preds) - 1

                pred = preds[index]

                cup_pred, disc_pred = torch.split(pred, 1, dim=1)
                
                disc_pred = torch.sigmoid(disc_pred)
                cup_pred = torch.sigmoid(cup_pred)

                y = torch.concatenate([cup_pred, disc_pred], dim=1)
            
                self.model.setSegmentation(False)

                x = torch.concatenate([x,y], dim=1)

                logits = self.net(x)

                loss = self._ponderar(logits, l.float().unsqueeze(1), loss_fn)

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss

    def _loaders(self):
        """ Cria os loaders. O gerador é re-semeado a cada época. """
        n_gpus = max(1, torch.cuda.device_count())
        generator = torch.Generator()

        # persistent_workers=False: os workers são recriados a cada época,
        # com sementes que não dependem de o treino ter sido interrompido
        train_loader = DataLoader(
            dataset=self.train_set,
            batch_size=self.batch_size * n_gpus,
            shuffle=True,
            pin_memory=True,
            num_workers=12,
            drop_last=True,
            generator=generator
        )

        valid_loader = DataLoader(
            dataset=self.val_set,
            batch_size=self.batch_size * n_gpus,
            shuffle=False,
            pin_memory=True,
            num_workers=12
        )

        return train_loader, valid_loader, generator

    def _seed_epoch(self, seed: int, generator: torch.Generator):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)  # inclui as GPUs
        generator.manual_seed(seed)

    def _save(self, obj, path: str):
        """ Grava em arquivo temporário e renomeia: uma queda não corrompe o anterior. """
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _load_state(self, name: str, optimizers: list, schedulers: list):
        path = f"{self.run_dir}{name}_state.pth"
        if not os.path.exists(path):
            return None

        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        for obj, saved in zip(optimizers + schedulers, state["optimizers"] + state["schedulers"]):
            obj.load_state_dict(saved)

        print(f"Retomando '{name}' após a época {state['epoch']}")
        return state

    def _save_state(self, name: str, optimizers: list, schedulers: list, **info):
        info["model"] = self.model.state_dict()
        info["optimizers"] = [o.state_dict() for o in optimizers]
        info["schedulers"] = [s.state_dict() for s in schedulers]
        self._save(info, f"{self.run_dir}{name}_state.pth")

    def runSeg(self):

        self.model.setSegmentation(True)
        optimizer= torch.optim.Adam(self.model.segParameters(), lr=self.lr)
        scheduler = ReduceLROnPlateau(optimizer, 'min', patience=8, factor=0.1, threshold=0.01)
        
        # 1. Inicialize o GradScaler (use 'cuda' como dispositivo)
        # scaler = GradScaler(self.device.type, enabled=self.device.type=='cuda')

        loss_fn = DiceBCELoss(alfa=self.alfa_loss, alfa_class=self.alfa_class, num_classes=2)

        train_loader, valid_loader, generator = self._loaders()

        """ Training the model """
        best_valid_loss = float("inf")

        loss_values = []
        valid_loss_values = []
        epocas = range(1, self.num_epochs + 1)

        epocas_garph = []

        early_stopping_counter = 20

        start_epoch = 1
        state = self._load_state("seg", [optimizer], [scheduler])
        if state:
            best_valid_loss = state["best_valid_loss"]
            early_stopping_counter = state["counter"]
            loss_values = state["loss_values"]
            valid_loss_values = state["valid_loss_values"]
            epocas_garph = state["epochs_done"]
            start_epoch = state["epoch"] + 1
            if early_stopping_counter == 0:
                start_epoch = self.num_epochs + 1  # já parou por early stopping
        epocas = range(start_epoch, self.num_epochs + 1)

        print("Iniciando Treinamento...")
        for epoch in epocas:

            self._seed_epoch(42 + epoch, generator)

            start_time = time.time()
            
            print(f"Iniciando época {epoch} de {self.num_epochs} - Segmentação...")

            train_loss = self.train(train_loader, optimizer, loss_fn, self.device)#, scaler=scaler)

            valid_loss = self.evaluate(valid_loader, loss_fn, self.device)

            loss_values.append(train_loss)
            valid_loss_values.append(valid_loss)

            epocas_garph.append(epoch)

            """ Saving the model """
            if valid_loss < best_valid_loss:
                data_str = f"Valid loss improved from {best_valid_loss:2.4f} to {valid_loss:2.4f}. Saving checkpoint: {self.run_dir}best_seg.pth"
                print(data_str)

                early_stopping_counter = 20

                best_valid_loss = valid_loss
                self._save(self.model.state_dict(), f"{self.run_dir}best_seg.pth")
            else:
                early_stopping_counter -= 1

            scheduler.step(valid_loss)
            self._save_state("seg", [optimizer], [scheduler], epoch=epoch,
                             best_valid_loss=best_valid_loss, counter=early_stopping_counter,
                             loss_values=loss_values, valid_loss_values=valid_loss_values,
                             epochs_done=epocas_garph)

            if early_stopping_counter == 0:
                print("Early stopping triggered. Stopping training.")
                break

            end_time = time.time()
            epoch_mins, epoch_secs = epoch_time(start_time, end_time)

            data_str = f'Epoch: {epoch:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\tLearningRate: {scheduler.optimizer.param_groups[0]["lr"]}\n'
            data_str += f'\tTrain Seg. Loss: {train_loss:2.4f}\n'
            data_str += f'\t Val. Seg. Loss: {valid_loss:2.4f}\n'
            print(data_str)

        figura = plt.figure()
        figura.add_subplot(111)
        plt.plot(epocas_garph, loss_values, color='r', label='train seg loss')
        plt.plot(epocas_garph, valid_loss_values, color='b', label='valid seg loss')
        plt.title('Loss Comparison Segmentation and Classification')
        plt.ylabel('Loss')
        plt.xlabel('Epocas')
        plt.legend()

        os.makedirs(f"{self.base_results}fold/fold_{self.fold}/lossGraf/", exist_ok=True)

        plt.savefig(f'{self.base_results}fold/fold_{self.fold}/lossGraf/loss_segmentation.png', dpi=200)

    def run(self):
    
            self.model.setSegmentation(False)
            optimizer_class = torch.optim.Adam(self.model.classParameters(), lr=self.lr)
            scheduler_class = ReduceLROnPlateau(optimizer_class, 'min', patience=8, factor=0.1)
    
            self.model.setSegmentation(True)
            optimizer_seg = torch.optim.Adam(self.model.segParameters(), lr=self.lr)
            scheduler_seg = ReduceLROnPlateau(optimizer_seg, 'min', patience=8, factor=0.1, threshold=0.01)
            
            # 1. Inicialize o GradScaler (use 'cuda' como dispositivo)    
    
            loss_seg_fn = DiceBCELoss(alfa=self.alfa_loss, alfa_class=self.alfa_class, num_classes=2)
            loss_cla_fn = nn.BCEWithLogitsLoss(reduction='mean')
    
            train_loader, valid_loader, generator = self._loaders()

            """ Training the model """
            best_valid_seg_loss = float("inf")
            best_valid_cla_loss = float("inf")
    
            loss_seg_values = []
            loss_cla_values = []
            valid_seg_loss_values = []
            valid_cla_loss_values = []
            epocas = range(1, self.num_epochs + 1)

            epocas_garph = []

            early_stopping_counter = 20
    
            optimizers = [optimizer_seg, optimizer_class]
            schedulers = [scheduler_seg, scheduler_class]

            start_epoch = 1
            state = self._load_state("global", optimizers, schedulers)
            if state:
                best_valid_seg_loss = state["best_valid_seg_loss"]
                best_valid_cla_loss = state["best_valid_cla_loss"]
                early_stopping_counter = state["counter"]
                loss_seg_values, loss_cla_values, valid_seg_loss_values, valid_cla_loss_values = state["history"]
                epocas_garph = state["epochs_done"]
                start_epoch = state["epoch"] + 1
                if early_stopping_counter == 0:
                    start_epoch = self.num_epochs + 1  # já parou por early stopping
            elif os.path.exists(f"{self.run_dir}best_seg.pth"):
                # Início desta fase: parte do melhor modelo do runSeg
                self.model.load_state_dict(torch.load(f"{self.run_dir}best_seg.pth", map_location=self.device, weights_only=False))
            epocas = range(start_epoch, self.num_epochs + 1)

            print("Iniciando Treinamento...")
            for epoch in epocas:

                self._seed_epoch(1042 + epoch, generator)

                self.model.setSegmentation(True)
                start_time = time.time()
                
                print(f"Iniciando época {epoch} de {self.num_epochs} - Segmentação...")
                train_seg_loss = self.train(train_loader, optimizer_seg, loss_seg_fn, self.device)
                valid_seg_loss = self.evaluate(valid_loader, loss_seg_fn, self.device)
    
                loss_seg_values.append(train_seg_loss)
                valid_seg_loss_values.append(valid_seg_loss)

                self.model.setSegmentation(False)

                print(f"Iniciando época {epoch} de {self.num_epochs} - Classificação...")
                train_cla_loss = self.trainClass(train_loader, optimizer_class, loss_cla_fn, self.device)
                valid_cla_loss = self.evaluateClass(valid_loader, loss_cla_fn, self.device)
    
                loss_cla_values.append(train_cla_loss)
                valid_cla_loss_values.append(valid_cla_loss)

                epocas_garph.append(epoch)
    
                """ Saving the model """
                if (valid_seg_loss/best_valid_seg_loss) <= 1.1 and valid_cla_loss < best_valid_cla_loss:
                    data_str = f"Valid loss improved from {best_valid_seg_loss:2.4f} to {valid_seg_loss:2.4f} and {best_valid_cla_loss:2.4f} to {valid_cla_loss:2.4f}. Saving checkpoint: {self.run_dir}best_global.pth"
                    print(data_str)
    
                    early_stopping_counter = 20
    
                    if valid_seg_loss < best_valid_seg_loss:
                        best_valid_seg_loss = valid_seg_loss

                    best_valid_cla_loss = valid_cla_loss
                    self._save(self.model.state_dict(), f"{self.run_dir}best_global.pth")
                else:
                    early_stopping_counter -= 1
    
                scheduler_seg.step(valid_seg_loss)
                scheduler_class.step(valid_cla_loss)
                self._save_state("global", optimizers, schedulers, epoch=epoch,
                                 best_valid_seg_loss=best_valid_seg_loss,
                                 best_valid_cla_loss=best_valid_cla_loss,
                                 counter=early_stopping_counter,
                                 history=[loss_seg_values, loss_cla_values,
                                          valid_seg_loss_values, valid_cla_loss_values],
                                 epochs_done=epocas_garph)

                if early_stopping_counter == 0:
                    print("Early stopping triggered. Stopping training.")
                    break
                end_time = time.time()
                epoch_mins, epoch_secs = epoch_time(start_time, end_time)
    
                data_str = f'Epoch: {epoch:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\tLearningRate: {scheduler_class.optimizer.param_groups[0]["lr"]}\n'
                data_str += f'\tTrain Seg. Loss: {train_seg_loss:2.4f}\n'
                data_str += f'\t Val. Seg. Loss: {valid_seg_loss:2.4f}\n'
                data_str += f'\tTrain Cla. Loss: {train_cla_loss:2.4f}\n'
                data_str += f'\t Val. Cla. Loss: {valid_cla_loss:2.4f}\n'
                print(data_str)
    
            # Publica o melhor modelo deste experimento para o Tester
            if os.path.exists(f"{self.run_dir}best_global.pth"):
                shutil.copyfile(f"{self.run_dir}best_global.pth", self.checkpoint_path)

            figura = plt.figure()
            figura.add_subplot(111)
            plt.plot(epocas_garph, loss_seg_values, color='r', label='train seg loss')
            plt.plot(epocas_garph, loss_cla_values, color='g', label='train cla loss')
            plt.plot(epocas_garph, valid_seg_loss_values, color='b', label='valid seg loss')
            plt.plot(epocas_garph, valid_cla_loss_values, color='y', label='valid cla loss')
            plt.title('Loss Comparison Segmentation and Classification')
            plt.ylabel('Loss')
            plt.xlabel('Epocas')
            plt.legend()
    
            os.makedirs(f"{self.base_results}fold/fold_{self.fold}/lossGraf/", exist_ok=True)
    
            plt.savefig(f'{self.base_results}fold/fold_{self.fold}/lossGraf/loss_global.png', dpi=200)
       
if __name__ == '__main__':

    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/"
        base_results = "/backup/thiago.freire/results/cascade/"
    else:
        base = "D:\\Datasets\\croped\\"
        base_results = "D:\\Documentos\\results\\tese\\"
        
    refuge = f"{base}REFUGE"
    origa = f"{base}ORIGA"
    drishti = f"{base}Drishti-GS"

    origa_paths, refuge_paths, drishti_paths = loadData(Origa_path=origa, Refuge_path=refuge, Drishti_path=drishti)

    train, test = train_test_split(origa_paths, test_size=0.2)

    batch_size = 16
    epochs = 2
    lr = 1e-3
    # base_results = "C:\\Projetos\\Timm_Testes\\"

    trainer = Trainer(train, test, 7, scale=1, base_results=base_results, k=2)
    trainer.setHyperParam(lr=lr, batch_size=batch_size, epochs=epochs, alfa_loss = 0.61, alfa_class = [2.4, 1.6])
    trainer.run()