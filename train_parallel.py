"""
Treinamento do DualAttentResnet com suporte a:
  - processo único (python train.py)
  - várias GPUs em uma máquina (torchrun --nproc_per_node=N train.py)
  - várias máquinas (torchrun --nnodes=M --node_rank=... --master_addr=... train.py)

Convenções:
  - self.model : módulo original (setSegmentation, state_dict, eval/train, optimizer)
  - self.net   : wrapper DDP, usado APENAS no forward de treino (com backward)
  - Validação e blocos com torch.no_grad() usam self.model (sem sincronização).
"""
import argparse
import os
import time
from datetime import timedelta

import matplotlib
matplotlib.use("Agg")  # backend sem janela (servidores / nós remotos)
import matplotlib.pyplot as plt

import torch
import torch.distributed as dist
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from tqdm import tqdm

from data import DriveDataset
from loss import DiceBCELoss, DiceBCELossSigmoid, JaccardBCELossSigmoid  # noqa: F401
# from model import Unet
# from matchShapeLoss import MatchShapeLoss
# from resnet_model import ResUnet
from dual_resnet_attention import DualAttentResnet
from utils import loadData, seeding, epoch_time


# ----------------------------------------------------------------------------
# Utilidades de treinamento distribuído
# ----------------------------------------------------------------------------
def setup_distributed(timeout_minutes: int = 30):
    """
    Inicializa o grupo de processos se o script foi lançado via torchrun.
    Retorna (rank, local_rank, world_size). Sem torchrun -> (0, 0, 1).
    """
    if "RANK" not in os.environ:
        return 0, 0, 1

    # NCCL não existe no Windows -> gloo. Todos os nós DEVEM usar o mesmo backend.
    backend = "nccl" if (torch.cuda.is_available() and os.name == "posix") else "gloo"
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if torch.cuda.is_available():
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} mas só há {torch.cuda.device_count()} GPU(s) "
                f"nesta máquina. Verifique --nproc_per_node."
            )
        torch.cuda.set_device(local_rank)

    dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))
    return dist.get_rank(), local_rank, dist.get_world_size()


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ----------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------
class Trainer():

    def __init__(self, train, val, base, fold, scale, base_results, k,
                 rank=0, local_rank=0, world_size=1,
                 num_workers=4, sync_bn=False):

        self.fold = fold
        self.base_results = base_results
        self.k = k
        self.base = base
        self.num_workers = num_workers

        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_main = (rank == 0)
        self.distributed = world_size > 1

        """ Seeding (mesmo seed em todos os ranks; o DDP ainda faz broadcast dos pesos do rank 0) """
        seeding(42)

        self.model = DualAttentResnet(self.k)

        """ Dataset """
        self.train_set = DriveDataset(train, scale)
        self.val_set = DriveDataset(val, scale)

        if self.is_main:
            print(f"Dataset Size:\nTrain: {self.train_set.n_samples} - "
                  f"Valid: {self.val_set.n_samples}\n")

        """ Dispositivo """
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{local_rank}")
        else:
            self.device = torch.device("cpu")

        if self.is_main:
            print(f"Select device {self.device} | world_size={world_size}")

        self.model = self.model.to(self.device)

        # BatchNorm sincronizado entre GPUs (útil com batch por GPU pequeno; exige CUDA)
        if self.distributed and sync_bn and self.device.type == "cuda":
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

        """ Wrapper DDP """
        if self.distributed:
            self.net = DDP(
                self.model,
                device_ids=[local_rank] if self.device.type == "cuda" else None,
                # setSegmentation alterna ramos do modelo: parte dos parâmetros
                # não recebe gradiente em cada modo.
                find_unused_parameters=True,
            )
        else:
            self.net = self.model

        """ Checkpoint """
        if self.is_main:
            os.makedirs(f"{self.base_results}pretrained_ckpt/", exist_ok=True)
        self.checkpoint_path = f"{self.base_results}pretrained_ckpt/checkpoint.pth"

    # ------------------------------------------------------------------
    def setHyperParam(self, lr, batch_size, epochs, alfa_loss, alfa_class):
        """ Hyperparameters. batch_size é POR GPU (batch efetivo = batch_size * world_size). """
        self.lr = lr
        self.batch_size = batch_size
        self.num_epochs = epochs
        self.alfa_loss = alfa_loss
        self.alfa_class = alfa_class

        self.model.setSegmentation(True)

        if self.is_main:
            summary(self.model, (self.batch_size, 3, 256, 256), device=self.device, depth=4)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _pesos(self):
        """ Pesos (softmax crescente) das k saídas do modelo. """
        fator = 0.3
        return torch.softmax(
            torch.FloatTensor([(i + 1) * fator for i in range(self.k)]), dim=0
        ).tolist()

    def reduce_mean(self, value: float) -> float:
        """ Média de um escalar entre todos os processos. Deve ser chamado por TODOS os ranks. """
        if not self.distributed:
            return value
        t = torch.tensor(value, device=self.device, dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return (t / self.world_size).item()

    def _bar(self, loader, **kwargs):
        """ tqdm apenas no rank 0. """
        return tqdm(loader, disable=not self.is_main, **kwargs)

    def _log(self, msg):
        if self.is_main:
            print(msg)

    def load_checkpoint(self, path=None):
        """ Carrega o state_dict (sem prefixo 'module.') em todos os ranks. """
        path = path or self.checkpoint_path
        if os.path.exists(path):
            state = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state)
            self._log(f"Checkpoint carregado de {path}")
        else:
            self._log(f"Checkpoint não encontrado em {path}; iniciando do zero.")

    # ------------------------------------------------------------------
    # Treino / validação - segmentação
    # ------------------------------------------------------------------
    def train(self, loader: DataLoader, optimizer: torch.optim.Adam,
              loss_fn: nn.Module, device: torch.device, scaler: GradScaler):

        epoch_loss = 0.0

        self.model.train()
        self.model.setSegmentation(True)

        self._log(f"Treinando com {len(loader)} mini-batchs")

        for x, y, _ in self._bar(loader):

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            y = y.transpose(1, 3)

            optimizer.zero_grad()

            vet = self._pesos()

            vet_y_pred = self.net(x)          # <- DDP

            y_pred = vet_y_pred.pop(0)
            peso = vet.pop(0)

            loss = loss_fn(y_pred, y) * peso

            for y_pred in vet_y_pred:
                peso = vet.pop(0)
                loss += loss_fn(y_pred, y) * peso

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

        return epoch_loss / len(loader)

    def evaluate(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):

        epoch_loss = 0.0

        self.model.setSegmentation(True)
        self.model.eval()

        self._log(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            for x, y, _ in self._bar(loader):

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                y = y.transpose(1, 3)

                vet = self._pesos()

                vet_y_pred = self.model(x)    # <- módulo original (sem sincronização)

                y_pred = vet_y_pred.pop(0)
                peso = vet.pop(0)

                loss = loss_fn(y_pred, y) * peso

                for y_pred in vet_y_pred:
                    peso = vet.pop(0)
                    loss += loss_fn(y_pred, y) * peso

                epoch_loss += loss.item()

        return epoch_loss / len(loader)

    # ------------------------------------------------------------------
    # Treino / validação - (opcional) segmentação com entrada concatenada
    # ------------------------------------------------------------------
    def trainSeg(self, loader: DataLoader, optimizer: torch.optim.Adam,
                 loss_fn: nn.Module, device: torch.device):

        epoch_loss = 0.0

        self.model.setSegmentation(False)

        self._log(f"Treinando com {len(loader)} mini-batchs")

        for x, y, l in self._bar(loader):

            self.model.train()

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            l = l.to(device, non_blocking=True)

            y = y.transpose(1, 3)

            total = torch.concatenate([x, y], dim=1)

            optimizer.zero_grad()

            vet = self._pesos()

            vet_y_pred = self.net(total)      # <- DDP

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

        return epoch_loss / len(loader)

    def evaluateSeg(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):

        epoch_loss = 0.0

        self.model.setSegmentation(False)
        self.model.eval()

        self._log(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            for x, y, l in self._bar(loader):

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                l = l.to(device, non_blocking=True)

                y = y.transpose(1, 3)

                total = torch.concatenate([x, y], dim=1)

                vet = self._pesos()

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

        return epoch_loss / len(loader)

    # ------------------------------------------------------------------
    # Treino / validação - classificação
    # ------------------------------------------------------------------
    def _mascaras_preditas(self, x):
        """ Roda o modelo em modo segmentação (sem gradiente) e monta a entrada [cup, disc]. """
        self.model.setSegmentation(True)

        vet_pred_y = self.model(x)
        pred_y = vet_pred_y[len(vet_pred_y) - 1]

        y_disc_pred = torch.sigmoid(pred_y[0].squeeze())
        y_cup_pred = torch.sigmoid(pred_y[1].squeeze())

        y_disc_pred = y_disc_pred.reshape(y_disc_pred.shape[0], 1,
                                          y_disc_pred.shape[1], y_disc_pred.shape[2])
        y_cup_pred = y_cup_pred.reshape(y_cup_pred.shape[0], 1,
                                        y_cup_pred.shape[1], y_cup_pred.shape[2])

        return torch.concatenate([y_cup_pred, y_disc_pred], dim=1)

    def trainClass(self, loader: DataLoader, optimizer: torch.optim.Adam,
                   loss_fn: nn.Module, device: torch.device):

        epoch_loss = 0.0

        self._log(f"Treinando com {len(loader)} mini-batchs")

        for x, _, l in self._bar(loader, desc="Training"):

            x = x.to(device, non_blocking=True)
            l = l.to(device, non_blocking=True)

            self.model.eval()
            with torch.no_grad():
                y = self._mascaras_preditas(x)          # <- módulo original

            self.model.setSegmentation(False)
            self.model.train()

            y = y.to(device)

            total = torch.concatenate([x, y], dim=1)

            optimizer.zero_grad()

            vet = self._pesos()

            vet_y_pred = self.net(total)                # <- DDP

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

        return epoch_loss / len(loader)

    def evaluateClass(self, loader: DataLoader, loss_fn: nn.Module, device: torch.device):

        epoch_loss = 0.0

        self.model.eval()

        self._log(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            for x, _, l in self._bar(loader, desc="Validating"):

                x = x.to(device, non_blocking=True)
                l = l.to(device, non_blocking=True)

                y = self._mascaras_preditas(x)

                self.model.setSegmentation(False)

                total = torch.concatenate([x, y], dim=1)

                vet = self._pesos()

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

        return epoch_loss / len(loader)

    # ------------------------------------------------------------------
    # Loop principal
    # ------------------------------------------------------------------
    def run(self, resume=False):

        self.model.setSegmentation(False)
        optimizer_class = torch.optim.Adam(self.model.parameters(), lr=self.lr * 10)  # noqa: F841

        self.model.setSegmentation(True)
        optimizer_seg = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # scheduler = ReduceLROnPlateau(optimizer_seg, 'min', patience=8, factor=0.1)
        scaler = GradScaler("cuda", enabled=(self.device.type == "cuda"))

        # loss_seg_fn = DiceBCELossSigmoid(alfa=self.alfa_loss)
        loss_seg_fn = DiceBCELoss(alfa=self.alfa_loss, alfa_class=self.alfa_class, num_classes=2)
        loss_cla_fn = nn.BCELoss(reduction="mean")  # noqa: F841

        if resume:
            self.load_checkpoint()

        """ DataLoaders """
        pin = (self.device.type == "cuda")

        if self.distributed:
            self.train_sampler = DistributedSampler(
                self.train_set, num_replicas=self.world_size, rank=self.rank, shuffle=True)
            self.val_sampler = DistributedSampler(
                self.val_set, num_replicas=self.world_size, rank=self.rank, shuffle=False)
        else:
            self.train_sampler = None
            self.val_sampler = None

        train_loader = DataLoader(
            dataset=self.train_set,
            batch_size=self.batch_size,
            shuffle=(self.train_sampler is None),   # shuffle e sampler são mutuamente exclusivos
            sampler=self.train_sampler,
            num_workers=self.num_workers,           # é POR processo
            pin_memory=pin,
            drop_last=self.distributed,             # todos os ranks com o mesmo nº de batches
            persistent_workers=self.num_workers > 0,
        )

        valid_loader = DataLoader(
            dataset=self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.val_sampler,
            num_workers=self.num_workers,
            pin_memory=pin,
            persistent_workers=self.num_workers > 0,
        )

        """ Training the model """
        best_valid_loss = float("inf")

        loss_seg_values = []
        loss_cla_values = []  # noqa: F841
        valid_seg_loss_values = []
        valid_cla_loss_values = []  # noqa: F841
        epocas = range(self.num_epochs)

        self._log("Iniciando Treinamento...")
        for epoch in epocas:
            start_time = time.time()

            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)   # muda o shuffle a cada época

            self._log(f"Iniciando época {epoch + 1} de {self.num_epochs} - Segmentação...")
            train_seg_loss = self.train(train_loader, optimizer_seg, loss_seg_fn, self.device, scaler)
            valid_seg_loss = self.evaluate(valid_loader, loss_seg_fn, self.device)

            # média entre todos os processos (agora igual em todos os ranks)
            train_seg_loss = self.reduce_mean(train_seg_loss)
            valid_seg_loss = self.reduce_mean(valid_seg_loss)

            loss_seg_values.append(train_seg_loss)
            valid_seg_loss_values.append(valid_seg_loss)

            """ Saving the model (somente rank 0) """
            if valid_seg_loss < best_valid_loss:
                if self.is_main:
                    print(f"Valid loss improved from {best_valid_loss:2.4f} to {valid_seg_loss:2.4f}. "
                          f"Saving checkpoint: {self.checkpoint_path}")
                    torch.save(self.model.state_dict(), self.checkpoint_path)  # sem prefixo 'module.'
                best_valid_loss = valid_seg_loss

            # scheduler.step(valid_seg_loss)
            end_time = time.time()
            epoch_mins, epoch_secs = epoch_time(start_time, end_time)

            data_str = f"Epoch: {epoch + 1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n"
            data_str += f"\tTrain Seg. Loss: {train_seg_loss:2.4f}\n"
            data_str += f"\t Val. Seg. Loss: {valid_seg_loss:2.4f}\n"
            self._log(data_str)

        # Fase de classificação (desativada, igual ao original). Para ativar, use:
        #   train_cla_loss = self.trainClass(train_loader, optimizer_class, loss_cla_fn, self.device)
        #   valid_cla_loss = self.evaluateClass(valid_loader, loss_cla_fn, self.device)
        #   train_cla_loss = self.reduce_mean(train_cla_loss)
        #   valid_cla_loss = self.reduce_mean(valid_cla_loss)

        """ Gráfico (somente rank 0) """
        if self.is_main:
            figura = plt.figure()
            figura.add_subplot(111)
            plt.plot(epocas, loss_seg_values, color="r", label="train seg loss")
            # plt.plot(epocas, loss_cla_values, color='g', label='train cla loss')
            plt.plot(epocas, valid_seg_loss_values, color="b", label="valid seg loss")
            # plt.plot(epocas, valid_cla_loss_values, color='y', label='valid cla loss')
            plt.title("Loss Comparison Segmentation and Classification")
            plt.ylabel("Loss")
            plt.xlabel("Epocas")
            plt.legend()

            graf_dir = f"{self.base_results}fold/fold_{self.fold}/lossGraf/"
            os.makedirs(graf_dir, exist_ok=True)
            plt.savefig(f"{graf_dir}loss.png", dpi=200)
            plt.close(figura)

        # garante que nenhum rank saia antes do fim do rank 0
        if self.distributed:
            dist.barrier()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=5, help="batch POR GPU")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--scale-lr", action="store_true",
                   help="multiplica o lr pelo world_size (batch efetivo maior)")
    p.add_argument("--alfa-loss", type=float, default=0.61)
    p.add_argument("--alfa-class", type=float, default=0.4)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4, help="workers POR processo")
    p.add_argument("--sync-bn", action="store_true", help="SyncBatchNorm (exige CUDA)")
    p.add_argument("--resume", action="store_true", help="retoma do checkpoint")
    p.add_argument("--timeout-min", type=int, default=30,
                   help="timeout do init_process_group (minutos)")
    return p.parse_args()


if __name__ == "__main__":

    args = parse_args()

    rank, local_rank, world_size = setup_distributed(timeout_minutes=args.timeout_min)

    try:
        if os.name == "posix":
            base = "/backup/thiago.freire/Dataset/"
            base_results = "/backup/thiago.freire/results/cascade/"
        else:
            base = "C:\\Projetos\\Datasets\\thiago.freire\\"
            base_results = "E:\\results\\double_back_decoder\\"

        refuge = f"{base}REFUGE/other"
        origa = f"{base}ORIGA/"

        # IMPORTANTE: loadData deve devolver a MESMA lista, na MESMA ordem, em todos os nós.
        # Se o sistema de arquivos puder devolver ordens diferentes, ordene dentro de loadData.
        origa_paths, refuge_paths = loadData(Origa_path=origa, Refuge_path=refuge)

        # random_state fixo: todos os processos precisam do mesmo split
        train, test = train_test_split(origa_paths, test_size=0.2, random_state=42)

        lr = args.lr * world_size if args.scale_lr else args.lr

        trainer = Trainer(train, test, base=0, fold=0, scale=1,
                          base_results=base_results, k=args.k,
                          rank=rank, local_rank=local_rank, world_size=world_size,
                          num_workers=args.num_workers, sync_bn=args.sync_bn)
        trainer.setHyperParam(lr=lr, batch_size=args.batch_size, epochs=args.epochs,
                              alfa_loss=args.alfa_loss, alfa_class=args.alfa_class)
        trainer.run(resume=args.resume)

    finally:
        cleanup_distributed()