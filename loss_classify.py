import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalBinaryCrossEntropyLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        """
        :param alpha: fator de equilíbrio entre classes
        :param gamma: fator de focalização para reduzir o impacto das amostras fáceis
        :param reduction: tipo de redução ('mean', 'sum', ou 'none')
        """
        super(FocalBinaryCrossEntropyLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor):

        # print(inputs)
        targets = torch.abs(targets)

        inputs = F.sigmoid(inputs)

        # inputs = torch.clamp(inputs, min=1e-7, max=1 - 1e-7)

        inputs = inputs.view(-1)
        targets = targets.view(-1)

        # Calcular BCE loss normal
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')

        # Calcular fator de modulação focal
        pt = torch.exp(-bce_loss)  # Probabilidade inversa da perda
        focal_factor = (1 - pt) ** self.gamma

        # Aplicar Focal Loss
        focal_bce_loss = self.alpha * focal_factor * bce_loss

        # Aplicar tipo de redução
        if self.reduction == 'mean':
            return focal_bce_loss.mean()
        elif self.reduction == 'sum':
            return focal_bce_loss.sum()
        else:
            return focal_bce_loss

# # Exemplo de uso
# criterion = FocalBinaryCrossEntropyLoss(alpha=1, gamma=2)
# inputs = torch.tensor([0.9, 0.2, 0.7, 0.1], dtype=torch.float32)
# targets = torch.tensor([1, 0, 1, 0], dtype=torch.float32)

# loss = criterion(inputs, targets)
# print(f"Focal BCE Loss: {loss.item()}")