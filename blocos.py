import torch
import torch.nn as nn

class SimAM(nn.Module):
    
    def __init__(self, e_lambda = 1e-4):
        super(SimAM, self).__init__()

        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def __repr__(self):
        s = self.__class__.__name__ + '('
        s += ('lambda=%f)' % self.e_lambda)
        return s

    @staticmethod
    def get_module_name():
        return "SimAM"

    def forward(self, x: torch.Tensor):

        b, c, h, w = x.size()
        
        n = w * h - 1

        x_minus_mu_square = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2,3], keepdim=True) / n + self.e_lambda)) + 0.5

        return x * self.activaton(y)

class ResBlockUP(nn.Module):

    def __init__(self, in_c, out_c, skip):
        super(ResBlockUP, self).__init__()

        self.conv1 = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.bn1 = nn.BatchNorm2d(out_c)
        
        self.conv2 = nn.Conv2d(out_c*2, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.upsample = nn.Sequential(nn.Upsample(mode='bilinear', scale_factor=2), 
                                      nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False))
        
        self.relu = nn.ReLU(inplace=True)

        self.hasSkip = skip


        if skip:
            self.skipBlock = SimAM()

    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        identity = self.upsample(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        if self.hasSkip:
            skip = self.skipBlock(skip)

        out = torch.cat([out, skip], axis=1)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        
        return out

class ConvBlockUP(nn.Module):

    def __init__(self, in_c, out_c, skip):
        super(ConvBlockUP, self).__init__()

        self.conv1 = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.bn1 = nn.BatchNorm2d(out_c)
        
        self.conv2 = nn.Conv2d(out_c*2, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)        
        self.relu = nn.ReLU(inplace=True)

        self.hasSkip = skip


        if skip:
            self.skipBlock = SimAM()

    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        if self.hasSkip:
            skip = self.skipBlock(skip)

        out = torch.cat([out, skip], axis=1)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = self.relu(out)
        
        return out

class ResBlockUPAT(nn.Module):

    def __init__(self, in_c, out_c, skip):
        super(ResBlockUPAT, self).__init__()

        self.in_c = in_c
        self.out_c = out_c

        self.conv1 = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.bn1 = nn.BatchNorm2d(out_c)
        
        self.conv2 = nn.Conv2d(out_c*2, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.upsample = nn.Sequential(nn.Upsample(mode='bilinear', scale_factor=2), 
                                      nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False))
        self.at = SimAM()
        self.relu = nn.ReLU(inplace=True)

        self.hasSkip = skip

        if skip:
            self.skipBlock = SimAM()

    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        identity = self.upsample(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        if self.hasSkip:
            skip = self.skipBlock(skip)

        out = torch.cat([out, skip], axis=1)
        
        out = self.conv2(out)
        out = self.bn2(out)
        att = self.at(identity)
        out += att
        out = self.relu(out)
        
        return out

class DecorderBlock(nn.Module):

    def __init__(self, in_c, out_c):
        super().__init__()

        # self.deconvBlock = nn.ConvTranspose2d(in_c-out_c, in_c-out_c, kernel_size=2, stride=2, padding=0)
        # self.conv2 = nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        #                             nn.BatchNorm2d(out_c),
        #                             nn.ReLU())

    def forward(self, entrada: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.deconvBlock(entrada)
        x = torch.cat([x, skip], axis=1)
        x = self.conv2(x)

        return x

class LastDecorderBlock(nn.Module):

    def __init__(self, in_c, out_c):
        super().__init__()

        self.deconvBlock = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Sequential(nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                                    nn.BatchNorm2d(out_c),
                                    nn.ReLU())
        self.skipBlock = SimAM()

    def forward(self, entrada: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        
        skip = self.skipBlock(skip)

        x = torch.cat([entrada, skip], axis=1)
        x = self.deconvBlock(x)
        x = self.conv2(x)

        return x

class SegHEAD(nn.Module):

    def __init__(self, in_c, out_c, num_classes):
        super().__init__()

        self.deconvBlock = nn.ConvTranspose2d(in_c, in_c, kernel_size=2, stride=2, padding=0)
        self.conv1 = nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                                    nn.BatchNorm2d(out_c),
                                    nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(out_c, num_classes, kernel_size=1, padding=0),
                                    nn.BatchNorm2d(num_classes))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:        
        
        x = self.deconvBlock(x)
        x = self.conv1(x)
        x = self.conv2(x)

        return x

class UpsampleTranspose(nn.Module):

    def __init__(self, in_c, out_c, fator=2):
        super().__init__()

        self.block = nn.Sequential(nn.Upsample(scale_factor=fator, mode='bilinear'),
                                   SimAM(),
                                   nn.Conv2d(in_c, out_c, kernel_size=2, stride=2, padding=0))

    def forward(self, x):
        return self.block(x)    

class ClassifyBlock(nn.Module):

    def __init__(self, in_c):
        super().__init__()

        self.conv = nn.Sequential(nn.Conv2d(in_c, 128, kernel_size=1, padding=0),
                             nn.BatchNorm2d(128), nn.ReLU(),
                             nn.Conv2d(128, 32, kernel_size=1, padding=0),
                             nn.BatchNorm2d(32), nn.ReLU(), 
                             nn.AvgPool2d(kernel_size=(2,2)), nn.Flatten())

        self.at = SimAM()

        self.bloco_512 = nn.Linear(2048, 512)

        self.block = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 3))
        self.second = nn.Sequential(nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        out = self.at(x)
        out = self.conv(out)
        #comentar se imagem em 256x256
        out = self.bloco_512(out)
        out = self.block(out)
        out = self.second(torch.cat([out, y], dim=1))
        return out