import torch.nn as nn
import timm
import torch
from torchinfo import summary
from typing import List

from blocos import ClassifyBlock, ConvBlockUP, DecorderBlock, LastDecorderBlock, ResBlockUP, ResBlockUPAT, SegHEAD, UpsampleTranspose

SEG_KEYS = ("enc", "dec", "trans", "conv")

class DualAttentResnet(nn.Module):

    def __init__(self, k):
        super(DualAttentResnet, self).__init__()
        
        self.k = k

        self.m = nn.ModuleList()

        self.segmentation = True

        for _ in range(self.k-1):
            model = timm.create_model('resnet18', pretrained=True)

            model = list(model.children())

            e = nn.ModuleList()
            e.append(nn.Sequential(model[0], model[1], model[2], model[3]))
            e.append(model[4]) # x2
            e.append(model[5]) # x3
            e.append(model[6]) # x4
            e.append(model[7]) # x5

            t = nn.ModuleList()
            t1 = nn.ModuleList()
            t1.append(UpsampleTranspose(128, 32, 4))
            t1.append(UpsampleTranspose(256, 32, 8))
            t1.append(UpsampleTranspose(512, 32, 16))
            t.append(t1)
            t2 = nn.ModuleList()
            t2.append(UpsampleTranspose(128, 64, 4))
            t2.append(UpsampleTranspose(256, 64, 8))
            t2.append(UpsampleTranspose(512, 64, 16))
            t.append(t2)
            t3 = nn.ModuleList()
            t3.append(UpsampleTranspose(256, 128, 4))
            t3.append(UpsampleTranspose(512, 128, 8))
            t.append(t3)
            t.append(UpsampleTranspose(512, 256, 4))

            classify = ClassifyBlock(512)

            c = nn.ModuleList()
            c.append(nn.Conv2d(67, 3, kernel_size=3, padding=1))
            c.append(nn.Conv2d(224, 64, kernel_size=3, padding=1))
            c.append(nn.Conv2d(256, 64, kernel_size=3, padding=1))
            c.append(nn.Conv2d(384, 128, kernel_size=3, padding=1))
            c.append(nn.Conv2d(512, 256, kernel_size=3, padding=1))

            d = nn.ModuleList()
            # "NT", "C", "AT", "AT"
            d.append(ResBlockUP(512, 256, True))
            d.append(ConvBlockUP(256, 128, True))
            d.append(ResBlockUPAT(128, 64, True))
            d.append(LastDecorderBlock(128, 64))
            d.append(SegHEAD(64, 16, 2))

            # dc = nn.ModuleList()
            # dc.append(DecorderBlock(768, 256))
            # dc.append(DecorderBlock(384, 128))
            # dc.append(DecorderBlock(192, 64))
            # dc.append(LastDecorderBlock(128, 64))
            # dc.append(SegHEAD(64, 16, 1))

            self.m.append(nn.ModuleDict({'enc': e, 'class': classify, 'dec': d, 'trans': t, 'conv': c}))
        
        model = timm.create_model('resnet18', pretrained=True)

        model = list(model.children())

        e = nn.ModuleList()
        e.append(nn.Sequential(model[0], model[1], model[2], model[3]))
        e.append(model[4]) # x2
        e.append(model[5]) # x3
        e.append(model[6]) # x4
        e.append(model[7]) # x5

        t = nn.ModuleList()
        t1 = nn.ModuleList()
        t1.append(UpsampleTranspose(128, 32, 4))
        t1.append(UpsampleTranspose(256, 32, 8))
        t1.append(UpsampleTranspose(512, 32, 16))
        t.append(t1)
        t2 = nn.ModuleList()
        t2.append(UpsampleTranspose(128, 64, 4))
        t2.append(UpsampleTranspose(256, 64, 8))
        t2.append(UpsampleTranspose(512, 64, 16))
        t.append(t2)
        t3 = nn.ModuleList()
        t3.append(UpsampleTranspose(256, 128, 4))
        t3.append(UpsampleTranspose(512, 128, 8))
        t.append(t3)
        t.append(UpsampleTranspose(512, 256, 4))

        c = nn.ModuleList()
        c.append(nn.Conv2d(67, 3, kernel_size=1, padding=0))
        c.append(nn.Conv2d(224, 64, kernel_size=1, padding=0))
        c.append(nn.Conv2d(256, 64, kernel_size=1, padding=0))
        c.append(nn.Conv2d(384, 128, kernel_size=1, padding=0))
        c.append(nn.Conv2d(512, 256, kernel_size=1, padding=0))

        classify = ClassifyBlock(512)

        d = nn.ModuleList()
        d.append(ResBlockUP(512, 256, True))
        d.append(ResBlockUPAT(256, 128, True))
        d.append(ResBlockUPAT(128, 64, True))
        d.append(LastDecorderBlock(128, 64))
        d.append(SegHEAD(64, 16, 2))

        # dc = nn.ModuleList()
        # dc.append(DecorderBlock(768, 256))
        # dc.append(DecorderBlock(384, 128))
        # dc.append(DecorderBlock(192, 64))
        # dc.append(LastDecorderBlock(128, 64))
        # dc.append(SegHEAD(64, 16, 1))

        # self.m.append(nn.ModuleDict({'enc': e, 'class': classify, 'dec_disc': dd, 'dec_cup': dc, 'trans': t, 'conv': c}))
        self.m.append(nn.ModuleDict({'enc': e, 'class': classify, 'dec': d, 'trans': t, 'conv': c}))

    def segParameters(self):
        return [p for net in self.m for k in SEG_KEYS for p in net[k].parameters()]

    def classParameters(self):
        return [p for net in self.m for p in net["class"].parameters()]

    def getK(self) -> int:
        return self.k

    def getLayer(self) -> List[nn.Module]:

        lista = []
        for item in self.m:
            lista.append({'enc': item['enc'][4]})

        return lista

    def viewFreeze(self):

        for name, param in self.m.named_parameters():
            if param.requires_grad:
                print(f"Trainable layer: {name}")

    def setSegmentation(self, flag: bool):

        self.segmentation = flag

        for net in self.m:
            for key, module in net.items():
                trainable = (key != "class") if flag else (key in ("class", "enc"))
                for p in module.parameters():
                    p.requires_grad = trainable

    def __calculeMeasures(self, y: torch.Tensor):

        y1 = torch.sum(y, dim=2)
        y1, _ = y1.max(dim=2)
        y1 = y1[:,1]/y1[:,0]

        y2 = torch.sum(y, dim=3)
        y2, _ = y2.max(dim=2)
        y2 = y2[:,1]/y2[:,0]

        y3 = torch.sum(y, dim=2)
        y3 = y3.sum(dim=2)
        y3 = y3[:,1]/y3[:,0]

        return torch.concatenate([y1.unsqueeze(1), y2.unsqueeze(1), y3.unsqueeze(1)], dim=1)

    def __forwardClass(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        outVet = []
        frist = True

        y = self.__calculeMeasures(y)

        for net in self.m:
            
            out1 = net['enc'][0](x) # STEM

            if not frist :
                a1 = net['trans'][0][0](cat3)
                a2 = net['trans'][0][1](cat4)
                a3 = net['trans'][0][2](cat5)

                out2 = torch.cat([out1, cat2, a1, a2, a3], dim=1) # x2
                out2 = net['conv'][1](out2)
            else:
                out2 = out1

            out2 = net['enc'][1](out2)

            if not frist :
                a1 = net['trans'][1][0](cat3)
                a2 = net['trans'][1][1](cat4)
                a3 = net['trans'][1][2](cat5)

                out3 = torch.cat([out2, a1, a2, a3], dim=1) # x3
                out3 = net['conv'][2](out3)
            else:
                out3 = out2

            out3 = net['enc'][2](out3)

            if not frist :
                a1 = net['trans'][2][0](cat4)
                a2 = net['trans'][2][1](cat5)

                out4 = torch.cat([out3, a1, a2], dim=1) # x4
                out4 = net['conv'][3](out4)
            else:
                out4 = out3
            
            out4 = net['enc'][3](out4)

            if not frist:

                a1 = net['trans'][3](cat5)

                out5 = torch.cat([out4, a1], dim=1) # x5
                out5 = net['conv'][4](out5)
            else:
                out5 = out4

            out5 = net['enc'][4](out5)

            
            cat2 = out2
            cat3 = out3
            cat4 = out4
            cat5 = out5

            frist = False

            classify = net['class'](out5, y)

            outVet.append(classify)

        return outVet

    def __forwardSeg(self, x: torch.Tensor) -> List[torch.Tensor]:

        outVet = []
        frist = True

        for net in self.m:
            
            out1 = net['enc'][0](x) # STEM

            if not frist :
                a1 = net['trans'][0][0](cat3)
                a2 = net['trans'][0][1](cat4)
                a3 = net['trans'][0][2](cat5)

                out2 = torch.cat([out1, cat2, a1, a2, a3], dim=1) # x2
                out2 = net['conv'][1](out2)
            else:
                out2 = out1

            out2 = net['enc'][1](out2)

            if not frist :
                a1 = net['trans'][1][0](cat3)
                a2 = net['trans'][1][1](cat4)
                a3 = net['trans'][1][2](cat5)

                out3 = torch.cat([out2, a1, a2, a3], dim=1) # x3
                out3 = net['conv'][2](out3)
            else:
                out3 = out2

            out3 = net['enc'][2](out3)

            if not frist :
                a1 = net['trans'][2][0](cat4)
                a2 = net['trans'][2][1](cat5)

                out4 = torch.cat([out3, a1, a2], dim=1) # x4
                out4 = net['conv'][3](out4)
            else:
                out4 = out3
            
            out4 = net['enc'][3](out4)

            if not frist:

                a1 = net['trans'][3](cat5)

                out5 = torch.cat([out4, a1], dim=1) # x5
                out5 = net['conv'][4](out5)
            else:
                out5 = out4

            out5 = net['enc'][4](out5)

            
            cat2 = out2
            cat3 = out3
            cat4 = out4
            cat5 = out5

            frist = False

            out = net['dec'][0](out5, out4)
            out = net['dec'][1](out, out3)
            out = net['dec'][2](out, out2)
            out = net['dec'][3](out, out1) #LastDecoder
            out = net['dec'][4](out) 

            # out_disc = net['dec_disc'][0](out5, out4)
            # out_disc = net['dec_disc'][1](out_disc, out3)
            # out_disc = net['dec_disc'][2](out_disc, out2)
            # out_disc = net['dec_disc'][3](out_disc, out1) #LastDecoder
            # out_disc = net['dec_disc'][4](out_disc) 

            # out_cup = net['dec_cup'][0](out5, out4)
            # out_cup = net['dec_cup'][1](out_cup, out3)
            # out_cup = net['dec_cup'][2](out_cup, out2)
            # out_cup = net['dec_cup'][3](out_cup, out1) #LastDecoder
            # out_cup = net['dec_cup'][4](out_cup) 

            # outVet.append(torch.concatenate([out_disc, out_cup], dim=1))
            outVet.append(out)

        return outVet

    def forward(self, input: torch.Tensor):

        if self.segmentation:
            return self.__forwardSeg(input)
        else:
            x, y = input[:,0:3,:,:], input[:,3:5,:,:]
            return self.__forwardClass(x, y)


if __name__ == '__main__':

    model = DualAttentResnet(2)

    model.to(device='cuda')
    model.setSegmentation(True)
    model.viewFreeze()
    summary(model, (12, 3, 512, 512), device='cuda', depth=3)
    model.setSegmentation(False)
    model.viewFreeze()
    summary(model, (12, 5, 512, 512), device='cuda', depth=3)
    # print(model)
