

import torch


def main():

    pred = torch.rand(2, 256, 256)
    target = torch.rand(2, 256, 256)

    cup_true =  target[0,:,:].long()
    disc_true = target[1,:,:].long()

    pred_cup = (pred[0,:,:] > 0.5).long()
    pred_disc = (pred[1,:,:] > 0.5).long()

    print(cup_true.shape, disc_true.shape)
    print(pred_cup.shape, pred_disc.shape)
    print(pred_cup.max(), pred_disc.max())
    print(pred_cup.min(), pred_disc.min())

if __name__ == "__main__":

    main()