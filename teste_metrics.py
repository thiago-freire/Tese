

import torch


def main():

    pred = torch.rand(3, 2, 3, 3)
    # target = torch.rand(10, 2, 256, 256)

    print(pred)

    cup_true, disc_true = torch.split(pred, 1, dim=1)
    
    pred_cup = torch.sigmoid(cup_true)
    pred_disc =  torch.sigmoid(disc_true)

    pred = torch.concatenate([pred_cup, pred_disc], dim=1)

    print(pred)

    print(cup_true.shape, pred.shape)
    print(pred_cup.shape, pred.shape)
    print(pred_cup.max(), pred_disc.max())
    print(pred_cup.min(), pred_disc.min())

if __name__ == "__main__":

    main()