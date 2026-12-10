import os
import numpy as np
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torch.utils.data import DataLoader

from utils import loadData

dimension = 256

transform=A.Compose(
[
    A.Resize(dimension, dimension),
    A.HorizontalFlip(p=0.5),
    A.CLAHE(p=0.5),
    A.AdvancedBlur(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.7, contrast_limit=0.7, p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

to_tensor=A.Compose([A.Resize(dimension, dimension),
                     A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                     ToTensorV2()
                    ])

class DriveDataset(Dataset):
    
    def __init__(self, paths, scale_dataset):

        self.paths = paths
        self.n_samples = len(paths)*scale_dataset
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):
        """ Reading image """

        original = idx % self.scale == 0
        index = idx//self.scale

        image = cv2.imread(self.paths[index][0], cv2.IMREAD_COLOR)

        """ Reading mask """
        mask = cv2.imread(self.paths[index][1], cv2.IMREAD_GRAYSCALE)
        
        cup = (mask > 200).astype(np.uint8)
        disc = (mask > 100).astype(np.uint8)

        mask = np.stack([cup, disc], axis=-1)

        if not original:
            transformed = transform(image=image, mask=mask)
        else:
            transformed = to_tensor(image=image, mask=mask)
            
        return transformed['image'].type(torch.FloatTensor), transformed['mask'].type(torch.FloatTensor), torch.tensor(int(self.paths[index][2])).type(torch.FloatTensor)

    def __len__(self):
        return self.n_samples

class DallysonDriveDataset(Dataset):

    def __init__(self, paths, scale_dataset):

        self.paths = paths
        self.n_samples = len(paths)*scale_dataset
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):
        """ Reading image """

        original = idx % self.scale == 0
        index = idx//self.scale

        # print(self.images_path[index], self.masks_path[index])
        image = cv2.imread(self.paths[index][0], cv2.IMREAD_COLOR)
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # image = np.float32(image)
        # image = image/255.0 ## (512, 512, 3)
        # image = np.transpose(image, (2, 0, 1))  ## (3, 512, 512)
        # image = image.astype(np.float32)

        """ Reading mask """
        disc = cv2.imread(self.paths[index][1], cv2.IMREAD_GRAYSCALE)

        _, disc = cv2.threshold(disc,127,255,cv2.THRESH_BINARY)

        disc = disc.astype(np.float64)

        disc /= 255
        
        cup = cv2.imread(self.paths[index][2], cv2.IMREAD_GRAYSCALE)

        _, cup = cv2.threshold(cup,127,255,cv2.THRESH_BINARY)

        cup = cup.astype(np.float64)

        cup /= 255

        # if disc.shape == cup.shape:
        #     fundo = np.zeros(disc.shape)
        mask = cup + disc
        # mask = np.float32(mask)
        # mask = mask/255.0 ## (512, 512, 3)
        # disc = np.expand_dims(disc, axis=2)
        # cup = np.expand_dims(cup, axis=2)
        # fundo = np.expand_dims(fundo, axis=2)
        # mask = np.concatenate([fundo, disc, cup], axis=2)

        # mask = mask/255

        # print(f"Image shape = {image.shape}\tMask shape = {mask.shape}")

        if not original:
            transformed = transform(image=image, mask=mask)
        else:
            transformed = to_tensor(image=image, mask=mask)
            
        return transformed['image'].type(torch.FloatTensor), transformed['mask'].type(torch.FloatTensor)


    def __len__(self):
        return self.n_samples

class ClassifyDataset(Dataset):

    def __init__(self, paths, scale_dataset):

        self.paths = paths
        self.n_samples = len(paths)*scale_dataset
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):
        """ Reading image """

        original = idx % self.scale == 0
        index = idx//self.scale

        filename = f"E:/SGMD{self.paths[index][0]}"

        image = cv2.imread(filename, cv2.IMREAD_COLOR)

        label = float(self.paths[index][1])

        if not original:
            transformed = transform(image=image)
        else:
            transformed = to_tensor(image=image)
            
        return transformed['image'].type(torch.FloatTensor), torch.tensor(label)

    def __len__(self):
        return self.n_samples

class SMDGAllDataset(Dataset):

    TRAIN = 0
    VALID = 1
    TESTE = 2

    SEGMENTATION = True
    CLASSIFICATION = False

    def __init__(self, base: str, scale_dataset: int, segmentation: bool, sub_set: int):
        
        self.base = base
        self.segmentation = segmentation

        if sub_set == self.TRAIN:
            path = f"{self.base}/train.csv"
        elif sub_set == self.VALID:
            path = f"{self.base}/valid.csv"
        else:
            path = f"{self.base}/teste.csv"

        print(self.base, path)
        
        dataset = pd.read_csv(path)

        if self.segmentation:
            dataset = dataset[["fundus", "fundus_od_seg", "fundus_oc_seg", "types"]]
            dataset = dataset[(dataset["fundus_oc_seg"].notna()) & (dataset["fundus_od_seg"].notna()) & (dataset["fundus_oc_seg"] != 'Not Visible')]
            dataset = dataset.reset_index()
        dataset.to_csv("lista.csv")

        self.paths = dataset
        self.n_samples = self.paths.shape[0]
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):

        original = idx % self.scale == 0
        index = idx//self.scale

        labels = np.array([np.abs(self.paths.at[index, 'types'])], dtype=np.float32)

        # print(f"{self.base}{self.paths.at[index, 'fundus_od_seg']}")
        # print(f"{self.base}{self.paths.at[index, 'fundus']}")
        # print(f"{self.base}{self.paths.at[index, 'fundus_oc_seg']}")
        # print(f"{self.base}{self.paths.at[index, 'types']}")

        """ Reading image """
        # print(self.paths.at[index, 'fundus_od_seg'], self.paths.at[index, 'fundus'])
        image = cv2.imread(f"{self.base}{self.paths.at[index, 'fundus']}", cv2.IMREAD_COLOR)

        """ Reading mask """
        if self.segmentation:
            mask_disc = cv2.imread(f"{self.base}{self.paths.at[index, 'fundus_od_seg']}", cv2.IMREAD_GRAYSCALE)
            mask_cup = cv2.imread(f"{self.base}{self.paths.at[index, 'fundus_oc_seg']}", cv2.IMREAD_GRAYSCALE)

            mask_disc = mask_disc.astype(np.float32)
            mask_cup = mask_cup.astype(np.float32)

            mask_disc /= 255
            mask_cup /= 255

            mask_cup = mask_cup.astype(np.int8)
            mask_disc = mask_disc.astype(np.int8)

            mask_disc = np.expand_dims(mask_disc, axis=-1)
            mask_cup = np.expand_dims(mask_cup, axis=-1)

            mask = np.concatenate([mask_disc, mask_cup], axis=2)
        else:
            mask = np.ones(image.shape)

        if not original:
            transformed = transform(image=image, mask=mask)
        else:
            transformed = to_tensor(image=image, mask=mask)
            
        return transformed['image'].type(torch.FloatTensor), transformed['mask'].type(torch.FloatTensor), torch.from_numpy(labels)

    def __len__(self):
        return self.n_samples

class SMDGDataset(Dataset):

    def __init__(self, base: str, sub_dataset: str, scale_dataset: int, train_test:  str):
        
        self.base = base
        
        dataset = pd.read_csv(f"{self.base}\\csv\\{sub_dataset}{train_test}.csv")

        self.paths = dataset
        self.n_samples = self.paths.shape[0]
        self.transform = transform
        self.scale = scale_dataset

    def __getitem__(self, idx):

        original = idx % self.scale == 0
        index = idx//self.scale

        labels = np.array([np.abs(self.paths.at[index, 'types'])], dtype=np.float32)

        """ Reading image """
        image = cv2.imread(f"{self.base}{self.paths.at[index, 'fundus']}", cv2.IMREAD_COLOR)

        """ Reading mask """
        mask_disc = cv2.imread(f"{self.base}{self.paths.at[index, 'fundus_od_seg']}", cv2.IMREAD_GRAYSCALE)
        mask_cup = cv2.imread(f"{self.base}{self.paths.at[index, 'fundus_oc_seg']}", cv2.IMREAD_GRAYSCALE)

        mask_disc = mask_disc.astype(np.float32)
        mask_cup = mask_cup.astype(np.float32)

        mask_disc /= 255
        mask_cup /= 255

        mask_cup = mask_cup.astype(np.int8)
        mask_disc = mask_disc.astype(np.int8)

        mask_disc = np.expand_dims(mask_disc, axis=-1)
        mask_cup = np.expand_dims(mask_cup, axis=-1)

        mask = np.concatenate([mask_disc, mask_cup], axis=2)

        if not original:
            transformed = transform(image=image, mask=mask)
        else:
            transformed = to_tensor(image=image, mask=mask)
            
        return transformed['image'].type(torch.FloatTensor), transformed['mask'].type(torch.FloatTensor), torch.from_numpy(labels)

    def __len__(self):
        return self.n_samples

if __name__ == '__main__':

    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/"
    else:
        base = "D:\\Datasets\\croped\\"
        
    refuge = f"{base}REFUGE\\"
    origa = f"{base}ORIGA\\"
    drishti = f"{base}Drishti-GS"

    origa_paths, refuge_paths, drishti_paths = loadData(Refuge_path=refuge, Origa_path=origa, Drishti_path=drishti)
    base = np.concatenate([origa_paths, refuge_paths, drishti_paths], axis=0)
    
    dataset = DriveDataset(base, 1)

    # print(len(dataset))
 
    # dataset = ClassifyDataset(sgmd, 5)

    train_loader = DataLoader(
                dataset=dataset,
                batch_size=1,
                shuffle=True,
                num_workers=2
            )

    for x, y, l in train_loader:
        # print(f"X com shape = {x.shape}")
        # print(f"Y com shape = {y.shape}")
        y = y.transpose(1, 3)

        disc = y[:,1,:,:].squeeze()
        cup = y[:,0,:,:].squeeze()

        print(f"Disc com shape = {disc.shape}")
        print(f"Cup com shape = {cup.shape}")
        print(f"Max Disc = {disc.max()}")
        print(f"Max Cup = {cup.max()}")
        print(f"Min Disc = {disc.min()}")
        print(f"Min Cup = {cup.min()}")
        # print(f"Max Disc = {disc.max(dim=1)}")
        # print(f"Max Cup = {cup.max(dim=1)}")

        # total = torch.concatenate([x,y], dim=-1)

        # y1 = total[:,3:5,:,:]

        # print(f"Total com shape = {total.shape}")

        # print(f"Y1 com shape = {y1.shape}")

        # y1_sum = torch.sum(y1, dim=3)

        # y2_sum = torch.sum(y1, dim=2)

        # print(f"Y_sum com shape = {y1_sum.shape}")
        # print(f"Y_sum com shape = {y2_sum.shape}")

        # y1_max, _ = y1_sum.max(dim=2)
        # y2_max, _ = y2_sum.max(dim=2)

        # print(f"Y_max com shape = {y1_max.shape}")
        # print(f"Y_max com shape = {y2_max.shape}")

        # y1 = y1_max[:,1]/y1_max[:,0]
        # y2 = y2_max[:,1]/y2_max[:,0]
        # y_all = torch.concatenate([y1.unsqueeze(1), y2.unsqueeze(1)], dim=1)

        # break