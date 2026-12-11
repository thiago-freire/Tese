import os
import random
import numpy as np
import pandas as pd
import torch
from glob import glob
from sklearn.model_selection import train_test_split
#import seaborn as sn
#import pandas as pd
#import matplotlib.pyplot as plt
from pathlib import Path

TRAIN = 'train'
VALIDATION = 'V'
TESTE = 'T'

def seeding(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

""" Calculate the time taken """
def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs
    
""" Get the class of the dataset """
def get_class(dataset, refuge_subset=None):

    if refuge_subset is not None:

        df = pd.read_csv(f"{dataset}/classes.csv")
        df = df[["Filename", "Glaucoma"]]

        if refuge_subset != "train":
            df = df.loc[df["Filename"].str.startswith(refuge_subset, na=False)]
        else:
            df = df.loc[df["Filename"].str.startswith(('n', 'g'), na=False)]

        return df.sort_values(by=["Filename"])["Glaucoma"].values.tolist()
    
    else:        

        df = pd.read_csv(f"{dataset}/classes.csv")
        df = df[["Filename", "Glaucoma"]]

        return df.sort_values(by=["Filename"])["Glaucoma"].values.tolist()

""" Load Data """
def loadData(Origa_path, Drishti_path, Refuge_path):

    origa_images = sorted(glob(os.path.join(Origa_path, 'Images/*.jpg')))
    origa_masks = sorted(glob(os.path.join(Origa_path, 'Masks/*.png')))
    origa_class = get_class(Origa_path)

    origa_paths = list(zip(origa_images, origa_masks, origa_class))

    drishti_images = sorted(glob(os.path.join(Drishti_path, 'Images/*.png')))
    drishti_masks = sorted(glob(os.path.join(Drishti_path, 'Masks/*.png')))
    drishti_class = get_class(Drishti_path)

    drishti_paths = list(zip(drishti_images, drishti_masks, drishti_class))

    train_x = sorted(glob(os.path.join(Refuge_path, 'train/Images/*.jpg')))
    valid_x = sorted(glob(os.path.join(Refuge_path, 'val/Images/*.jpg')))
    test_x = sorted(glob(os.path.join(Refuge_path, 'test/Images/*.jpg')))

    train_class = get_class(Refuge_path, TRAIN)
    valid_class = get_class(Refuge_path, VALIDATION)
    test_class = get_class(Refuge_path, TESTE)

    train_y = sorted(glob(os.path.join(Refuge_path, 'train/Masks/*.png')))
    valid_y = sorted(glob(os.path.join(Refuge_path, 'val/Masks/*.png')))
    test_y = sorted(glob(os.path.join(Refuge_path, 'test/Masks/*.png')))

    refuge_paths = list(zip(train_x, train_y, train_class))+list(zip(valid_x, valid_y, valid_class))+list(zip(test_x, test_y, test_class))

    return np.array(origa_paths), np.array(drishti_paths), np.array(refuge_paths)

def loadDataClassify(SGMD_path: str):

    sgmd = pd.read_csv(f"{SGMD_path}/metadata - standardized.csv")

    labels = list(zip(sgmd["fundus"], sgmd["types"]))

    return labels

""" Open Holdout file"""
def openHoldout(filename:str):

    with open(filename) as f:
        linhas = f.readlines()

    linhas = [linha.strip().split(",") for linha in linhas]

    # Converte para um array numpy de strings
    return np.array(linhas, dtype=str)

def loadDallysonData(base_path, all):

    if all :
        glaucoma_images_left = sorted(glob(os.path.join(base_path, 'Dallyson/glaucoma/left_eye/*.png')))
        glaucoma_mask_disc_left = sorted(glob(os.path.join(base_path, 'Dallyson/glaucoma/left_eye/Mask_disc/*.png')))
        glaucoma_mask_cup_left = sorted(glob(os.path.join(base_path, 'Dallyson/glaucoma/left_eye/Mask_cup/*.png')))
        glaucoma_left = list(zip(glaucoma_images_left, glaucoma_mask_disc_left, glaucoma_mask_cup_left))

        glaucoma_images_right= sorted(glob(os.path.join(base_path, 'Dallyson/glaucoma/right_eye/*.png')))
        glaucoma_mask_disc_right= sorted(glob(os.path.join(base_path, 'Dallyson/glaucoma/right_eye/Mask_disc/*.png')))
        glaucoma_mask_cup_right= sorted(glob(os.path.join(base_path, 'Dallyson/glaucoma/right_eye/Mask_cup/*.png')))
        glaucoma_right = list(zip(glaucoma_images_right, glaucoma_mask_disc_right, glaucoma_mask_cup_right))

        normal_images_left = sorted(glob(os.path.join(base_path, 'Dallyson/normal/left_eye/*.png')))
        normal_mask_disc_left = sorted(glob(os.path.join(base_path, 'Dallyson/normal/left_eye/Mask_disc/*.png')))
        normal_mask_cup_left = sorted(glob(os.path.join(base_path, 'Dallyson/normal/left_eye/Mask_cup/*.png')))
        normal_left = list(zip(normal_images_left, normal_mask_disc_left, normal_mask_cup_left))

        normal_images_right= sorted(glob(os.path.join(base_path, 'Dallyson/normal/right_eye/*.png')))
        normal_mask_disc_right= sorted(glob(os.path.join(base_path, 'Dallyson/normal/right_eye/Mask_disc/*.png')))
        normal_mask_cup_right= sorted(glob(os.path.join(base_path, 'Dallyson/normal/right_eye/Mask_cup/*.png')))
        normal_right = list(zip(normal_images_right, normal_mask_disc_right, normal_mask_cup_right))

        print(len(glaucoma_left), len(glaucoma_right), len(normal_left), len(normal_right))

        return_paths = glaucoma_left + glaucoma_right + normal_left + normal_right

    else:
        cont = 1
        return_paths = []
        vet = []
        with open("cup.txt", "r") as file:
            contents = file.read()
            lista = contents.split('\n')
            for i in range(0, 4883, 3):
                return_paths.append([lista[i], lista[i+1], lista[i+2]])
    
        print(f"Tamanho: {len(return_paths)}\n1º: {return_paths[0]}")

    return np.array(return_paths)

#def printMat(mat):

 # df_cm = pd.DataFrame(data=mat)
 # sn.heatmap(df_cm, annot=True)
 # plt.show()

if __name__ == '__main__':

    origa, drishti, refuge = loadData('D:\\Datasets\\croped\\ORIGA', 'D:\\Datasets\\croped\\Drishti-GS', 'D:\\Datasets\\croped\\REFUGE')
    # sgmd = loadDataClassify('E:\\SGMD')

    # print(origa)
    # print(drishti)

    for iten in refuge:
        image_path = Path(iten[0])
        classe = iten[2]
        print(f"Image: {image_path.name}\t Class: {classe}\t Tipo: {type(classe)}")
