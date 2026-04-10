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

""" Load Data """
def loadData(Origa_path, Refuge_path):

    origa_images = sorted(glob(os.path.join(Origa_path, 'Images/*.jpg')))
    origa_masks = sorted(glob(os.path.join(Origa_path, 'Masks_Proc/*.png')))
    origa_paths = list(zip(origa_images, origa_masks))

    train_x = sorted(glob(os.path.join(Refuge_path, 'train/Images/*.jpg')))
    valid_x = sorted(glob(os.path.join(Refuge_path, 'val/Images/*.jpg')))
    test_x = sorted(glob(os.path.join(Refuge_path, 'test/Images/*.jpg')))

    train_y = sorted(glob(os.path.join(Refuge_path, 'train/Masks_Proc/*.png')))
    valid_y = sorted(glob(os.path.join(Refuge_path, 'val/Masks_Proc/*.png')))
    test_y = sorted(glob(os.path.join(Refuge_path, 'test/Masks_Proc/*.png')))

    refuge_paths = list(zip(train_x, train_y))+list(zip(valid_x, valid_y))+list(zip(test_x, test_y))

    return np.array(origa_paths), np.array(refuge_paths)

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

    # data = "/backup/thiago.freire/Dataset/REFUGE/other"
    # (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = loadData(data)
    # print(len(train_x), len(valid_x), len(test_x))
    # base = "C:\\Projetos\\Datasets\\thiago.freire\\"
    # retorno = loadDallysonData(base, False)
    # print(retorno.shape)

    sgmd = loadDataClassify('E:\\SGMD')

    print(sgmd[0][0], sgmd[0][1])
