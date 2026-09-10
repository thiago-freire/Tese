import cv2
import numpy as np


def openMaskExam(path):

    """ Reading mask """
    mask = cv2.imread(path, cv2.IMREAD_COLOR)
    print(mask.shape)
    mask = mask[:,:,[1, 2]]

    y1 = np.sum(mask, axis=0)
    y2 = np.sum(mask, axis=1)

if __name__ == "__main__":

    openMaskExam("/backup/thiago.freire/Dataset/ORIGA/Masks_Proc/001.png")
