import os, time
from operator import add
import numpy as np
from glob import glob
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import torch.nn.functional as F
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, precision_score, recall_score

import albumentations as A
from albumentations.pytorch import ToTensorV2

from data import SMDGDataset
from dual_resnet_attention import DualAttentResnet

from torchmetrics.segmentation import DiceScore, MeanIoU
from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall, BinaryConfusionMatrix

dimension = 256

transform=A.Compose([A.Resize(dimension, dimension),
                     A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                     ToTensorV2()])

from gradCam import MyGradCAM
from utils import loadData, seeding

class Tester():

    def __init__(self, test, fold, base_results, k, checkpoint_path=None):
        self.dataset = SMDGDataset(test, "REFUGE1", 1, "_train")
        self.fold = fold
        self.k = k
        self.base_results = base_results
        self.dice = DiceScore(num_classes=2, average='none')
        self.iou = MeanIoU(num_classes=2, per_class=True)
        self.acc_cup = BinaryAccuracy()
        self.acc_disc = BinaryAccuracy()
        self.pre_cup = BinaryPrecision()
        self.pre_disc = BinaryPrecision()
        self.rec_cup = BinaryRecall()
        self.rec_disc = BinaryRecall()

        """ Hyperparameters """
        if checkpoint_path == None:
            self.checkpoint_path = f"{self.base_results}fold/fold_{self.fold}/pretrained_ckpt/res_unet_double_back_decoder.pth"
        else:
            self.checkpoint_path = checkpoint_path

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/output"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/output")

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/results/"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/results/")

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/grad_cam/"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/grad_cam/")

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/results/"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/results/")

        if not os.path.isdir(f"{self.base_results}fold/fold_{self.fold}/grad_cam/"):
            os.mkdir(f"{self.base_results}fold/fold_{self.fold}/grad_cam/")

    def calculate_metrics_3(self, y_true: torch.Tensor, 
                          y_pred: torch.Tensor):

        # pred = torch.randint(0, 2, (10, 2, 256, 256))
        pred_cup = y_pred[:,0,:,:].reshape(-1)
        pred_disc = y_pred[:,1,:,:].reshape(-1)

        # target = torch.randint(0, 2, (10, 2, 256, 256))
        target_cup = y_true[:,0,:,:].reshape(-1)
        target_disc = y_true[:,1,:,:].reshape(-1)

        self.dice.update(y_pred, y_true)
        self.iou.update(y_pred, y_true)
        self.acc_disc.update(pred_disc, target_disc)
        self.acc_cup.update(pred_cup, target_cup)
        self.pre_cup.update(pred_cup, target_cup)
        self.pre_disc.update(pred_disc, target_disc)
        self.rec_cup.update(pred_cup, target_cup)
        self.rec_disc.update(pred_disc, target_disc)

        dice_result = self.dice.compute()
        iou_result = self.iou.compute()

        a_cup = self.acc_cup.compute()
        a_disc = self.acc_cup.compute()
        p_cup = self.pre_cup.compute()
        p_disc = self.re_cup.compute()
        r_cup = self.rec_cup.compute()
        r_disc = self.rec_cup.compute()
        
        score_jaccard = {'disc':dice_result[1], 'cup':dice_result[0]}
        score_f1 = {'disc':iou_result[1], 'cup':iou_result[0]}
        score_recall = {'disc':r_disc, 'cup':r_cup}
        score_precision = {'disc':p_disc, 'cup':p_cup}
        score_acc = {'disc':a_disc, 'cup':a_cup}

        return {'jaccard': score_jaccard, 'f1': score_f1, 'recall': score_recall, 'precision': score_precision, 'accuracy': score_acc}

    def calculate_metrics_2(self, y_true: torch.Tensor, 
                          y_pred: torch.Tensor):

        y_pred= y_pred.cpu().numpy()
        y_true = y_true.cpu().numpy()

        y_pred = (y_pred > 0.5) * 1

        y_pred = y_pred.astype(dtype=np.uint8)
        y_true = y_true.astype(dtype=np.uint8)

        y_pred = y_pred.flatten()
        y_true = y_true.flatten()

        score_jaccard = jaccard_score(y_true=y_true, y_pred=y_pred)
        score_f1 = f1_score(y_true=y_true, y_pred=y_pred)
        score_recall = recall_score(y_true=y_true, y_pred=y_pred)
        score_precision =precision_score(y_true=y_true, y_pred=y_pred)
        score_acc = accuracy_score(y_true=y_true, y_pred=y_pred)

        return {'jaccard': score_jaccard, 'f1': score_f1, 'recall': score_recall, 'precision': score_precision, 'accuracy': score_acc}

    def soma(self, all_score, score):

        for m_key, metric in score.items():
            for tag in metric.keys():
                all_score[m_key][tag] += score[m_key][tag]
        
        # for m_key in score.keys():
        #     all_score[m_key] += score[m_key]
        
        # print('saiu')
    
    def mask_parse(self, mask: torch.Tensor):

        mask = mask.cpu().numpy()
        mask = mask * 254
        mask = np.expand_dims(a=mask, axis=2)

        return np.concatenate([mask,mask,mask], axis=2)

    def binary_converter(self, y_pred: torch.Tensor):

        z = y_pred.cpu().numpy()

        for i in range(z.shape[0]):
            idx = np.argmax(z[i], axis=-1)
            y = np.zeros( z[i].shape )
            y[ np.arange(y.shape[0]), idx] = 1

            z[i] = y
        
        y_pred = torch.from_numpy(z)
            
        return y_pred

    def gradCam(self, input: torch.Tensor, mgc: MyGradCAM, id: int):

        image = input.cpu().squeeze().numpy().transpose(1, 2, 0)

        ret = mgc.run(image=image, input=input)

        line = np.ones((dimension, 5, 3)) * 128

        out_cup = image
        out_disc = image
        for i in range(self.k):
            cup = cv2.cvtColor(ret[i]['cup'][0], cv2.COLOR_RGB2BGR)
            disc = cv2.cvtColor(ret[i]['disc'][0], cv2.COLOR_RGB2BGR)
            out_cup = np.concatenate([out_cup, line, cup], axis=1)
            out_disc = np.concatenate([out_disc, line, disc], axis=1)
            # out = np.concatenate([out, line, cup, line, disc], axis=1)

        
        cv2.imwrite(f"{self.base_results}fold/fold_{self.fold}/grad_cam/{id:03}_mask_cup.png", ret[i]['cup'][1]*255)
        cv2.imwrite(f"{self.base_results}fold/fold_{self.fold}/grad_cam/{id:03}_mask_disc.png", ret[i]['disc'][1]*255)

        cv2.imwrite(f"{self.base_results}fold/fold_{self.fold}/grad_cam/{id:03}_cup.png", out_cup)
        cv2.imwrite(f"{self.base_results}fold/fold_{self.fold}/grad_cam/{id:03}_disc.png", out_disc)
        # cv2.imwrite(f"{self.base_results}gradCAM/{self.k}/{id:03}.png", out) 

    def runGradCam(self):

        """ Seeding """
        seeding(42)

        """ Load the checkpoint """
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = DualAttentResnet(self.k)
        model = model.to(device)
        model.load_state_dict(torch.load(self.checkpoint_path, map_location=device, weights_only=False))
        mgc = MyGradCAM(model)

        loader = DataLoader(
            dataset = self.dataset,
            batch_size = 1,
            shuffle = False,
            num_workers = 1
        )
        
        cont = 1

        for image, mask in tqdm(loader, desc="Processando GradCAM"):

            self.gradCam(image, mgc, cont)

            cont += 1

    def run(self, classification: bool):
        
        """ Seeding """
        seeding(42)

        """ Load the checkpoint """
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = DualAttentResnet(self.k)
        model = model.to(device)
        model.load_state_dict(torch.load(self.checkpoint_path, map_location=device, weights_only=False))
        model.setSegmentation(True)
        model.eval()

        metrics_score = {'jaccard': {'disc': 0.0, 'cup': 0.0}, 
                         'f1': {'disc': 0.0, 'cup': 0.0}, 
                         'recall': {'disc': 0.0, 'cup': 0.0}, 
                         'precision': {'disc': 0.0, 'cup': 0.0}, 
                         'accuracy': {'disc': 0.0, 'cup': 0.0}}
        
        time_taken = []

        with open(f"{self.base_results}fold/fold_{self.fold}/output/out_metrics_double_back_decoder.csv", "w") as file:
            file.write("arquivo;jaccard-disc;jaccard-cup;")
            file.write("f1-disc;f1-cup;f1-merge;recall-disc;recall-cup;")
            file.write("precision-disc;precision-cup;")
            file.write("accuracy-disc;accuracy-cup;\n")
        # with open(f"{self.base_results}fold/fold_{self.fold}/output/out_metrics_double_back_decoder.csv", "w") as file:
        #     file.write("arquivo;jaccard;")
        #     file.write("f1;recall;")
        #     file.write("precision;")
        #     file.write("accuracy;\n")

        loader = DataLoader(
            dataset = self.dataset,
            batch_size = 1,
            shuffle = False,
            num_workers = 1
        )
        
        cont = 1

        for image, mask in tqdm(loader, desc="Processando..."):

            image = image.to(device=device)
            mask = mask.to(device=device)
            mask = mask.transpose(1,3)
            total = torch.concatenate([image,mask], dim=1)

            # print(image.shape, mask.shape)
            with torch.no_grad():
                """ Prediction and Calculating FPS """
                start_time = time.time()
                # y_disc_pred, y_cup_pred = model(image)
                vet_pred_y = model(total)
                index = len(vet_pred_y) - 1

                pred_y = vet_pred_y[index]

                y_disc_pred = pred_y[0].squeeze()
                y_cup_pred = pred_y[1].squeeze()

                y_disc_pred = torch.sigmoid(y_disc_pred)
                y_cup_pred = torch.sigmoid(y_cup_pred)

                total_time = time.time() - start_time
                time_taken.append(total_time)

                mask = mask.squeeze()
                score = self.calculate_metrics_3(mask, y_disc_pred, y_cup_pred)
                # score = self.calculate_metrics(mask, pred_y_boundary)
                self.soma(metrics_score, score)
            
            with open(f"{self.base_results}fold/fold_{self.fold}/output/out_metrics_double_back_decoder.csv", "a") as file:
                file.write(f"{cont:03}.png;")
                file.write(f"{score['jaccard']['disc']:1.4f};{score['jaccard']['cup']:1.4f};"+
                        f"{score['f1']['disc']:1.4f};{score['f1']['cup']:1.4f};"+
                        f"{score['recall']['disc']:1.4f};{score['recall']['cup']:1.4f};"+
                        f"{score['precision']['disc']:1.4f};{score['precision']['cup']:1.4f};"+
                        f"{score['accuracy']['disc']:1.4f};{score['accuracy']['cup']:1.4f}\n")

            # with open(f"{self.base_results}fold/fold_{self.fold}/output/out_metrics_double_back_decoder.csv", "a") as file:
            #     file.write(f"{cont:03}.png;")
            #     file.write(f"{score['jaccard']:1.4f};"+
            #             f"{score['f1']:1.4f};"+
            #             f"{score['recall']:1.4f};"+
            #             f"{score['precision']:1.4f};"+
            #             f"{score['accuracy']:1.4f}\n")

            """ Saving masks """
            ori_mask_disc = self.mask_parse(mask[0,:,:])
            ori_mask_cup = self.mask_parse(mask[1,:,:])
            y_disc_pred = self.mask_parse(y_disc_pred)
            y_cup_pred = self.mask_parse(y_cup_pred)
            line = np.ones((dimension, 5, 3)) * 128

            image = image.squeeze().cpu().numpy()
            image = np.transpose(image, (1, 2, 0))

            cat_images_disc = np.concatenate(
                [image, line, ori_mask_disc, line, y_disc_pred], axis=1
            )

            cat_images_cup = np.concatenate(
                [image, line, ori_mask_cup, line, y_cup_pred], axis=1
            )
            
            cv2.imwrite(f"{self.base_results}fold/fold_{self.fold}/results/{cont:03}_disc.png", cat_images_disc)
            cv2.imwrite(f"{self.base_results}fold/fold_{self.fold}/results/{cont:03}_cup.png", cat_images_cup)
            
            cont += 1

        jaccard = {'disc':metrics_score['jaccard']['disc']/len(loader), 
                   'cup':metrics_score['jaccard']['cup']/len(loader)}
        f1 = {'disc':metrics_score['f1']['disc']/len(loader), 
              'cup':metrics_score['f1']['cup']/len(loader)}
        recall = {'disc':metrics_score['recall']['disc']/len(loader), 
                  'cup':metrics_score['recall']['cup']/len(loader)}
        precision = {'disc':metrics_score['precision']['disc']/len(loader), 
                     'cup':metrics_score['precision']['cup']/len(loader)}
        accuracy = {'disc':metrics_score['accuracy']['disc']/len(loader), 
                    'cup':metrics_score['accuracy']['cup']/len(loader)}

        # jaccard = metrics_score['jaccard']/len(loader)
        # f1 = metrics_score['f1']/len(loader)
        # recall = metrics_score['recall']/len(loader)
        # precision = metrics_score['precision']/len(loader)
        # accuracy = metrics_score['accuracy']/len(loader)
        
        with open(f"{self.base_results}fold/fold_{self.fold}/output/out.txt", "w") as file:
            file.write(f"Jaccard:\n\tDisc - {jaccard['disc']:1.4f}\n\tCup - {jaccard['cup']:1.4f}\n"+
                        f"F1:\n\tDisc - {f1['disc']:1.4f}\n\tCup - {f1['cup']:1.4f}\n"+
                        f"Recall:\n\tDisc - {recall['disc']:1.4f}\n\tCup - {recall['cup']:1.4f}\n"+
                        f"Precision:\n\tDisc - {precision['disc']:1.4f}\n\tCup - {precision['cup']:1.4f}\n"+
                        f"Acc:\n\tDisc - {accuracy['disc']:1.4f}\n\tCup - {accuracy['cup']:1.4f}\n")

        # with open(f"{self.base_results}fold/fold_{self.fold}/output/out.txt", "w") as file:
        #     file.write(f"Jaccard: {jaccard:1.4f}\n"+
        #                 f"F1: {f1:1.4f}\n"+
        #                 f"Recall: {recall:1.4f}\n"+
        #                 f"Precision: {precision:1.4f}\n"+
        #                 f"Acc: {accuracy:1.4f}\n")
            
            fps = 1/np.mean(time_taken)
            file.write(f"FPS: {fps}")
        
        return jaccard['disc'], jaccard['cup'], f1['disc'], f1['cup']

if __name__ == "__main__":

    base = "C:/Projetos/Datasets/thiago.freire"
    origa = f"{base}/ORIGA/"
    refuge = f"{base}/REFUGE/other"
    origa_paths, refuge_paths = loadData(Origa_path=origa, Refuge_path=refuge)

    train, test = train_test_split(origa_paths, test_size=0.2)

    batch_size = 35
    epochs = 1
    lr = 1e-4
    base_results = "C:\\Projetos\\Timm_Testes\\"

    tester = Tester(test, 0, base_results)#, {'dice':0, 'boundary':1})
    tester.run()