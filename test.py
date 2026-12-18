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

from data import DriveDataset
from dual_resnet_attention import DualAttentResnet

from torchmetrics.segmentation import DiceScore, MeanIoU
from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall

dimension = 512

transform=A.Compose([A.Resize(dimension, dimension),
                     A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                     ToTensorV2()])

from gradCam import MyGradCAM
from utils import loadData, seeding

class Tester():

    def __init__(self, test, fold, base_results, k, checkpoint_path=None):
        self.dataset = DriveDataset(test,  1)
        self.fold = fold
        self.k = k
        self.base_results = base_results

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.device = torch.device('cpu')

        self.dice_disc = DiceScore(num_classes=2, include_background=False,
                                   input_format="index").to(self.device)
        self.dice_cup  = DiceScore(num_classes=2, include_background=False,
                                   input_format="index").to(self.device)
        self.iou_disc = MeanIoU(num_classes=2, include_background=False,
                                input_format="index").to(self.device)
        self.iou_cup = MeanIoU(num_classes=2, include_background=False,
                               input_format="index").to(self.device)
        self.acc_cup = BinaryAccuracy().to(self.device)
        self.acc_disc = BinaryAccuracy().to(self.device)
        self.pre_cup = BinaryPrecision().to(self.device)
        self.pre_disc = BinaryPrecision().to(self.device)
        self.rec_cup = BinaryRecall().to(self.device)
        self.rec_disc = BinaryRecall().to(self.device)
        self.acc_class = BinaryAccuracy().to(self.device)
        self.pre_class = BinaryPrecision().to(self.device)
        self.rec_class = BinaryRecall().to(self.device)

        """ Hyperparameters """
        if checkpoint_path == None:
            self.checkpoint_path = f"{self.base_results}pretrained_ckpt/checkpoint.pth"
        else:
            self.checkpoint_path = checkpoint_path

        os.makedirs(f"{self.base_results}output/", exist_ok=True)

        os.makedirs(f"{self.base_results}results/", exist_ok=True)

        os.makedirs(f"{self.base_results}grad_cam/", exist_ok=True)

    @staticmethod
    def _binarize(pred: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        if pred.dim() == 4:                 # (N, 1, H, W) -> (N, H, W)
            pred = pred.squeeze(1)
        if pred.is_floating_point():        # probabilidade ou logit
            # se for logit (sem sigmoid na saída do modelo), use torch.sigmoid(pred) > threshold
            pred = (pred > threshold)
        return pred.long()

    def calculate_metrics_segmentation(self, y: torch.Tensor, pred: torch.Tensor):

        # pred = torch.randint(0, 2, (10, 2, 256, 256))
        # pred_cup = y_pred[:,0,:,:].reshape(-1)
        # pred_disc = y_pred[:,1,:,:].reshape(-1)

        # target = torch.randint(0, 2, (10, 2, 256, 256))

        cup_true =  y[0,:,:].long()
        disc_true = y[1,:,:].long()
        pred_cup = (pred[:,0,:,:] > 0.5).long().squeeze()
        pred_disc = (pred[:,1,:,:] > 0.5).long().squeeze()

        target_cup = cup_true.reshape(-1)
        target_disc = disc_true.reshape(-1)

        self.dice_disc.update(pred_disc, disc_true)
        self.dice_cup.update(pred_cup, cup_true)
        self.iou_disc.update(pred_disc, disc_true)
        self.iou_cup.update(pred_cup, cup_true)

        pred_cup = pred_cup.reshape(-1)
        pred_disc = pred_disc.reshape(-1)

        self.acc_disc.update(pred_disc, target_disc)
        self.acc_cup.update(pred_cup, target_cup)
        self.pre_cup.update(pred_cup, target_cup)
        self.pre_disc.update(pred_disc, target_disc)
        self.rec_cup.update(pred_cup, target_cup)
        self.rec_disc.update(pred_disc, target_disc)

        dice_cup_result = self.dice_cup.compute()
        iou_cup_result = self.iou_cup.compute()
        dice_disc_result = self.dice_disc.compute()
        iou_disc_result = self.iou_disc.compute()

        a_cup = self.acc_cup.compute()
        a_disc = self.acc_disc.compute()
        p_cup = self.pre_cup.compute()
        p_disc = self.pre_disc.compute()
        r_cup = self.rec_cup.compute()
        r_disc = self.rec_disc.compute()
        
        score_jaccard = {'disc':dice_disc_result, 'cup':dice_cup_result}
        score_f1 = {'disc':iou_disc_result, 'cup':iou_cup_result}
        score_recall = {'disc':r_disc, 'cup':r_cup}
        score_precision = {'disc':p_disc, 'cup':p_cup}
        score_acc = {'disc':a_disc, 'cup':a_cup}

        return {'jaccard': score_jaccard, 'f1': score_f1, 'recall': score_recall, 'precision': score_precision, 'accuracy': score_acc}

    def calculate_metrics_classification(self, true: torch.Tensor, 
                          pred: torch.Tensor):


        true = true.long()

        self.acc_class.update(pred, true)
        self.pre_class.update(pred, true)
        self.rec_class.update(pred, true)

        acc = self.acc_class.compute()
        pre = self.pre_class.compute()
        rec = self.rec_class.compute()

        return {'accuracy': acc, 'precision': pre, 'recall': rec}

    def soma(self, all_score, score_segmentation, score_classification):

        for m_key, metric in score_segmentation.items():
            for tag in metric.keys():
                all_score[m_key][tag] += score_segmentation[m_key][tag]

        all_score['classification']['accuracy'] += score_classification['accuracy']

    def mask_parse(self, mask: torch.Tensor):

        mask = (mask > 0.5).long()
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

    def run(self):
        
        """ Seeding """
        seeding(42)

        """ Load the checkpoint """

        model = DualAttentResnet(self.k)
        model = model.to(self.device)
        model.load_state_dict(torch.load(self.checkpoint_path, map_location=self.device, weights_only=False))
        model.setSegmentation(True)
        model.eval()

        metrics_score = {'jaccard': {'disc': 0.0, 'cup': 0.0}, 
                         'f1': {'disc': 0.0, 'cup': 0.0}, 
                         'recall': {'disc': 0.0, 'cup': 0.0}, 
                         'precision': {'disc': 0.0, 'cup': 0.0}, 
                         'accuracy': {'disc': 0.0, 'cup': 0.0},
                         'classification': {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0}}
        
        time_taken = []

        with open(f"{self.base_results}output/out_metrics_segmentation.csv", "w") as file:
            file.write("arquivo;jaccard-disc;jaccard-cup;")
            file.write("f1-disc;f1-cup;f1-merge;recall-disc;recall-cup;")
            file.write("precision-disc;precision-cup;")
            file.write("accuracy-disc;accuracy-cup;\n")

        with open(f"{self.base_results}output/out_metrics_classification.csv", "w") as file:
                    file.write("arquivo;predito;real;\n")

        loader = DataLoader(
            dataset = self.dataset,
            batch_size = 1,
            shuffle = False,
            num_workers = 1
        )
        
        cont = 1

        for image, mask, label in tqdm(loader, desc="Processando..."):

            image = image.to(device=self.device)
            mask = mask.to(device=self.device)
            label = label.to(device=self.device)

            mask = mask.transpose(1,3)

            # print(image.shape, mask.shape)
            with torch.no_grad():
                """ Prediction and Calculating FPS """
                model.setSegmentation(True)

                start_time = time.time()
                vet_pred = model(image)
                index = len(vet_pred) - 1

                mask = mask.squeeze()

                pred = vet_pred[index]

                for c in range(0,pred.shape[0]):
                    pred[:, c, :, :] = torch.sigmoid(pred[:, c, :, :])

                model.setSegmentation(False)

                x = torch.concatenate([image,pred], dim=1)

                logits = model(x)

                logits_label = logits[index]

                prob_label = torch.sigmoid(logits_label)

                pred_label = (prob_label > 0.5).reshape(-1).float()

                total_time = time.time() - start_time
                time_taken.append(total_time)

                score_segmentation = self.calculate_metrics_segmentation(mask, pred)
                score_classification = self.calculate_metrics_classification(label, pred_label)

                self.soma(metrics_score, score_segmentation, score_classification)
            
            with open(f"{self.base_results}output/out_metrics_segmentation.csv", "a") as file:
                file.write(f"{cont:03}.png;")
                file.write(f"{score_segmentation['jaccard']['disc']:1.4f};{score_segmentation['jaccard']['cup']:1.4f};"+
                        f"{score_segmentation['f1']['disc']:1.4f};{score_segmentation['f1']['cup']:1.4f};"+
                        f"{score_segmentation['recall']['disc']:1.4f};{score_segmentation['recall']['cup']:1.4f};"+
                        f"{score_segmentation['precision']['disc']:1.4f};{score_segmentation['precision']['cup']:1.4f};"+
                        f"{score_segmentation['accuracy']['disc']:1.4f};{score_segmentation['accuracy']['cup']:1.4f}\n")

            with open(f"{self.base_results}output/out_metrics_classification.csv", "a") as file:
                file.write(f"{cont:03}.png;")
                file.write(f"{pred_label.item():1.4f};{label.item():1.4f}\n")

            """ Saving masks """
            ori_mask_cup = self.mask_parse(mask[0,:,:]).astype(np.uint8)
            ori_mask_disc = self.mask_parse(mask[1,:,:]).astype(np.uint8)
            y_cup_pred = self.mask_parse(pred[:,0,:,:].squeeze()).astype(np.uint8)
            y_disc_pred = self.mask_parse(pred[:,1,:,:].squeeze()).astype(np.uint8)
            line = np.ones((dimension, 5, 3)) * 128

            image = image.squeeze().cpu().numpy()
            image = np.transpose(image, (1, 2, 0))

            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            cat_images_disc = np.concatenate(
                [image, line, ori_mask_disc, line, y_disc_pred], axis=1
            ).astype(np.uint8)


            cat_images_cup = np.concatenate(
                [image, line, ori_mask_cup, line, y_cup_pred], axis=1
            ).astype(np.uint8)

            cv2.imwrite(f"{self.base_results}results/{cont:03}_disc.png", cat_images_disc)
            cv2.imwrite(f"{self.base_results}results/{cont:03}_cup.png", cat_images_cup)
            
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
        accuracy_classification = metrics_score['classification']['accuracy']/len(loader)
        precision_classification = metrics_score['classification']['precision']/len(loader)
        recall_classification = metrics_score['classification']['recall']/len(loader)
        
        with open(f"{self.base_results}output/out.txt", "w") as file:
            file.write(f"Jaccard:\n\tDisc - {jaccard['disc']:1.4f}\n\tCup - {jaccard['cup']:1.4f}\n"+
                        f"F1:\n\tDisc - {f1['disc']:1.4f}\n\tCup - {f1['cup']:1.4f}\n"+
                        f"Recall:\n\tDisc - {recall['disc']:1.4f}\n\tCup - {recall['cup']:1.4f}\n"+
                        f"Precision:\n\tDisc - {precision['disc']:1.4f}\n\tCup - {precision['cup']:1.4f}\n"+
                        f"Acc:\n\tDisc - {accuracy['disc']:1.4f}\n\tCup - {accuracy['cup']:1.4f}\n"+
                        f"Classification Accuracy: {accuracy_classification:1.4f}\n"+
                        f"Classification Precision: {precision_classification:1.4f}\n"+
                        f"Classification Recall: {recall_classification:1.4f}\n")

            
            fps = 1/np.mean(time_taken)
            file.write(f"FPS: {fps}")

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