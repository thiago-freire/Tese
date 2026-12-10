# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.image import show_cam_on_image
import torch
import numpy as np

class SegmentationModelOutputWrapper(torch.nn.Module):
    
    def __init__(self, model, k, i): 
        super(SegmentationModelOutputWrapper, self).__init__()
        self.model = model.eval()
        self.k = k
        self.i = i
        
    def forward(self, x):
        return self.model(x)[self.k][self.i]

class SemanticSegmentationTarget:
    
    def __init__(self, category: int, mask: np.ndarray):
        self.category = category
        self.mask = torch.from_numpy(mask)
        if torch.cuda.is_available():
            self.mask = self.mask.cuda()
        
    def __call__(self, model_output: torch.Tensor):
        return (model_output[0] * self.mask).sum()

class MyGradCAM:

    def __init__(self, model):
        self.model = model

    def run(self, image: np.ndarray, input: torch.Tensor):

        out = []

        image = image.astype(np.float32)/255

        for i in range(self.model.getK()):
            
            gc = dict()
            
            item_mask = []

            with torch.no_grad():
                
                modelWrapper = []
                modelWrapper.append(SegmentationModelOutputWrapper(self.model, i, 0))
                modelWrapper.append(SegmentationModelOutputWrapper(self.model, i, 1))
                input = input.cuda()
                mask_disc = modelWrapper[0](input)
                mask_cup = modelWrapper[1](input)
                # print(mask)
                normalized_masks_disc = torch.sigmoid(mask_disc.squeeze()).cpu()
                normalized_masks_cup = torch.sigmoid(mask_cup.squeeze()).cpu()
            
            item_mask.append(normalized_masks_disc.detach().cpu().numpy())
            item_mask.append(normalized_masks_cup.detach().cpu().numpy())

            for (idx, category) in enumerate(['disc','cup']):
                
                car_mask_float = np.float32(item_mask[idx])
                # car_mask_uint8 = 255 * np.uint8(item_mask == idx)
                
                layer = self.model.getLayer()[i]
                target_layers = [layer['enc']]
                # target_layers = [layer['dec']]
                # target_layers = [layer['enc'], layer['dec']]
                targets = [SemanticSegmentationTarget(idx, car_mask_float)]

                # with GradCAM(model=modelWrapper[idx], target_layers=target_layers) as cam:
                #     grayscale_cam = cam(input_tensor=input, targets=targets)
                    
                #     grayscale_cam = np.transpose(grayscale_cam, (1, 2, 0))

                #     cam_image = show_cam_on_image(image, grayscale_cam, use_rgb=True)

                #     gc[category] = [cam_image, car_mask_float]
            out.append(gc)

        return out