from torchview import draw_graph
from dual_resnet_attention import DualAttentResnet

if __name__ == "__main__":

    model = DualAttentResnet(2)

    model.setSegmentation(True)

    draw_graph(model, input_size=(1, 3, 256, 256), device='cuda', expand_nested=True, save_graph=True)