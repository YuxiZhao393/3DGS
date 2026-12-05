dependencies = ['torch']
from modules.xfeat import XFeat as _XFeat
import torch
import os

def XFeat(pretrained=True, top_k=4096, detection_threshold=0.05):
    """
    XFeat model
    pretrained (bool): kwargs, load pretrained weights into the model
    """
    weights = None
    if pretrained:
        weights = torch.load(os.path.join(os.path.dirname(__file__), "weights", "xfeat.pt"), map_location="cpu", weights_only=True)
    
    model = _XFeat(weights, top_k=top_k, detection_threshold=detection_threshold)
    return model
