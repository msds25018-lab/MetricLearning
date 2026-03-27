#imports testing for environment packages
#below this section is the actual mdoel architecture code

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision

import numpy as np
import os
import argparse
import random
import pickle
import glob

'''
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

from scipy.spatial import distance
from collections import defaultdict


print("import successful")
'''
# The imports above are for testing if the environment has all the requried libraries and packages installed

# Below is the actual model.py code
#-----------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50 #importing the resnet50 backbone


class EmbeddingNet(nn.Module):
    
    def __init__(self, embedding_dim: int = 128 ):#, freeze_backbone: bool = False): #freez_backbone means to not include gradients and backbone during training
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)  # importing the model weights of pretrained model

        '''
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False # if the backbone is frozen then we have the parameters of backbone frozen
        '''

        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # lies[-1] method to remove the last layers and keep the rest of layers
        #removed the fc layer
        
        self.fc = nn.Linear(2048, embedding_dim) # this adds a size 2048 as given in the assignment's architecture on the end of the model
        
        # fc layer is now removed and a projection layer has been added

    def forward(self, x): # feed forward function
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.fc(x) # from size 2048 to 128 from this
        x = F.normalize(x, p=2, dim=1) #implementing assignment's normalization
        return x


class EmbeddingModel(nn.Module):  # a class to make things cleana dn for experimentation like calling the net class
    def __init__(self, embedding_dim: int = 128): #, freeze_backbone: bool = False):
        super().__init__()
        
        self.net = EmbeddingNet(embedding_dim=embedding_dim) #, freeze_backbone=freeze_backbone)

    def forward(self, x):
        return self.net(x)

