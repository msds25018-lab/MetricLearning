#imports testing for environment packages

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

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

from scipy.spatial import distance
from collections import defaultdict


print("import successful")

# The imports above are for testing if the environment has all the requried libraries and packages installed

# Below is the actual model.py code
#-----------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50 #importing the resnet50 backbone
