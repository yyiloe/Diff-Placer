##
# @file   config.py
# @author Yi Guo
# @date   Jan 2026
#

import os
import torch

class Config:
    def __init__(self):
        self.data_root = "path/Diff-Placer/STA/dataset/processed_data"
        self.train_dir = os.path.join(self.data_root, "train")
        self.val_dir = os.path.join(self.data_root, "val")
        self.test_dir = os.path.join(self.data_root, "test")
        self.save_dir = "path/Diff-Placer/STA/model/weight"

        self.batch_size = 4096
        self.num_epochs = 15     #15 loop   30 norm

        self.learning_rate = 1e-3
        self.weight_decay = 1e-4
        self.lr_scheduler = 'cosine' 
        self.step_size = 50
        self.gamma = 0.95

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.seed = 1000
        
        self.model_param = {"in_feats": 13, "hidden_feats": 24, "net_feats": 3, "out_feats": 1, "depth": 1, "whetherGAT": True}
        self.figure_save_dir = 'path/Diff-Placer/STA/figure'
        self.max_gat_fanout = 1000

    def display(self):
        print("========= Configurations =========")
        for attr, value in self.__dict__.items():
            print(f"{attr}: {value}")
        print("==================================")
