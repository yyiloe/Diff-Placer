##
# @file   train.py
# @author Yi Guo
# @date   Jan 2026
#


import os

import torch
from torch import nn
import torch.nn.functional as F
from model.model import NetDelayPredict
from dataset.dataset import NetPinDataset
from torch_geometric.data import Data, Batch
from config.config import Config
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from tqdm import tqdm
import random
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
from collections import defaultdict
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import math


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    #torch.backends.cudnn.deterministic = True42
    #torch.backends.cudnn.benchmark = False
    #torch.use_deterministic_algorithms(True, warn_only=True)
    
    #os.environ['PYTHONHASHSEED'] = str(seed)
    #os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    

def getBatchData(dataset, id, batch):
    batch_data = []
    batch_pin2pin = []
    batch_netDelay = []

    for i in range(id, id + batch):
        nodes, pin2pin, dirInfo, net_delay = dataset.__getitem__(i)
        data_temp = Data(torch.tensor(nodes, dtype=torch.float32), torch.tensor(dirInfo, dtype=torch.long))
        batch_data.append(data_temp)
        batch_pin2pin.append(pin2pin)
        batch_netDelay.append(net_delay)
        
    return Batch.from_data_list(batch_data), torch.tensor(batch_pin2pin, dtype=torch.float32), torch.tensor(batch_netDelay, dtype=torch.float32)


def getRegressionMetric(all_logits_net_delays, all_net_delays):
    
    #all_logits_net_delays = np.expm1(all_logits_net_delays)
    #all_net_delays = np.expm1(all_net_delays)
    
    mse = mean_squared_error(all_net_delays, all_logits_net_delays)
    mae = mean_absolute_error(all_net_delays, all_logits_net_delays)
    errors = np.abs(np.array(all_net_delays) - np.array(all_logits_net_delays))
    max_absolute_error = np.max(errors)
    count = (errors > 1000).sum().item()
    
    
    r2 = r2_score(all_net_delays, all_logits_net_delays)

    tqdm.write(f"MSE_net_delay: {mse:.6f}")
    tqdm.write(f"MAE_net_delay: {mae:.6f}")
    tqdm.write(f"R2_net_delay Score: {r2:.6f}")
    tqdm.write(f"max mae: {max_absolute_error:.6f}")
    tqdm.write(f"mae > 1000 count: {count:.6f}, all : {len(errors)}")

    return r2, mae


def plot(all_logits_logic_delays, all_logic_delays, save_dir):
    assert len(all_logits_logic_delays) == len(all_logic_delays)

    indices = np.arange(len(all_logic_delays))
    bar_width = 0.35

    plt.figure(figsize=(12, 6))

    plt.bar(indices, all_logic_delays, width=bar_width, label='logic delay', color='lightgreen')
    plt.bar(indices + bar_width, all_logits_logic_delays, width=bar_width, label='logits logic delay', color='orange')

    plt.xlabel('sample index')
    plt.ylabel('logic delay')
    plt.title('comparision logic delay with logits logic delay')
    plt.xticks(indices + bar_width / 2, [str(i) for i in indices])
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'logic_delay_comparison.png')
    plt.savefig(save_path, dpi=300)

    plt.show()
    





if __name__ == "__main__":

    cfg = Config()
    cfg.display()
    set_seed(cfg.seed)
    
    train_dataset = NetPinDataset(cfg.train_dir + '/train.pkl', cfg)
    val_dataset = NetPinDataset(cfg.val_dir + '/val.pkl', cfg)
    test_dataset = NetPinDataset(cfg.test_dir + '/test.pkl', cfg)
    
    model = NetDelayPredict(in_feats=cfg.model_param['in_feats'], hidden_feats=cfg.model_param['hidden_feats'], net_feats=cfg.model_param['net_feats'], out_feats=cfg.model_param['out_feats'], depth=cfg.model_param['depth'], whetherGAT=cfg.model_param['whetherGAT'])
    
    model = model.to(cfg.device)
    parameters = model.parameters()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), cfg.learning_rate)
    
    total_num = [p.numel() for p in model.parameters()]
    trainable_num = [p.numel() for p in model.parameters() if p.requires_grad]

    print("Total parameters: {}".format(sum(total_num)))
    print("Trainable parameters: {}".format(sum(trainable_num)))
    
    
    if cfg.lr_scheduler == "step":
        scheduler = StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)
    elif cfg.lr_scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs)
    else:
        scheduler = None
    
    
    ##start training##
    print('Start training...')
    

    model.train()
    
    best_net_mae = 1000000
    saved_epoch = 0

    test_count = 0
    for epoch in range(0, cfg.num_epochs):
        total_loss_net = 0.0
        total_count_net = 0
        total_steps = len(train_dataset) // cfg.batch_size
        pbar = tqdm(total=total_steps, desc="Training")
        index = 0

        while index + cfg.batch_size < train_dataset.__len__():
            batch_data, batch_pin2pin, batch_netDelay = getBatchData(train_dataset, index, cfg.batch_size)
            batch_data = batch_data.to(cfg.device)
            batch_pin2pin = batch_pin2pin.to(cfg.device)
            batch_netDelay = batch_netDelay.to(cfg.device)
            
            optimizer.zero_grad()
            logits = model(batch_data.x, batch_data.edge_index, batch_data.batch, batch_pin2pin)
            #loss_sum = F.mse_loss(logits, batch_netDelay)


            threshold = 1000.0
            high_delay_weight = 1.0  

            per_sample_loss = F.mse_loss(
               logits,
               batch_netDelay,
               reduction='none'
            )

            weights = torch.ones_like(batch_netDelay)
            weights[batch_netDelay > threshold] = high_delay_weight

            loss_sum = (per_sample_loss * weights).mean()
            loss_sum.backward()
            optimizer.step()
            
            
            #### calcutelate training loss for debug###
            total_loss_net += loss_sum * cfg.batch_size
            total_count_net += cfg.batch_size
            index = index + cfg.batch_size
            pbar.update(1)
        pbar.close()    
        
        if scheduler != None:
            scheduler.step()
        else:
            if epoch != 0 and epoch % 50 == 0:
                for p in optimizer.param_groups:
                    p['lr'] *= 0.8            
        tqdm.write("==============={}===============".format(epoch))
        tqdm.write("ave loss mse NetDelay = {}".format(total_loss_net / total_count_net))
        tqdm.write("start val.......................")
        
        
        ##start value##
        model.eval()
        index = 0
        all_logits_net_delays = []
        all_net_delays = []
        with torch.no_grad():
            while index + cfg.batch_size < val_dataset.__len__():
                batch_data, batch_pin2pin, batch_netDelay = getBatchData(val_dataset, index, cfg.batch_size )
                batch_data = batch_data.to(cfg.device)
                batch_pin2pin = batch_pin2pin.to(cfg.device)
                batch_netDelay = batch_netDelay.to(cfg.device)
                
                logits = model(batch_data.x, batch_data.edge_index, batch_data.batch, batch_pin2pin)
                loss_sum = F.mse_loss(logits, batch_netDelay)
                all_net_delays.extend(batch_netDelay.detach().cpu().tolist())
                all_logits_net_delays.extend(logits.detach().cpu().tolist())
                index = index + cfg.batch_size
    
        ##calculate mae mse R2 for logic and net delay##
        r2, mae = getRegressionMetric(all_logits_net_delays, all_net_delays)

        if best_net_mae > mae:
            best_net_mae = mae
            saved_epoch_net = epoch
            if cfg.model_param["whetherGAT"] == True:
                torch.save(model.gcn.state_dict(), "{}/gat.pkl".format(cfg.save_dir))
            torch.save(model.netDelayMLP.state_dict(), "{}/mlp.pkl".format(cfg.save_dir))


        if test_count % 5 == 0:
        #### test #####
         index = 0
         all_logits_net_delays = []
         all_net_delays = []
         with torch.no_grad():
            while index + cfg.batch_size < test_dataset.__len__():
                batch_data, batch_pin2pin, batch_netDelay = getBatchData(test_dataset, index, cfg.batch_size)
                batch_data = batch_data.to(cfg.device)
                batch_pin2pin = batch_pin2pin.to(cfg.device)
                batch_netDelay = batch_netDelay.to(cfg.device)
                logits = model(batch_data.x, batch_data.edge_index, batch_data.batch, batch_pin2pin)
                loss_sum = F.mse_loss(logits, batch_netDelay)
                
                all_net_delays.extend(batch_netDelay.detach().cpu().tolist())
                all_logits_net_delays.extend(logits.detach().cpu().tolist())
                index = index + cfg.batch_size

            ##calculate mae mse R2 for logic and net delay##
            tqdm.write("===============test=================")
            r2, mae = getRegressionMetric(all_logits_net_delays, all_net_delays)
            tqdm.write("=============test end=================")
            #### test end #####     
        test_count += 1
        
        tqdm.write("best_mae_net: {}, saved in epoch {}".format(round(best_net_mae,6), saved_epoch_net))
        tqdm.write("================================")

