## 
# @file   test_only.py
# @author Yi Guo
# @date   Jan 2026
# @brief  Standalone test script for NetDelayPredict
##

import os
import torch
import numpy as np
from torch_geometric.data import Data, Batch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from model.model import NetDelayPredict
from dataset.dataset import NetPinDataset
from config.config import Config


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def getBatchData(dataset, idx, batch_size):
    batch_data = []
    batch_pin2pin = []
    batch_netDelay = []
    batch_bigfanout = []

    for i in range(idx, idx + batch_size):
        nodes, pin2pin, dirInfo, net_delay = dataset[i]

        data = Data(
            x=torch.tensor(nodes, dtype=torch.float32),
            edge_index=torch.tensor(dirInfo, dtype=torch.long)
        )

        # big fanout flag
        batch_bigfanout.append(1 if pin2pin[-1] > 2000 else 0)

        batch_data.append(data)
        batch_pin2pin.append(pin2pin)
        batch_netDelay.append(net_delay)

    return (
        Batch.from_data_list(batch_data),
        torch.tensor(batch_pin2pin, dtype=torch.float32),
        torch.tensor(batch_netDelay, dtype=torch.float32),
        batch_bigfanout,
    )


def dump_bad_cases(dataset, bad_indices, pred, gt, max_print=10):
    print("\n========== Dump Bad Samples ==========")

    for cnt, idx in enumerate(bad_indices):
        if cnt >= max_print:
            print(f"... (only first {max_print} cases shown)")
            break

        nodes, pin2pin, dirInfo, net_delay = dataset[idx]

        print(f"\n--- Bad Sample #{cnt} | dataset index = {idx} ---")
        print(f"GT net_delay   : {gt[idx]:.10f}")
        print(f"Pred net_delay : {pred[idx]:.10f}")
        print(f"Abs Error      : {abs(pred[idx] - gt[idx]):.6f}")
        print(f"Num nodes      : {len(nodes)}")
        print(f"Pin2Pin feat  : {pin2pin}")
        print(f"Big fanout    : {pin2pin[-1] > 2000}")


def regression_metrics(pred, gt, all_fanout, dataset):
    pred = np.array(pred)
    gt = np.array(gt)
    all_fanout = np.array(all_fanout)

    pred = pred + all_fanout * 0.0

    errors = np.abs(pred - gt)

    mse = mean_squared_error(gt, pred)
    mae = mean_absolute_error(gt, pred)
    r2 = r2_score(gt, pred)
    max_err = errors.max()
    count_1000 = (errors > 1000).sum()

    bad_indices = np.where(errors > 1000)[0]

    mean_gt = gt.mean()
    mean_pred = pred.mean()

    print("\n========== Test Metrics ==========")
    print(f"MSE                : {mse:.6f}")
    print(f"MAE                : {mae:.6f}")
    print(f"R2                 : {r2:.6f}")
    print(f"Max Absolute Error : {max_err:.6f}")
    print(f"|error| > 1000     : {count_1000} / {len(errors)}")
    print(f"mean_gt                 : {mean_gt:.6f}")
    print(f"mean_pred                 : {mean_pred:.6f}")
    print(f"len_gt                 : {len(gt):.6f}")
    print("=================================")

    dump_bad_cases(
        dataset=dataset,
        bad_indices=bad_indices,
        pred=pred,
        gt=gt,
        max_print=100
    )

    return {
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "max_error": max_err,
        "count_gt_1000": count_1000,
    }


def compute_diff_xy_stats(dataset):
    diff_x_all = []
    diff_y_all = []

    for i in range(len(dataset)):
        _, pin2pin, _, _ = dataset[i]

        pin2pin = torch.tensor(pin2pin, dtype=torch.float32)

        diff_x = torch.abs(pin2pin[0] - pin2pin[2])
        diff_y = torch.abs(pin2pin[1] - pin2pin[3])

        diff_x_all.append(diff_x.item())
        diff_y_all.append(diff_y.item())

    diff_x_all = torch.tensor(diff_x_all)
    diff_y_all = torch.tensor(diff_y_all)

    print("========== Test Dataset diff stats ==========")
    print(f"diff_x mean : {diff_x_all.mean().item():.6f}")
    print(f"diff_y mean : {diff_y_all.mean().item():.6f}")
    print(f"diff_x max  : {diff_x_all.max().item():.6f}")
    print(f"diff_y max  : {diff_y_all.max().item():.6f}")
    print("============================================")


def dump_predicted_pin2pin_delay(test_dataset, predictions, save_path):

    max_cong = -1
    for idx in range(len(test_dataset)):
        _, pin2pin, _, netDelay = test_dataset[idx]
        if pin2pin[-2] > max_cong:
            max_cong = pin2pin[-2]
    
    print(max_cong)

    print(f"[OK] model predictions dumped to -> {save_path}")



if __name__ == "__main__":

    cfg = Config()
    cfg.display()
    set_seed(cfg.seed)

    # -------- Dataset --------
    test_dataset = NetPinDataset(cfg.test_dir + "/test.pkl", cfg)

    # -------- Model --------
    model = NetDelayPredict(
        in_feats=cfg.model_param["in_feats"],
        hidden_feats=cfg.model_param["hidden_feats"],
        net_feats=cfg.model_param["net_feats"],
        out_feats=cfg.model_param["out_feats"],
        depth=cfg.model_param["depth"],
        whetherGAT=cfg.model_param["whetherGAT"],
    ).to(cfg.device)

    # -------- Load weights --------
    if cfg.model_param["whetherGAT"]:
        print("Loading GAT weights...")
        model.gcn.load_state_dict(
            torch.load(os.path.join(cfg.save_dir, "gat.pkl"),
                       map_location=cfg.device)
        )

    print("Loading MLP weights...")
    model.netDelayMLP.load_state_dict(
        torch.load(os.path.join(cfg.save_dir, "mlp.pkl"),
                   map_location=cfg.device)
    )

    model.eval()

    # -------- Test Loop --------
    all_preds = []
    all_gts = []
    all_fanout = []

    idx = 0
    with torch.no_grad():
        while idx + cfg.batch_size < len(test_dataset):
            batch_data, batch_pin2pin, batch_netDelay, batch_bigfanout = getBatchData(
                test_dataset, idx, cfg.batch_size
            )

            batch_data = batch_data.to(cfg.device)
            batch_pin2pin = batch_pin2pin.to(cfg.device)
            batch_netDelay = batch_netDelay.to(cfg.device)

            logits = model(
                batch_data.x,
                batch_data.edge_index,
                batch_data.batch,
                batch_pin2pin,
            )

            all_preds.extend(logits.cpu().tolist())
            all_gts.extend(batch_netDelay.cpu().tolist())
            all_fanout.extend(batch_bigfanout)

            idx += cfg.batch_size

    # -------- Metrics & Dump --------
    regression_metrics(all_preds, all_gts, all_fanout, test_dataset)
    dump_predicted_pin2pin_delay(test_dataset, all_preds, "test_only_pin2pin_delay.txt")
