##
# @file   timing_model.py
# @author Yi Guo
# @date   2026 Jan 
# @brief  The main file implementing the differentiable timing model
#

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, GATConv
import numpy as np
import random
from torch_scatter import scatter_add

import torch
import torch.nn as nn
import torch.nn.functional as F

def _normalize_pin_positions_by_driver(x, batch):
    """Express each net's pin coordinates relative to its own last (driver) pin."""
    if x.size(0) == 0:
        return x

    graph_end = torch.ones(batch.size(0), dtype=torch.bool, device=batch.device)
    graph_end[:-1] = batch[:-1] != batch[1:]
    driver_indices = graph_end.nonzero(as_tuple=True)[0]
    driver_xy = x[driver_indices, :2]
    relative_xy = torch.abs(x[:, :2] - driver_xy[batch])
    scale = x.new_tensor([100.0, 300.0])
    return torch.cat((relative_xy / scale, x[:, 2:]), dim=1)

class DeterministicGATLayer(nn.Module):
    """ 
    @brief A manually implemented GAT layer that uses a deterministic algorithm 
    to avoid fluctuations in timing results due to nondeterministic errors.
    """
    def __init__(self, in_feats, out_feats, heads=2, concat=True):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.heads = heads
        self.concat = concat

        self.lin = nn.Linear(in_feats, out_feats * heads)
        self.att_l = nn.Parameter(torch.Tensor(1, heads, out_feats))
        self.att_r = nn.Parameter(torch.Tensor(1, heads, out_feats))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_l)
        nn.init.xavier_uniform_(self.att_r)

    def forward(self, x, edge_index):
        """
        x: [N, F_in]
        edge_index: [2, E] long
        returns: [N, F_out] if concat else [N, F_out*heads]
        """
        N = x.size(0)
        H = self.heads
        D = self.out_feats

        x_proj = self.lin(x)  # [N, H*D]
        x_proj = x_proj.view(N, H, D)


        # Keep each node's own state while preserving directed net edges.
        loop = torch.arange(N, device=edge_index.device, dtype=edge_index.dtype)
        loop_edge_index = loop.unsqueeze(0).repeat(2, 1)
        edge_index = torch.cat([edge_index, loop_edge_index], dim=1)

        # compute attention scores
        alpha_l = (x_proj * self.att_l).sum(dim=-1)  # [N, H]
        alpha_r = (x_proj * self.att_r).sum(dim=-1)  # [N, H]

        src, dst = edge_index
        # deterministic scatter_add
        e = alpha_l[src] + alpha_r[dst]  # [E, H]
        e = F.leaky_relu(e, negative_slope=0.2)
        e = torch.exp(e - e.max(dim=0, keepdim=True)[0])  # softmax numerator, stable

        torch.use_deterministic_algorithms(False)
        # sum per destination node (deterministic)
        denom = scatter_add(e, dst.unsqueeze(-1).expand(-1, H), dim=0, dim_size=N)  # [N, H]
        torch.use_deterministic_algorithms(True)
        denom = denom + 1e-16  # avoid div0
        alpha = e / denom[dst]  # [E, H]

        # message passing
        out = x_proj[src] * alpha.unsqueeze(-1)  # [E, H, D]
        torch.use_deterministic_algorithms(False)
        out = scatter_add(out, dst.unsqueeze(-1).unsqueeze(-1).expand(-1, H, D), dim=0, dim_size=N)
        torch.use_deterministic_algorithms(True)

        if self.concat:
            out = out.reshape(N, H*D)
        else:
            out = out.mean(dim=1)  # average over heads

        return out


class GATEncoder(nn.Module):

    def __init__(self, in_feats, hidden_feats, num_layers=2, heads=2, dropout=0.3):
        super().__init__()
        self.heads = heads
        self.hidden_feats = hidden_feats
        self.dropout = dropout

        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(
            DeterministicGATLayer(in_feats, hidden_feats // heads, heads=heads, concat=True)
        )
        for _ in range(num_layers):
            self.gat_layers.append(
                DeterministicGATLayer(hidden_feats, hidden_feats // heads, heads=heads, concat=True)
            )

        self.norm = nn.LayerNorm(hidden_feats)

    def deterministic_mean_pool(self, x, batch):
        change = torch.ones(batch.size(0), dtype=torch.bool, device=batch.device)
        change[1:] = batch[1:] != batch[:-1]
        starts = change.nonzero(as_tuple=True)[0]
        ends = torch.cat([starts[1:], batch.new_tensor([batch.size(0)])])

        prefix = x.cumsum(dim=0)
        sums = prefix[ends - 1]
        has_prev = starts > 0
        sums[has_prev] = sums[has_prev] - prefix[starts[has_prev] - 1]

        counts = (ends - starts).to(x.dtype).unsqueeze(1)
        return sums / counts

    def forward(self, x, edge_index, batch):
        x = _normalize_pin_positions_by_driver(x, batch)

        for i, gat in enumerate(self.gat_layers):
            x = gat(x, edge_index)
            x = F.relu(x)
            if i < len(self.gat_layers) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        torch.use_deterministic_algorithms(False)
        x = global_mean_pool(x.double(), batch).float()
        #x = global_mean_pool(x, batch)
        torch.use_deterministic_algorithms(True)
        x = self.norm(x)
        return x


class NetDelayMLP(nn.Module):
    def __init__(self, hidden_feats, net_feats, out_feats, depth=2):
        super(NetDelayMLP, self).__init__()
        self.fc_hg_transform = nn.Linear(hidden_feats, net_feats)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        input_dim = net_feats + 4
        
        ## form DreamPlaceFPGA(Timing-Driven)
        self.wx = nn.Parameter(torch.tensor(27.0))
        self.wy = nn.Parameter(torch.tensor(11.0))
        self.cross = nn.Parameter(torch.tensor(100.0))
        layers = []
        layers.append(nn.Linear(input_dim, hidden_feats))
        layers.append(nn.ReLU())

        for _ in range(depth): 
            layers.append(nn.Linear(hidden_feats, hidden_feats))
            #layers.append(nn.LayerNorm(hidden_feats))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_feats, input_dim))
        layers.append(nn.ReLU())

        self.mlp = nn.Sequential(*layers)
        self.norm_hg = nn.LayerNorm(net_feats)
        #self.norm_all_features = nn.LayerNorm(input_dim)

        self.out = nn.Sequential(
            nn.Linear(input_dim, hidden_feats),
            nn.ReLU(),
            nn.Linear(hidden_feats, out_feats)
        )
        self.register_buffer(
            "clock_boundaries",
            torch.tensor([29.0, 65.0, 102.0, 139.0])
        )


    def forward(self, hg, pin2pin, accruate = False):
        
        '''def smooth_abs(t, mu=15.0): 
            return mu * torch.logaddexp(t/mu, -t/mu) 
        dx = pin2pin[:,0] - pin2pin[:,2] 
        dy = pin2pin[:,1] - pin2pin[:,3] 
        diff_0 = smooth_abs(dx) 
        diff_1 = smooth_abs(dy)'''

        def smooth_abs(t, mu=3.0):
            return t * torch.tanh(t / (2.0 * mu))
        
        diff_0 = torch.abs(pin2pin[:, 0] - pin2pin[:, 2])  # [N]
        diff_1 = torch.abs(pin2pin[:, 1] - pin2pin[:, 3])  # [N]
        
        if accruate == False:
            diff_0_b = smooth_abs(diff_0) 
            diff_1_b = smooth_abs(diff_1)
        else:
            diff_0_b = diff_0
            diff_1_b = diff_1
        
        x0 = pin2pin[:, 0].unsqueeze(1)  # [N,1]
        x2 = pin2pin[:, 2].unsqueeze(1)  # [N,1]

        x_min = torch.minimum(x0, x2)
        x_max = torch.maximum(x0, x2)

        cross_region = (
            (self.clock_boundaries > x_min) &
            (self.clock_boundaries <= x_max)
        ).sum(dim=1).float().unsqueeze(1)  # [N,1]

        
        pin2pin= torch.cat(
        [
            diff_0.unsqueeze(1),          # [N, 1]
            diff_1.unsqueeze(1),          # [N, 1]
            pin2pin[:, 4:],                # [N, D-4]
        ],
        dim=1
        )  # → [N, D-2]
    
        #pin2pin[:, 2] = pin2pin[:, 2] / 100.0
        hg_transformed = self.fc_hg_transform(hg)
        hg_transformed = self.norm_hg(hg_transformed)
        hg_transformed = F.relu(hg_transformed)
        hg_transformed = self.alpha * hg_transformed  

        all_features = torch.cat((hg_transformed, pin2pin), dim=1)
        #all_features = self.norm_all_features(all_features)
        base = self.wx * diff_0_b + self.wy * diff_1_b

        delta = self.out(self.mlp(all_features))
        delta = delta.squeeze(-1) 
        
        out = base + delta + self.cross * cross_region.squeeze(1)
        
        out = F.softplus(out)
        #out = torch.clamp(out, min=50.0)
        #out = 4700.0 - F.softplus(4700.0 - out)

        return out
    
  

class TimingModel(nn.Module):
    """ 
    @brief build timing model and lookups
    """
    def __init__(self, device, weight_path, gat_in_feats, gat_net_feats, timing_model_depth, timing_model_hidden_feats, tmodel_logic, flat_net2pin_diff, flat_net2pin_start, flat_net2pin_feats, flat_net2pin_batch_mask, flat_net2pin_inbatch_mask, flat_net_dir_inbatch_info, flat_tnet2pin, tnet2net, route_utilization_map):
        """
        @brief initialization
        @param 
        """
        super(TimingModel, self).__init__()
        
        self.device = device
        self.weight_path = weight_path
        
        ### param consistent with STA
        self.gat = GATEncoder(in_feats = gat_in_feats, hidden_feats = timing_model_hidden_feats, num_layers = timing_model_depth, heads=2).to(self.device)
        self.mlp = NetDelayMLP(hidden_feats = timing_model_hidden_feats, net_feats = gat_net_feats, out_feats = 1, depth=timing_model_depth).to(self.device)
        self.load_weights()
        
        self.flat_net2pin_diff = torch.tensor(flat_net2pin_diff, dtype=torch.long, device=self.device)
        self.flat_net2pin_start = torch.tensor(flat_net2pin_start, dtype=torch.long, device=self.device)
        self.flat_net2pin_feats = torch.tensor(flat_net2pin_feats, dtype=torch.float32, device=self.device)
        self.flat_net2pin_batch_mask = torch.tensor(flat_net2pin_batch_mask, dtype=torch.long, device=self.device)
        self.flat_tnet2pin = torch.tensor(flat_tnet2pin, dtype=torch.long, device=self.device)
        self.tnet2net = torch.tensor(tnet2net, dtype=torch.long, device=self.device)
        self.batch_size = flat_net2pin_inbatch_mask[-1][-1] + 1
        self.tnet_nums = self.flat_tnet2pin.numel() // 2
        
        self.flat_net_pin_num = self.flat_net2pin_start[1:] - self.flat_net2pin_start[:-1]
        self.tnet_pin_num = self.flat_net_pin_num[tnet2net]
        
        self.tnet2pin_2d = self.flat_tnet2pin.view(self.tnet_nums, 2)
        self.tnet2pin_xy_idx = torch.stack((self.tnet2pin_2d , self.tnet2pin_2d + flat_net2pin_start[-1]), dim=-1)
        
        self.num_batches = int(self.flat_net2pin_batch_mask.max().item()) + 1
        
        self.batch2pin_idx = [
            (self.flat_net2pin_batch_mask == b).nonzero(as_tuple=True)[0]
            for b in range(self.num_batches)
        ]
        self.flat_net2pin_inbatch_mask_tensors = [
            torch.tensor(x, dtype=torch.long, device=device)
            for x in flat_net2pin_inbatch_mask
        ]
        self.flat_net_dir_inbatch_info_tensors = [
            torch.tensor(x, dtype=torch.long, device=device)
            for x in flat_net_dir_inbatch_info
        ]
        ## tmodel_logic is a conventional timing model that computes logic delay and net delay.
        self.tmodel_logic = tmodel_logic
        self.route_utilization_map = route_utilization_map
    
    def forward(self, pos, accurate = False):
        
        """ 
        @brief return netDelay
        """
        flat_net_info = self.gat_inference(pos)
        net_delays = self.mlp_inference(pos, flat_net_info, accurate)
        return net_delays
    
    def gat_inference(self, pos):
        """
        @brief GAT inference: pin-level -> net-level features
        @return flat_net_info: [num_nets, hg_dim]
        """

        # pin position
        x_idx = self.flat_net2pin_diff
        y_idx = self.flat_net2pin_diff + self.flat_net2pin_start[-1]
        pin_x = pos[x_idx]
        pin_y = pos[y_idx]
        pin_xy = torch.stack([pin_x, pin_y], dim=1)

        # pin features
        flat_net2pin_feats_input = torch.cat(
            [pin_xy, self.flat_net2pin_feats],
            dim=1
        )

        flat_net_info = []

        for batch_id in range(self.num_batches):
            with torch.no_grad():
                pin_idx = self.batch2pin_idx[batch_id]
                batch_pin_feats = flat_net2pin_feats_input[pin_idx]
                batch_batch = self.flat_net2pin_inbatch_mask_tensors[batch_id]
                batch_dir   = self.flat_net_dir_inbatch_info_tensors[batch_id]

                batch_nets_info = self.gat(
                    batch_pin_feats,
                    batch_dir,
                    batch_batch
                ).to(self.device)
            flat_net_info.append(batch_nets_info)

        flat_net_info = torch.cat(flat_net_info, dim=0)
        return flat_net_info
    
    def mlp_inference(self, pos, flat_net_info, accurate = False):
        """
        @brief MLP inference: tnet-level features -> net delay
        """
        # tnet-level net embedding
        tnet_info = flat_net_info[self.tnet2net]

        # tnet pin positions
        tnet_pin_pos = pos[self.tnet2pin_xy_idx].view(self.tnet_nums, 4)

        psum = self.route_utilization_map.cumsum(dim=0).cumsum(dim=1)

        sx = tnet_pin_pos[:, 0]
        sy = tnet_pin_pos[:, 1]
        tx = tnet_pin_pos[:, 2]
        ty = tnet_pin_pos[:, 3]

        W, H = psum.shape

        xl = torch.minimum(sx, tx).long().clamp(0, W - 1)
        xh = torch.maximum(sx, tx).long().clamp(0, W - 1)
        yl = torch.minimum(sy, ty).long().clamp(0, H - 1)
        yh = torch.maximum(sy, ty).long().clamp(0, H - 1)

        xl_1 = (xl - 1).clamp(0, W - 1)
        yl_1 = (yl - 1).clamp(0, H - 1)

        A = psum[xh, yh]
        B = psum[xl_1, yh]
        C = psum[xh, yl_1]
        D = psum[xl_1, yl_1]

        mask_x = (xl > 0).to(psum.dtype)
        mask_y = (yl > 0).to(psum.dtype)

        rect_sum = A - B * mask_x - C * mask_y + D * (mask_x * mask_y)
        #rect_sum = torch.zeros_like(rect_sum, dtype=torch.float32)
        grid_area = ((xh - xl + 1) * (yh - yl + 1)).to(psum.dtype)
        route_utilization_avg = rect_sum / grid_area
        tnet_feat = torch.cat(
            [
                tnet_pin_pos,                    # [T, 4]
                route_utilization_avg.unsqueeze(1),            # [T, 1]
                self.tnet_pin_num.unsqueeze(1)    # [T, 1]
            ],
            dim=1
        )  # [T, 6]

        '''diff_x = torch.abs(tnet_pin_pos[:, 0] - tnet_pin_pos[:, 2])
        diff_y = torch.abs(tnet_pin_pos[:, 1] - tnet_pin_pos[:, 3])
        print("pos size:", pos.size())
        print("self.flat_net2pin_start", self.flat_net2pin_start[-1])
        print("RUNTIME diff_x mean:", diff_x.mean())
        print("RUNTIME diff_x max:", diff_x.max())
        print("RUNTIME diff_y mean:", diff_y.mean())
        print("RUNTIME diff_y max:", diff_y.max())'''


        net_delays = []
        for start in range(0, self.tnet_nums, self.batch_size):
            end = min(start + self.batch_size, self.tnet_nums)
            cur_bs = end - start

            batch_pin2pin = tnet_feat[start:end]
            batch_hg = tnet_info[start:end]

            if cur_bs < self.batch_size:
                pad_n = self.batch_size - cur_bs
                batch_pin2pin = torch.cat(
                    [
                        batch_pin2pin,
                        torch.zeros(
                            pad_n,
                            batch_pin2pin.size(1),
                            device=self.device,
                            dtype=batch_pin2pin.dtype
                        )
                    ],
                    dim=0
                )
                batch_hg = torch.cat(
                    [
                        batch_hg,
                        torch.zeros(
                            pad_n,
                            batch_hg.size(1),
                            device=self.device,
                            dtype=batch_hg.dtype
                        )
                    ],
                    dim=0
                )
            #batch_hg = torch.zeros_like(batch_hg, dtype=torch.float32)

            batch_out = self.mlp(batch_hg, batch_pin2pin, accurate)
        
            net_delays.append(batch_out[:cur_bs])
        net_delays = torch.cat(net_delays, dim=0)
        
        assert(len(net_delays) == self.tnet_nums)

        '''self._dump_fp = open("runtime_pin2pin_delay.txt", "w")
        for i in range(self.tnet_nums):
            pin2pin = tnet_feat[i].detach().cpu().numpy()
            delay = net_delays[i].item() if i < len(net_delays) else 0.0

            pin2pin_str = "[" + ", ".join([f"{int(v)}" for v in pin2pin]) + "]"
            delay_str = f"{int(delay)}"

            self._dump_fp.write(f"{pin2pin_str} {delay_str}\n")'''

        '''mask = self.matched_data != 0
        net_delays[mask] = self.matched_data[mask]'''

        return net_delays
    
    def load_weights(self):
        
        gat_path = os.path.join(self.weight_path, "gat.pkl")
        mlp_path = os.path.join(self.weight_path, "mlp.pkl")

        gat_state = torch.load(gat_path, map_location=self.device)
        self.gat.load_state_dict(gat_state)

        mlp_state = torch.load(mlp_path, map_location=self.device)
        self.mlp.load_state_dict(mlp_state)

        self.gat.eval()
        self.mlp.eval()

        self.matched_data = self.load_matched_file('/home/user/doc/gy/Diff-Placer/DREAMPlaceFPGA/dreamplacefpga/ops/timing_model_diff/matched_pin2pin_delay.txt')
    
    def load_matched_file(self, matched_file):
        matched_data = []

        with open(matched_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                matched_data.append(int(line))
            except ValueError:
                print(f"Skipping invalid line in {matched_file}: {line}")

        return torch.tensor(matched_data, dtype=torch.float32).to(self.device)


        
        
        
