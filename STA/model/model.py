##
# @file   model.py
# @author Yi Guo
# @date   Jan 2026
#

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_mean_pool, GATConv
from torch_scatter import scatter_add
import numpy as np
import random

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
        #loop = torch.arange(N, device=edge_index.device, dtype=edge_index.dtype)
        #loop_edge_index = loop.unsqueeze(0).repeat(2, 1)
        #edge_index = torch.cat([edge_index, loop_edge_index], dim=1)

        # compute attention scores
        alpha_l = (x_proj * self.att_l).sum(dim=-1)  # [N, H]
        alpha_r = (x_proj * self.att_r).sum(dim=-1)  # [N, H]

        src, dst = edge_index
        # deterministic scatter_add
        e = alpha_l[src] + alpha_r[dst]  # [E, H]
        e = F.leaky_relu(e, negative_slope=0.2)
        e = torch.exp(e - e.max(dim=0, keepdim=True)[0])  # softmax numerator, stable

        # sum per destination node (deterministic)
        denom = scatter_add(e, dst.unsqueeze(-1).expand(-1, H), dim=0, dim_size=N)  # [N, H]
        denom = denom + 1e-16  # avoid div0
        alpha = e / denom[dst]  # [E, H]

        # message passing
        out = x_proj[src] * alpha.unsqueeze(-1)  # [E, H, D]
        out = scatter_add(out, dst.unsqueeze(-1).unsqueeze(-1).expand(-1, H, D), dim=0, dim_size=N)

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

    def forward(self, x, edge_index, batch):
        x = _normalize_pin_positions_by_driver(x, batch)

        for i, gat in enumerate(self.gat_layers):
            x = gat(x, edge_index)
            x = F.relu(x)
            if i < len(self.gat_layers) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)

        x = global_mean_pool(x, batch)
        x = self.norm(x)
        return x






class GATEncoder_bak(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_layers=2, heads=2, dropout=0.3):
        super().__init__()
        self.heads = heads
        self.hidden_feats = hidden_feats
        self.dropout = dropout

        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(
            GATConv(in_feats, hidden_feats // heads, heads=heads, concat=True)
        )

        for _ in range(num_layers):
            self.gat_layers.append(
                GATConv(hidden_feats, hidden_feats // heads, heads=heads, concat=True)
            )

        '''self.gat_layers.append(
            GATConv(hidden_feats, hidden_feats, heads=1, concat=True)
        ) '''

        self.norm = nn.LayerNorm(hidden_feats)

    def forward(self, x, edge_index, batch):
        x = _normalize_pin_positions_by_driver(x, batch)

        for i, gat in enumerate(self.gat_layers):
            x = gat(x, edge_index)
            x = F.relu(x)

            if i < len(self.gat_layers) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)

        x = global_mean_pool(x, batch)
        x = self.norm(x)
        return x


class NetDelayMLP(nn.Module):
    def __init__(self, hidden_feats, net_feats, out_feats, depth=2):
        super(NetDelayMLP, self).__init__()
        self.fc_hg_transform = nn.Linear(hidden_feats, net_feats)
        self.alpha = nn.Parameter(torch.tensor(10.0))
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


    def forward(self, hg, pin2pin):

        def smooth_abs(t, mu=3.0):
            return t * torch.tanh(t / (2.0 * mu))
        dx = pin2pin[:,0] - pin2pin[:,2] 
        dy = pin2pin[:,1] - pin2pin[:,3] 
        #diff_0 = smooth_abs(dx) 
        #diff_1 = smooth_abs(dy)
        
        diff_0 = torch.abs(pin2pin[:, 0] - pin2pin[:, 2])  # [N]
        diff_1 = torch.abs(pin2pin[:, 1] - pin2pin[:, 3])  # [N]      

        diff_0_b = smooth_abs(dx) 
        diff_1_b = smooth_abs(dy)
        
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
        #out = base
        out = F.softplus(out)
        #out = torch.clamp(out, min=50.0)
        #out = 4700.0 - F.softplus(4700.0 - out)

        return out

class NetDelayMLP_ab(nn.Module):
    def __init__(self, hidden_feats, out_feats, depth=2):
        super(NetDelayMLP_ab, self).__init__()
        input_dim = 4
        layers = []
        layers.append(nn.Linear(input_dim, hidden_feats))
        layers.append(nn.ReLU())
        self.wx = nn.Parameter(torch.tensor(27.0))
        self.wy = nn.Parameter(torch.tensor(11.0))

        for _ in range(depth): 
            layers.append(nn.Linear(hidden_feats, hidden_feats))
            #layers.append(nn.LayerNorm(hidden_feats))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_feats, input_dim))
        layers.append(nn.ReLU())

        self.mlp = nn.Sequential(*layers)
        self.norm_all_features = nn.LayerNorm(input_dim)

        self.out = nn.Sequential(
            nn.Linear(input_dim, hidden_feats),
            nn.ReLU(),
            nn.Linear(hidden_feats, out_feats)
        )


    def forward(self, pin2pin):
        diff_0 = torch.abs(pin2pin[:, 0] - pin2pin[:, 2])  # [N]
        diff_1 = torch.abs(pin2pin[:, 1] - pin2pin[:, 3])  # [N]
        
        pin2pin= torch.cat(
        [
            diff_0.unsqueeze(1),          # [N, 1]
            diff_1.unsqueeze(1),          # [N, 1]
            pin2pin[:, 4:]                # [N, D-4]
        ],
        dim=1
        )  # → [N, D-2]
        #all_features = self.norm_all_features(pin2pin) 
        base = self.wx * diff_0 + self.wy * diff_1 
        delta = self.out(self.mlp(pin2pin))
        delta = delta.squeeze(-1) 
        
        out = base + delta
        
        out = F.softplus(out)
        out = 3800.0 - F.softplus(3800.0 - out)
        
        return out
    

class NetDelayPredict(nn.Module):
    def __init__(self, in_feats, hidden_feats, net_feats, out_feats, depth=2, whetherGAT = True):
        super(NetDelayPredict, self).__init__()
        self.whetherGAT = whetherGAT
        if self.whetherGAT == True:
            self.netDelayMLP = NetDelayMLP(hidden_feats, net_feats, out_feats, depth)
            self.gcn = GATEncoder(in_feats, hidden_feats, depth, heads=2)
        else:
            self.netDelayMLP = NetDelayMLP_ab(hidden_feats, out_feats, depth)
        
    def forward(self, x, edge_index, batch, nodes_f):
        
        """ 
        x: net features [[x/y,type]...pin_num - 1]
        nodes_f pin2pin features: driver sink x/y , net cong, pin cong
        """
        
        if self.whetherGAT == True:
            h = self.gcn(x, edge_index, batch)
            return self.netDelayMLP(h, nodes_f)
        else:
            return self.netDelayMLP(nodes_f)
        



def set_seed(seed=42):
    random.seed(seed)                      
    np.random.seed(seed)                   
    torch.manual_seed(seed)                
    torch.cuda.manual_seed(seed)           
    torch.cuda.manual_seed_all(seed)       
    torch.backends.cudnn.deterministic = True   
    torch.backends.cudnn.benchmark = False      

if __name__ == '__main__':
    set_seed(42)
    
    in_feats = 2
    hidden_feats = 3
    net_feats = 4
    out_feats = 1
    batch_size = 2


    nodes1 = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    edge_index1 = [[0, 1, 2], [1, 2, 0]]
    data1 = Data(torch.tensor(nodes1, dtype=torch.float),
             torch.tensor(edge_index1, dtype=torch.long))


    nodes2 = [[0.5, 0.5], [0.2, 0.8]]
    edge_index2 = [[0], [1]]
    data2 = Data(torch.tensor(nodes2, dtype=torch.float),
             torch.tensor(edge_index2, dtype=torch.long))


    batch = Batch.from_data_list([data1, data2])




    nodes1_in = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    edge_index1_in = [[0, 1, 2], [1, 2, 0]]
    data1_in = Data(torch.tensor(nodes1, dtype=torch.float),
             torch.tensor(edge_index1, dtype=torch.long))


    nodes2_in = [[0.5, 0.5], [0.2, 0.8]]
    edge_index2_in = [[0], [1]]
    data2_in = Data(torch.tensor(nodes2, dtype=torch.float),
             torch.tensor(edge_index2, dtype=torch.long))


    batch_in = Batch.from_data_list([data1_in, data2_in])



    nodes_f = torch.randn(batch_size, 4)


    model = NetDelayPredict(in_feats=in_feats,
                             hidden_feats=hidden_feats,
                             net_feats=net_feats,
                             out_feats=out_feats,
                             whetherGAT=True)
    model.eval()

    parameters = model.parameters()
    
    total_num = [p.numel() for p in model.parameters()]
    trainable_num = [p.numel() for p in model.parameters() if p.requires_grad]

    print("Total parameters: {}".format(sum(total_num)))
    print("Trainable parameters: {}".format(sum(trainable_num)))
    whetherIn = torch.tensor([1, 0])
    print(batch.x)
    print(batch.edge_index)
    print(batch.batch)

    out= model(batch.x, batch.edge_index, batch.batch, nodes_f)
    print(out)
    



  
    
