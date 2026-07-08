##
# @file   timing_diff.py 
# @author Yi Guo
# @date   2026 Jan
# @brief  Main file implementing differentiable STA for timing-driven placement.
#

import os
import math
import sys
import torch
from torch_scatter import scatter_logsumexp
from torch.autograd import Function
from torch import nn
import numpy as np
from matplotlib import pyplot as plt
import dreamplacefpga.ops.timing_diff.sta_back_cuda as sta_back_cuda 
import dreamplacefpga.configure as configure
if configure.compile_configurations["CUDA_FOUND"] == "TRUE": 
    import dreamplacefpga.ops.timing.timer_cuda as timer_cuda
import pickle
import logging
import time
import pdb



class TimingDiff(nn.Module):
    def __init__(self, timing_graph, placedb, pin2node_map, tnet2net, num_threads, device):
        """
        @brief Initialize the feedback module that inherits from the
         base neural network module in torch framework.
        @param timer the Timer python object, incuding the timing model and lookups
        @param tnet2net the mapping from timing net to net
        @param tnet_criticality the criticality of each timing net
        @param tnet_weights the weights of each timing net
        @param criticality_exp the criticality exponent
        @param device the device gpu or cpu
        """
        super(TimingDiff, self).__init__()
        self.timing_graph = timing_graph
        self.placedb = placedb
        self.pin2node_map = pin2node_map
        self.num_bins_y = placedb.num_routing_grids_y
        self.tnet2net = tnet2net
        self.SUPER_SOURCE = self.timing_graph.num_vertices
        self.SUPER_SINK = self.timing_graph.num_vertices + 1
        self.num_threads = num_threads
        self.device=device
        ### debug ### 
        self.build_tensors()
        self.max_violation_path = 0
        self.S_ema = None

    def build_tensors(self):
        """
        @brief build timing graph tensors
        @param pos the position of pins
        """
        tt = time.time()
        self.vertex2pin, \
        self.tnet2src, \
        self.tnet2dst, \
        self.flat_vertex2pred, \
        self.flat_vertex2pred_start, \
        self.flat_vertex2succ, \
        self.flat_vertex2succ_start, \
        self.is_high_fanout, \
        self.vertex_logic_delays, \
        self.flat_levelized_vertices, \
        self.flat_levelized_vertices_start = self.timing_graph.build_timing_graph_tensors(self.device)
        self.pin2node_map = torch.as_tensor(
            self.placedb.pin2node_map,
            dtype=torch.long,
            device=self.device
        )
        logging.info("Convert timing graph to tensors takes %.2f seconds" % (time.time() - tt))
    
    def preprocess_timing_grad(self, slacks, wns_loss, tns_loss, S0 = 15.0, beta = 0.3):
        
        S0 = torch.tensor(S0, device=wns_loss.device, dtype=wns_loss.dtype)


        violation = (slacks < 0).to(slacks.dtype)
        S = violation.mean()

        if self.max_violation_path < S:
            self.max_violation_path = S

        S = S / (self.max_violation_path + 1e-6)

        if self.S_ema is None:
            self.S_ema = S.clone().to(wns_loss.device, dtype=wns_loss.dtype)
        self.S_ema = beta * S + (1 - beta) * self.S_ema

        alpha = torch.log(1 + S0 * self.S_ema) / torch.log(1 + S0)

        alpha = torch.clamp(alpha, min=0.4, max=1)
        #alpha = 1

        return (1- alpha) * wns_loss + alpha * tns_loss

    
    def forward(self, tnet2netdelays):
        at_vertices = torch.zeros(self.timing_graph.num_vertices, device=self.device)
        vertex_net_delays = torch.zeros(self.timing_graph.num_vertices, dtype=torch.float32, device=self.device)
        vertex_net_delays[self.tnet2dst.long()] = (tnet2netdelays).squeeze(-1)
        
        #forward
        for level in range(2, self.flat_levelized_vertices_start.numel() - 2):

            level_vertices = self.flat_levelized_vertices[self.flat_levelized_vertices_start[level]:self.flat_levelized_vertices_start[level+1]].long()
            ## If any predecessor of a vertex belongs to the same node, the corresponding connection is classified as a logic net.
            
            pred_start = self.flat_vertex2pred_start[level_vertices].long()
            pred_vertices = self.flat_vertex2pred[pred_start].long()

            pred_nodes = self.pin2node_map[self.vertex2pin[pred_vertices].long()]
            level_nodes = self.pin2node_map[self.vertex2pin[level_vertices].long()]
            tnet_mask = (pred_nodes != level_nodes).bool()

            # for tnet delay forward

            lv = level_vertices[tnet_mask]
            pv = pred_vertices[tnet_mask]
            at_vertices[lv] = ( at_vertices[pv] + vertex_net_delays[lv] + self.vertex_logic_delays[lv] )

            # for logic delay forward

            logic_mask = ~tnet_mask.bool()
            logic_vertices = level_vertices[logic_mask]
            if logic_vertices.numel() == 0:
                continue

            pred_start = self.flat_vertex2pred_start[logic_vertices].long()
            pred_end   = self.flat_vertex2pred_start[logic_vertices + 1].long()
            lengths = pred_end - pred_start

            num_lv = logic_vertices.numel()
            max_len = lengths.max().item()
            base = pred_start.unsqueeze(1) 
            offset = torch.arange(max_len, device=self.device)
            mask = offset.unsqueeze(0) < lengths.unsqueeze(1)

            dense_indices = base + offset
            dense_indices = torch.where(
                mask,
                dense_indices,
                torch.zeros_like(dense_indices)
            )

            dense_pred_vertices = self.flat_vertex2pred[dense_indices].long()
            dense_pred_at = at_vertices[dense_pred_vertices]
            dense_pred_at = dense_pred_at.masked_fill(~mask, float('-inf'))
            tau = 1.0
            logic_pred_lse = torch.logsumexp(dense_pred_at / tau, dim=1) * tau

            at_vertices[logic_vertices] = ( logic_pred_lse + self.vertex_logic_delays[logic_vertices] )
        
        #backward
        rat_vertices = sta_back_cuda.sta_backward(
            self.flat_levelized_vertices,
            self.flat_levelized_vertices_start,
            self.flat_vertex2succ,
            self.flat_vertex2succ_start,
            vertex_net_delays,
            self.vertex_logic_delays,
            at_vertices,
            self.timing_graph.timing_constraint,
            self.timing_graph.num_vertices,
            self.SUPER_SINK)
        
        #
        sink_preds = self.flat_vertex2pred[
            self.flat_vertex2pred_start[self.SUPER_SINK] :
            self.flat_vertex2pred_start[self.SUPER_SINK + 1]
        ].long()
        slacks = rat_vertices[sink_preds] - at_vertices[sink_preds]
        
        slacks_all = rat_vertices - at_vertices

        #wns_loss = (0.5 * slacks.min()) ** 2
        neg_mask = slacks < 0
        neg_slacks = slacks[neg_mask]
        num_neg = neg_slacks.numel() + 1e-6

        tau = 100

        '''zeros = torch.zeros_like(slacks_all)
        neg_scaled = -slacks_all / tau
        stacked = torch.stack([zeros, neg_scaled], dim=0)  # shape: [2, N]
        lse = torch.logsumexp(stacked, dim=0)  # shape: [N]
        min_zero_smooth = -tau * lse
        min_zero_smooth = -tau * torch.logsumexp(-neg_slacks / tau, dim=0)
        tns_loss = torch.mean(min_zero_smooth ** 2)'''
        tns_loss = torch.sum(neg_slacks ** 2) / num_neg
        #tns_loss = torch.sum(neg_slacks ** 2)

        
        softmin_lse = torch.tensor(0.0, device=slacks_all.device)
        if neg_slacks.numel() > 0: 
            softmin_lse = -tau * torch.logsumexp(-neg_slacks / tau, dim=0)
            wns_loss = (0.5 * softmin_lse) ** 2
        else:
            wns_loss = torch.tensor(0.0, device=slacks_all.device)
        #softmin = torch.sum(neg_slacks * torch.softmax(-neg_slacks / tau, dim=0))
        #wns_loss = (0.5 * softmin) ** 2
        print("=================================================")
        #print(torch.sum(min_zero_smooth))
        #print(softmin_lse)
        print("wns: {}".format(slacks.min()))
        print("tns: {}".format(neg_slacks.sum()))

        #self.preprocess_timing_grad(slacks, wns_loss, tns_loss)

        #return self.preprocess_timing_grad(slacks, wns_loss, tns_loss)
        temp = self.preprocess_timing_grad(slacks, wns_loss, tns_loss)
        return temp



    def report_timing_paths(self, path_file, out_file):
        """
        @brief report timing paths
        """
        test_path_delays = []
        with open(path_file, "r") as f:
            paths = f.readlines()
            for path in paths:
                start, end, _ = path.split()
                path_delay = self.timer.tgraph.report_path(start, end)
                test_path_delays.append(path_delay)

        with open(out_file, "w") as f:
            for path_delay in test_path_delays:
                f.write("%s\n" % (path_delay))





