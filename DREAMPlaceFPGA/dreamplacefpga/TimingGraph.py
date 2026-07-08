##
# @file   timing_graph.py
# @author Yi Guo
# @date   2026 Jan 
# @brief  Main file implementing the timing graph in python.
#

import os
import math
import re
import sys
import torch
from torch.autograd import Function
from torch import nn
import numpy as np
import logging
import time
import pdb
import igraph as ig
import itertools
from matplotlib import pyplot as plt
import pickle   

class TimingVertex():
    """ 
    @brief create a Timing vertex object
    A timing vertex is always a cell pin 
    """
    
    def __init__(self, pin_id):
        """
        @brief initialization
        @param pin_id the index of a cell pin
        """
        self.pin_id = pin_id
        self.arrival_time = 0 # max
        self.required_time = 0 # min
        self.slack = 0
        self.prev = None
        self.topo_level = 0

        self.is_flop_in = False
        self.is_dsp_ram_in = False
        self.is_flop_out = False

    def set_flop_in(self):
        """ 
        @brief set if this pin is the input of a FF 
        """
        self.is_flop_in = True
        self.is_flop_out = False
    
    def set_flop_out(self):
        """ 
        @brief set if this pin is the output of a FF 
        """
        self.is_flop_in = False
        self.is_flop_out = True

    def set_dsp_ram_in(self):
        """ 
        @brief set if this pin is the input of a DSP or BRAM 
        """
        self.is_dsp_ram_in = True

    def compute_slack(self):
        """
        @brief compute the slack of this timing vertex.
        """
        self.slack = self.required_time - self.arrival_time

    def reset(self):
        """
        @brief reset the arrival time, required_time and slack of a timing vertex
        """
        self.arrival_time = 0
        self.required_time = 0
        self.slack = 0

class TimingEdge():
    """ 
    @brief create a timing edge object
    A timing edge is either a logic element or a connection
    """
    
    def __init__(self, src_node, dst_node, tnet_id):
        """
        @brief initialization.
        @param src_node the souce node timing vertex object
        @param dst_node the destination node timing vertex object
        @param net_id the id of the net that the timing edge is related to
        """
        self.src_node = src_node
        self.dst_node = dst_node
        self.tnet = tnet_id
        self.logic_delay = 0
        self.net_delay = 0
        self.slack = 0
        self.is_high_fanout = False

    
    
    
class TimingGraph():
    """ 
    @brief build timing graph for static timing analysis
    """

    def __init__(self, tmodel, placedb, timing_constraint, batch_size):
        """
        @brief initialization
        @param tmodel the timing model object
        @param placedb the placement database object
        @param timing_constraint the timing constraint
        """
        self.node_names = placedb.node_names 
        self.node_types = placedb.node_types
        #unique node_types: {'LUT6', 'LUT3', 'BUFGCE', 'LUT4', 'LUT5', 'FDRE', 'OBUF', 'LUT2', 'IBUF'}
        self.node2fence_region_map = placedb.node2fence_region_map
        self.node_name2id_map = placedb.node_name2id_map 
        self.node2outpinIdx = placedb.node2outpinIdx_map
        self.flat_node2pin = placedb.flat_node2pin_map
        self.flat_node2pin_start = placedb.flat_node2pin_start_map
        self.pin_names = placedb.pin_names
        self.pin_types = placedb.pin_typeIds
        self.pin2node_map = placedb.pin2node_map
        self.net_names = placedb.net_names
        self.flat_net2pin = placedb.flat_net2pin_map
        self.flat_net2pin_start = placedb.flat_net2pin_start_map
        self.net2pincount_map = placedb.net2pincount_map
        self.tnet2net = placedb.tnet2net_map
        self.flat_tnet2pin = placedb.flat_tnet2pin_map
        self.timing_constraint = timing_constraint
        
        self.num_nets = len(self.net_names)
        self.num_tnets = len(self.tnet2net)
        self.num_pins = len(self.pin2node_map)
        self.num_tnets = len(self.tnet2net)
        self.num_physical_nodes = placedb.num_physical_nodes
        self.num_nodes = placedb.num_nodes

        self.pin_pos = None
        self.route_utilization_map = None
        self.pin_utilization_map = None
        self.route_utilization_thresh_5 = 0
        self.pin_utilization_thresh_5 = 0
        self.tau = 1.5
        
        # Creating a empty graph using the igraph tool
        self.tgraph = ig.Graph(directed=True)
        self.tmodel = tmodel

        # Safely add timing vertices for pins
        self.pin2vertex = {} # stores {pin_id: (vertex_id, timing_vertex_obj)}
        self.num_vertices = 0

        # Safely add timing edges for timing nets
        self.tnet2edge = {} # stores {tnet_id: timing_edge_obj}
        self.tnet2dst = [-1]*self.num_tnets
        self.tnet2src = [-1]*self.num_tnets

        tt = time.time()
        self.build_logic_edges()
        # logging.info("Adding timing edges for logics takes %.2f seconds" % (time.time() - tt))

        tt = time.time()
        self.build_net_edges()
        # logging.info("Adding timing edges for nets takes %.2f seconds" % (time.time() - tt))

        self.super_Source = None
        self.super_Sink = None
        tt = time.time()
        self.build_super_paths()

        # ordering vertices based on topological sort
        tt = time.time()
        self.levelized_vertices = {} # stores {level: [vertex, ...]} 
        self.max_level = 0
        
        self.ordered_timing_vertices = list(self.tgraph.topological_sorting(mode="OUT"))
        self.reversed_timing_vertices = list(reversed(self.ordered_timing_vertices))
        
        # init gat features for timing model
        self.batch_size = batch_size
        self.build_net_pin_features_with_driver_last()


    def build_logic_edges(self):
        """
        @brief build logic delays for combinational elements(LUTs).
        @NOTE: Using the python-igraph, it's better to use the add_vertices()/add_edges() functions instead of the add_vertex()/add_edge() functions 
        to avoid runtime issue.
        """
        logic_edge_list = []
        edge_obj_list = {'obj': []}
        vertex_count = 0
        vertex_obj_list = {'obj': []}

        for node_id in range(self.num_physical_nodes):
            # LUT0 are made-up power nodes for VCC and GND
            if self.node2fence_region_map[node_id] == 0 and self.node_types[node_id] != 'LUT0' and self.node_types[node_id] != 'LUT6_2':
                # Add timing vertices for sink pins 
                sink_pin = self.node2outpinIdx[node_id]
                if sink_pin not in self.pin2vertex:
                    vD = TimingVertex(sink_pin)
                    self.pin2vertex[sink_pin] = (vertex_count, vD)
                    vertex_obj_list['obj'].append(vD)
                    vertex_count += 1
                
                sink_vertex_id, vD = self.pin2vertex[sink_pin]
           
                for i in range(self.flat_node2pin_start[node_id], self.flat_node2pin_start[node_id+1]):
                    pin_id = self.flat_node2pin[i]
                    if pin_id != sink_pin:
                        source_pin = pin_id

                        # Add timing vertices for source pins
                        if source_pin not in self.pin2vertex:
                            vS = TimingVertex(source_pin)
                            self.pin2vertex[source_pin] = (vertex_count, vS)
                            vertex_obj_list['obj'].append(vS)
                            vertex_count += 1

                        source_vertex_id, vS = self.pin2vertex[source_pin]

                        # Add timing edges
                        e = TimingEdge(src_node=vS, dst_node=vD, tnet_id=self.num_tnets)
                        e.logic_delay = self.tmodel.get_logic_delay(key=self.node_types[node_id])
                        logic_edge_list.append((source_vertex_id, sink_vertex_id))
                        edge_obj_list['obj'].append(e)
            
            elif self.node_types[node_id] == 'LUT6_2':
                source_pins = []
                sink_pins = []
                A6_pin_flag = False
                for i in range(self.flat_node2pin_start[node_id], self.flat_node2pin_start[node_id+1]):
                    pin_id = self.flat_node2pin[i]
                    if self.pin_types[pin_id] == 0:
                        sink_pins.append(pin_id)
                    else:
                        source_pins.append(pin_id)

                for source_pin in source_pins:
                    if source_pin not in self.pin2vertex:
                        vS = TimingVertex(source_pin)
                        self.pin2vertex[source_pin] = (vertex_count, vS)
                        vertex_obj_list['obj'].append(vS)
                        vertex_count += 1

                    source_vertex_id, vS = self.pin2vertex[source_pin]
                    if self.pin_names[source_pin] == 'I5':
                        A6_pin_flag = True

                    for sink_pin in sink_pins:
                        if sink_pin not in self.pin2vertex:
                            vD = TimingVertex(sink_pin)
                            self.pin2vertex[sink_pin] = (vertex_count, vD)
                            vertex_obj_list['obj'].append(vD)
                            vertex_count += 1

                        sink_vertex_id, vD = self.pin2vertex[sink_pin]

                        if A6_pin_flag == True and self.pin_names[sink_pin] == 'O5':
                            continue

                        e = TimingEdge(src_node=vS, dst_node=vD, tnet_id=self.num_tnets)
                        e.logic_delay = self.tmodel.get_logic_delay(key=self.node_types[node_id])
                        logic_edge_list.append((source_vertex_id, sink_vertex_id))
                        edge_obj_list['obj'].append(e)

        self.num_vertices += vertex_count
        self.tgraph.add_vertices(vertex_count, vertex_obj_list)
        self.tgraph.add_edges(logic_edge_list, edge_obj_list)

    def build_net_edges(self):
        """
        @brief build edges on the timing graph for timing nets.
        For edges that are purely combinational, the tnet_id is set to be num_tnets.
        """
        net_edge_list = []
        edge_obj_list = {'obj': []}
        vertex_count = 0
        vertex_obj_list = {'obj': []}

        for i in range(self.num_tnets):
            source_pin_id = self.flat_tnet2pin[i*2]
            source_node_id = self.pin2node_map[source_pin_id]
            source_node_type = self.node_types[source_node_id]
            
            sink_pin_id = self.flat_tnet2pin[i*2+1]
            sink_node_id = self.pin2node_map[sink_pin_id]
            sink_node_type = self.node_types[sink_node_id]

            # LUT0 are made-up power nodes for VCC and GND
            if source_node_type != 'LUT0' and sink_node_type != 'LUT0':
                if source_pin_id not in self.pin2vertex:
                    vS = TimingVertex(source_pin_id)
                    self.pin2vertex[source_pin_id] = (self.num_vertices+vertex_count, vS)
                    vertex_obj_list['obj'].append(vS)
                    vertex_count += 1
                
                source_vertex_id, vS = self.pin2vertex[source_pin_id]
                
                if sink_pin_id not in self.pin2vertex:
                    vD = TimingVertex(sink_pin_id)
                    self.pin2vertex[sink_pin_id] = (self.num_vertices+vertex_count, vD)
                    vertex_obj_list['obj'].append(vD)
                    vertex_count += 1
                
                sink_vertex_id, vD = self.pin2vertex[sink_pin_id]

                # Set logic delay values at src pins
                if self.node2fence_region_map[source_node_id] >= 1 and self.node2fence_region_map[source_node_id] < 4:
                    logic_delay = self.tmodel.get_logic_delay(key=source_node_type)
                else:
                    logic_delay = 0
                
                # Set the is_flop_in and is_flop_out for FF pins    
                if self.node2fence_region_map[source_node_id] == 1:
                    vS.set_flop_out()
                if self.node2fence_region_map[sink_node_id] == 1:
                    vD.set_flop_in()
                elif self.node2fence_region_map[sink_node_id] == 2 or self.node2fence_region_map[sink_node_id] == 3:
                    vD.set_dsp_ram_in()
              
                e = TimingEdge(src_node=vS, dst_node=vD, tnet_id=i)
                if self.net2pincount_map[self.tnet2net[i]] > 1000:
                    e.is_high_fanout = True
                self.tnet2edge[i] = e
                self.tnet2src[i] = source_vertex_id
                self.tnet2dst[i] = sink_vertex_id
                e.logic_delay = logic_delay
                net_edge_list.append((source_vertex_id, sink_vertex_id))
                edge_obj_list['obj'].append(e)

        self.num_vertices += vertex_count
        self.tgraph.add_vertices(vertex_count, vertex_obj_list)
        self.tgraph.add_edges(net_edge_list, edge_obj_list)
        
    def build_super_paths(self):
        """
        @brief Connects all the sources and sinks of timing paths to a super_Source and a super_Sink
        """
        sources = []
        sinks = []
        for v in self.tgraph.vs:
            if v.indegree() == 0 and v.outdegree() > 0:
                sources.append(v['obj'])
            elif v['obj'].is_flop_in == True and v.indegree() > 0 and v.outdegree() == 0:
                sinks.append(v['obj'])
            # For BRAM/DSP pins 
            elif v['obj'].is_dsp_ram_in == True and v.indegree() > 0 and v.outdegree() == 0:
                sinks.append(v['obj'])
                
        self.super_Source = TimingVertex(self.num_pins)
        self.super_Sink = TimingVertex(self.num_pins+1)
        self.tgraph.add_vertices(2, {'obj': [self.super_Source, self.super_Sink]})

        edge_list_super_source = []
        edge_obj_list_super_source = {'obj': []}
        edge_list_super_sink = []
        edge_obj_list_super_sink = {'obj': []}

        for v in sources:
            e = TimingEdge(self.super_Source, v, self.num_tnets)
            vertex_id = self.pin2vertex[v.pin_id][0]
            edge_list_super_source.append((self.num_vertices, vertex_id))
            edge_obj_list_super_source['obj'].append(e)

        for v in sinks:
            e = TimingEdge(v, self.super_Sink, self.num_tnets+1)
            vertex_id = self.pin2vertex[v.pin_id][0]
            edge_list_super_sink.append((vertex_id, self.num_vertices+1))
            edge_obj_list_super_sink['obj'].append(e)

        self.num_timing_endpoints = len(sinks)
        self.tgraph.add_edges(edge_list_super_source, edge_obj_list_super_source)
        self.tgraph.add_edges(edge_list_super_sink, edge_obj_list_super_sink)
    

    def report_path(self, start, end):
        """
        @brief report delay from start node to end node
        @param start_node the full name of the cellpin, eg. "inst_xxx/x"
        @param end_node the full name of the cellpin
        """

        start_node_name, start_pin = get_node_pin(start)
        end_node_name, end_pin = get_node_pin(end)
        start_node_id = self.node_name2id_map[start_node_name]
        end_node_id = self.node_name2id_map[end_node_name]
        p_start = self.flat_node2pin_start[start_node_id]
        p_end = self.flat_node2pin_start[start_node_id+1]

        for i in range(p_start, p_end):
            pin_id = self.flat_node2pin[i]
            if self.pin_names[pin_id] == start_pin:
                start_pin_id = pin_id
                break

        p_start = self.flat_node2pin_start[end_node_id]
        p_end = self.flat_node2pin_start[end_node_id+1]

        for i in range(p_start, p_end):
            pin_id = self.flat_node2pin[i]
            if self.pin_names[pin_id] == end_pin:
                end_pin_id = pin_id
                break
        
        start_v = self.pin2vertex[start_pin_id][0]
        end_v = self.pin2vertex[end_pin_id][0]

        path = self.tgraph.get_all_simple_paths(start_v, end_v)[0]
        print(path)
        path_delay = 0
        # add up the path delays
        for i in range(len(path)-1):
            edge_id = self.tgraph.get_eid(path[i], path[i+1])
            logic_delay = self.tgraph.es[edge_id]['obj'].logic_delay
            net_delay = self.tgraph.es[edge_id]['obj'].net_delay
            path_delay += logic_delay + net_delay
            print("From %s to %s: logic delay = %d, net delay = %d" % (self.tgraph.vs[path[i]]['obj'].pin_id, self.tgraph.vs[path[i+1]]['obj'].pin_id, logic_delay, net_delay))
        
        return path_delay
    
    def update_netdelays(self, vertex_net_delays):
        
        for v_id in range(0, len(vertex_net_delays)):
            if vertex_net_delays[v_id] == 0:
                continue
            edge = self.tgraph.es.select(_target=v_id)[0]
            edge['obj'].net_delay = vertex_net_delays[v_id]

    def reset(self):
        """
        @brief reset the timing graph
        """
        for v in self.tgraph.vs:
            v['obj'].reset()



    def vertex_levelization(self):
        """
        @brief levelize the timing vertices and build a bucket list for each level
        """

        self.levelized_vertices = {} # stores {level: [vertex, ...]}
        self.levelized_vertices[0] = [self.tgraph.vs[self.num_vertices]] # super source has the topo level 0
        l = 0

        while l <= self.max_level:
            self.levelized_vertices[l+1] = []

            for v in self.levelized_vertices[l]:
                for u in v.predecessors():
                    v['obj'].topo_level = max(v['obj'].topo_level, u['obj'].topo_level + 1)
                
                for s in v.successors():
                    if v['obj'].topo_level + 1 > s['obj'].topo_level:
                        s['obj'].topo_level = v['obj'].topo_level + 1
                        self.levelized_vertices[l+1].append(s)
                        self.max_level = max(self.max_level, l+1)

            l += 1

    def build_timing_graph_tensors(self, device):
        """
        Transform the timing graph data into tensors
        """
        vertex2pin = [-1]*(self.num_vertices+2)
        pin2vertex = [-1]*self.num_pins  
        flat_vertex2pred = []
        flat_vertex2pred_start = [0]
        flat_vertex2succ = []
        flat_vertex2succ_start = [0]
        vertex_logic_delays = [0]*self.num_vertices
        self.vertex_levelization()
        levelized_vertices_unique = {l :[] for l in range(self.max_level+2)}
        is_high_fanout = [0]*self.num_vertices
        ## traverse based on the order of vertex list including super source and sink
        for v_id in range(self.num_vertices+2):
            v = self.tgraph.vs[v_id]
            v_obj = self.tgraph.vs[v_id]['obj']
            levelized_vertices_unique[v_obj.topo_level].append(v_id)
            
            ## for physical pins
            if v_id < self.num_vertices:
                vertex2pin[v_id] = v_obj.pin_id
                pin2vertex[v_obj.pin_id] = v_id
                outEdges = v.out_edges()
                # attach logic delay to the src vertex of each timing edge
                for e in outEdges:
                    vertex_logic_delays[v_id] = e['obj'].logic_delay
                    if e['obj'].is_high_fanout == True:
                        is_high_fanout[v_id] = 1

            ## build the flat vertex to predecessor and successor list
            for s in v.successors():
                flat_vertex2succ.append(s.index)

            for u in v.predecessors():
                flat_vertex2pred.append(u.index)

            flat_vertex2succ_start.append(len(flat_vertex2succ))
            flat_vertex2pred_start.append(len(flat_vertex2pred))

        ## update the topological level of each vertex
        flat_levelized_vertices = []
        flat_levelized_vertices_start = [0]
        ##  manually add super source at level 0
        flat_levelized_vertices.append(self.num_vertices)
        flat_levelized_vertices_start.append(1)
        for l in range(1, self.max_level+2):
            flat_levelized_vertices.extend(levelized_vertices_unique[l])
            flat_levelized_vertices_start.append(len(flat_levelized_vertices))

        ## convert python lists into torch tensors
        vertex2pin = torch.tensor(vertex2pin, dtype=torch.int32, device=device)
        pin2vertex = torch.tensor(pin2vertex, dtype=torch.int32, device=device)
        flat_vertex2pred = torch.tensor(flat_vertex2pred, dtype=torch.int32, device=device)
        flat_vertex2pred_start = torch.tensor(flat_vertex2pred_start, dtype=torch.int32, device=device)
        flat_vertex2succ = torch.tensor(flat_vertex2succ, dtype=torch.int32, device=device)
        flat_vertex2succ_start = torch.tensor(flat_vertex2succ_start, dtype=torch.int32, device=device)
        is_high_fanout = torch.tensor(is_high_fanout, dtype=torch.int32, device=device)
        flat_levelized_vertices = torch.tensor(flat_levelized_vertices, dtype=torch.int32, device=device)
        flat_levelized_vertices_start = torch.tensor(flat_levelized_vertices_start, dtype=torch.int32, device=device)
        vertex_logic_delays = torch.tensor(vertex_logic_delays, dtype=torch.float32, device=device)
        tnet2dst = torch.tensor(self.tnet2dst, dtype=torch.int32, device=device)
        tnet2src = torch.tensor(self.tnet2src, dtype=torch.int32, device=device)
        

        return vertex2pin, tnet2src, tnet2dst, flat_vertex2pred, flat_vertex2pred_start, flat_vertex2succ, flat_vertex2succ_start, is_high_fanout, \
                vertex_logic_delays, flat_levelized_vertices, flat_levelized_vertices_start

    def build_net_pin_features_with_driver_last(self):
        """
        Build flattened pin-level features grouped by nets and batches,
        and reorder pins within each net so that the driver pin
        (pin_types == 0) is placed last.

        Assumptions (validated by data):
       - pin_types == 0 indicates the net driver / anchor pin.
       - Each net has exactly one driver pin.
       - Within each net, all non-driver pins appear before the driver pin.

       Outputs:
    - flat_net2pin_diff: Flattened pin ids in batch order, where pins of the same net occupy a contiguous segment.
    - flat_net2pin_feats:
        Pin-level feature vectors aligned with flat_net2pin_diff.
    - flat_net2pin_batch_mask:
        Batch id for each pin (used to select batch slices).
    - flat_net2pin_inbatch_mask:
        Net id within the batch for each pin (used to separate subgraphs
        inside a batch).
    - flat_net_dir_inbatch_info: Directed edges inside each batch, represented as (start_indices, end_indices), where edges always connect
        non-driver pins to the driver pin of the same net using batch-local pin indices.

       Feature definition (per pin):
       - [if LUT,
          if FF,
          if DSP,
          if RAMB,
          if MUX,
          if IO,
          if clockbuffer,
          if CARRY,
          if shifter,
          if LUTRAM,
          if 'IN']
        """
        
        def get_node_type_in_feat(node_type):
            
            NODETYPE_REGEX_DICT = {
                re.compile(r"^LUT\d+$"): 0,        # LUT
                re.compile(r"^FD"): 1,             # FF（FDRE / FDSE / FDCE）
                re.compile(r"^DSP"): 2,            # DSP
                re.compile(r"^RAMB"): 3,           # RAMB
                re.compile(r"MUX"): 4,              # MUX
                re.compile(r"^(IBUF|OBUF)$"): 5,   # IO
                re.compile(r"^BUFG"): 6,            # clockbuffer
                re.compile(r"^CARRY"): 7,           # CARRY
                re.compile(r"SHIFT"): 8,            # shifter
                re.compile(r"LUTRAM"): 9,           # LUTRAM
            }
            for pattern, idx in NODETYPE_REGEX_DICT.items():
                if pattern.search(node_type):
                    return idx
            return -1

        batch_size = self.batch_size
        pad_num = 0
        
        flat_net2pin_diff = []
        flat_net2pin_feats = []
        flat_net2pin_batch_mask = []
        
        # [batch, ... ]
        flat_net2pin_inbatch_mask = []
        flat_net_dir_inbatch_info = []
        
        candidate_num = self.num_nets % batch_size
        if candidate_num == 0:
            batch_num = self.num_nets // batch_size
        else:
            pad_num = batch_size - candidate_num
            batch_num = self.num_nets // batch_size + 1
        
        for batch_id in range(0, batch_num):
            inbatch_mask_temp = []
            
            start_inbatch = []
            end_inbatch = []
            count_inbatch_net_level = 0
            
            for net_id in range(batch_id * batch_size, batch_id * batch_size + batch_size):
                
                if (net_id < self.num_nets):
                
                    start = self.flat_net2pin_start[net_id]
                    end   = self.flat_net2pin_start[net_id + 1]

                    pins = self.flat_net2pin[start:end]

                    driver_pin = None
                    other_pins = []

                    for pin_id in pins:
                        if self.pin_types[pin_id] == 0:
                            if driver_pin is not None:
                                raise RuntimeError(
                                    f"net {net_id} has multiple driver pins (pin_types == 0)"
                                )
                            driver_pin = pin_id
                        else:
                            other_pins.append(pin_id)

                    if driver_pin is None:
                        raise RuntimeError(
                            f"net {net_id} has no driver pin (pin_types == 0)"
                        )

                    # new order: non-driver pins first, driver pin last
                    reordered_pins = other_pins + [driver_pin]
            
            
                    for idx, pin_id in enumerate(reordered_pins):
                        flat_net2pin_diff.append(pin_id)
                        feat = [0.0] * 11
                        if pin_id != driver_pin:
                            feat[-1] = 1.0
                            start_inbatch.append(count_inbatch_net_level -1 + len(reordered_pins))
                            end_inbatch.append(count_inbatch_net_level + idx)
                    
                        type_index = get_node_type_in_feat(self.node_types[self.pin2node_map[pin_id]])
                        if type_index != -1:
                            feat[type_index] = 1.0
                        flat_net2pin_feats.append(feat)
                        flat_net2pin_batch_mask.append(batch_id)
                        inbatch_mask_temp.append(net_id - batch_id * batch_size)
                        
                    count_inbatch_net_level += len(reordered_pins)
                
                # pad_size pin_size in net is 2
                else:
                    for pad_pin in range(0,2):
                        flat_net2pin_diff.append(0)
                        feat = [0.0] * 11
                        flat_net2pin_feats.append(feat)
                        if pad_pin == 0:
                            start_inbatch.append(count_inbatch_net_level -1 + 2)
                            end_inbatch.append(count_inbatch_net_level + pad_pin)
                            
                        flat_net2pin_batch_mask.append(batch_id)
                        inbatch_mask_temp.append(net_id - batch_id * batch_size)    
                    
                    count_inbatch_net_level += 2
             
            
            flat_net2pin_inbatch_mask.append(inbatch_mask_temp)
            flat_net_dir_inbatch_info.append((start_inbatch, end_inbatch))

        assert(len(flat_net2pin_feats) == len(self.flat_net2pin) + pad_num * 2)
        
        
        self.flat_net2pin_diff = flat_net2pin_diff
        self.flat_net2pin_feats = flat_net2pin_feats
        self.flat_net2pin_batch_mask = flat_net2pin_batch_mask
        self.flat_net2pin_inbatch_mask = flat_net2pin_inbatch_mask
        self.flat_net_dir_inbatch_info = flat_net_dir_inbatch_info


def get_node_pin(full_name):
    """ 
    @brief Debugging function given a full name of a tming vertex and return its node_name, pin_name.
    """
    node_name = full_name.split('/')[0]
    pin_name = full_name.split('/')[-1]

    return node_name, pin_name