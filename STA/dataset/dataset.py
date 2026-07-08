##
# @file   dataset.py
# @author Yi Guo
# @date   Jan 2026
#

import math
from torch.utils.data import Dataset
import pickle
from tqdm import tqdm

class NetPinDataset(Dataset):
    def __init__(self, file_name, cfg):
        with open(file_name, 'rb') as f:
            self.dataSource = pickle.load(f)
        f.close()
        self.id2name = [cell for cell in self.dataSource]
        self.flattenData = []
        self.flattenData2NetId = []
        self.flattenData2NetIdIn = []
        self.cfg = cfg
        
        for cell in self.dataSource:
            for node in self.dataSource[cell]['outNet']:
                if node[18] == 1:
                    self.flattenData.append(node)
                    

        for cellId in tqdm(range(0, len(self.dataSource))):
            for count in range(0, len(self.dataSource[self.id2name[cellId]]['outNet']) - 1):
                self.flattenData2NetId.append(cellId)
                self.flattenData2NetIdIn.append(count)
        assert(len(self.flattenData2NetIdIn) == len(self.flattenData))
            
    def __getitem__(self, index):
        
        """ 
        @brief Return a single pin pair along with its associated net information for training the timing model.
        Net features: cell loc (dist from driver),type
        Pin2pin features: driver sink x/y , net cong, fanall
        """
        cellId = self.flattenData2NetId[index]
        oneNetInfo = self.dataSource[self.id2name[cellId]]['outNet']

        max_fanout = self.cfg.max_gat_fanout

        driver = oneNetInfo[-1]
        if driver[8] != 0:
            driver[8] = 1
        
        sinks = oneNetInfo[:-1][:max_fanout - 1]

        nodes = []
        start_node = []
        end_node = []
        
        for i, sink in enumerate(sinks):
            if sink[8] != 0:
                sink[8] = 1
            temp_n = sink[6:19]
            nodes.append(temp_n)
            # edge: driver -> sink
            start_node.append(len(sinks))  # driver index
            end_node.append(i)
            
        temp_n = [driver[4], driver[5]]
        temp_n.extend(driver[8:19])
        nodes.append(temp_n)

        # pin2pin
        pin2pin = [
            driver[4], driver[5],
            self.flattenData[index][6],
            self.flattenData[index][7],
            self.flattenData[index][3],
            #self.flattenData[index][22],
            self.flattenData[index][2]
            #self.flattenData[index][22]
        ]

        return nodes, pin2pin, (start_node, end_node), self.flattenData[index][-1]   
        

    def __len__(self):
        return len(self.flattenData)
