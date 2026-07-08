##
# @file   dataset.py
# @author Yi Guo
# @date   Jan 2026
#

'''
Docstring for Diff-Placer.STA.data_preprocess.process_ori_dataset
Convert the net_info extracted from TCL into PKL format for storage.
.pkl:{
cell:{
inputNet:[[cellx_driver,celly_driver,cellx_load,celly_load,if LUT, if FF, if DSP, if RAMB, if MUX, if IO, if clockbuffer, if CARRY, if shifter, if LUTRAM, if 'IN', Avg.p_Cong, if target cell],...[out_put_pin]]
outputNet:[[width,length,Fanall,Avg.r Cong,cellx_driver,celly_driver,cellx_load,celly_load,if LUT, if FF, if DSP, if RAMB, if MUX, if IO, if clockbuffer, if CARRY, if shifter, if LUTRAM, if 'IN',if I/O Crossing,if DSP Crossing,if BRAM Crossing,Avg.p_Cong,Delay],...[out_put_pin]]
}
}
'''

import pickle
import numpy as np
from tqdm import tqdm

## get VCU095 deviceinfo

def processDeviceInfo(path):
    site_loc_dict = {}
    with open(path, 'r') as deviceLoc:
        for line in deviceLoc:
            line_s = line.strip().split(' ')
            if line_s[0] == '#':
                continue
            if line_s[3] not in site_loc_dict:
                site_loc_dict[line_s[3]] = [float(line_s[0]), float(line_s[1])]
    deviceLoc.close()
    return site_loc_dict






def parseNetinfo(ori_path_file, target_path_file, site_loc_dict, route_utilization_map):
    # get cell loc
    def getCellXY(locDriven):
        if locDriven in site_loc_dict:
            return site_loc_dict[locDriven][0], site_loc_dict[locDriven][1]
        return -1, -1
    def checkCellItemLegal(cell_dict):
        if 'outNet' not in cell_dict:
            return False
        if 'inNet' not in cell_dict:
            if cell_dict['outNet'][-1][11] != 1 and  cell_dict['outNet'][-1][9] != 1:
                return False
            if len(cell_dict['outNet']) <= 1:
                return False
        if 'inNet' in cell_dict and 'outNet' in cell_dict:
            if len(cell_dict['inNet']) <= 1 or len(cell_dict['outNet']) <= 1:
                return False
        for key in cell_dict:
            for item in cell_dict[key]:
                if key == 'inNet':
                    if any(x == -1 for x in item[:4]) or item[-1] == -1:
                        return False
                else:
                    if any(x == -1 for x in item[4:8]) or item[-1] == -1:
                        return False
        return True
    
    def getCellTYpeIndex(typename,net_type):
        if typename == 'FDCE' or typename == 'FDRE' or typename == 'FDSE' \
                or typename == 'FDPE':
                if net_type == 1:
                    return 9, False
                else:
                    return 5, False
        if typename == 'LUT1' or typename == 'LUT2' or typename == 'LUT3' \
                or typename == 'LUT4' or typename == 'LUT5' or typename == 'LUT6' or typename == 'LUT6_2':
            if '_' not in typename:
                LUT_type = int(typename[-1])
                return LUT_type, True
            else:
                return 7, True

        if 'DSP' in typename:
            if net_type == 1:
                return 10, False
            else:
                return 6, False
        if 'RAMB' in typename:
            if net_type == 1:
                return 11, False
            else:
                return 7, False
        if 'MUX' in typename:
            if net_type == 1:
                return 12, False
            else:
                return 8, False
        if 'BUFG' in typename:
            if net_type == 1:
                return 14, False
            else:
                return 10, False
        if typename == 'CARRY8':
            if net_type == 1:
                return 15, False
            else:
                return 11, False
        if 'SRL' in typename:
            if net_type == 1:
                return 16, False
            else:
                return 12, False
        if 'RAM' in typename:
            if net_type == 1:
                return 17, False
            else:
                return 13, False
        else:
            if net_type == 1:
                return 13, False
            else:
                return 9, False


    def getNetsWidthLength(nets, netType):
        if netType == 1:
            startIndex = 4
        else:
            startIndex = 0
        minx = nets[-1][startIndex]
        maxx = nets[-1][startIndex]
        miny = nets[-1][startIndex + 1]
        maxy = nets[-1][startIndex + 1]
        
        for index in range(0,len(nets) - 1):
            if nets[index][startIndex + 2] < minx:
                minx = nets[index][startIndex + 2]
            if nets[index][startIndex + 2] > maxx:
                maxx = nets[index][startIndex + 2]
            if nets[index][startIndex + 3] < miny:
                miny = nets[index][startIndex + 3]
            if nets[index][startIndex + 3] > maxy:
                maxy = nets[index][startIndex + 3]
        return abs(maxy - miny), abs(maxx - minx), minx, miny, maxx, maxy
    
    def getAveRUDYCong(route_utilization_map, target_dataset):
        
        for cell in target_dataset:
            for item in target_dataset[cell]['outNet']:
                xl = int(min(target_dataset[cell]['outNet'][-1][4], item[6]))
                xh = int(max(target_dataset[cell]['outNet'][-1][4], item[6]))
                yl = int(min(target_dataset[cell]['outNet'][-1][5], item[7]))
                yh = int(max(target_dataset[cell]['outNet'][-1][5], item[7]))
                grid_area = (xh-xl+1) * (yh-yl+1)
                # compute the average route utilization in the region
                route_utilization_avg = route_utilization_map[xl: xh+1, yl: yh+1].sum()/grid_area
                item[3] = route_utilization_avg
        
        return target_dataset
    

    '''def getWhetherCross(cellx_load,cellx_driver):
        minx = min(cellx_load, cellx_driver)
        maxx = max(cellx_load, cellx_driver)
        ##judge IO
        whetherIO = 0
        IOX4 = [7.5, 33.5, 51.5, 76.5]

        for i in range(0, 4):
            if minx < IOX4[i] < maxx:
                whetherIO = 1
                break
        ##judge DSP
        whetherDSP = 0
        DSPX4 = [15.5, 69.5]
        for i in range(0, 2):
            if minx < DSPX4[i] < maxx:
                whetherDSP = 1
                break

        whetherRAMB = 0
        RAMBX18 = [5.75, 10.75, 13.75, 17.75, 22.75, 26.75, 31.75, 36.75, 41.75, 45.75, 50.75, 55.75, 60.75, 64.75,
               74.75, 80.75]
        for i in range(0, 16):
            if minx < RAMBX18[i] < maxx:
                whetherRAMB = 1
                break
        return whetherIO , whetherDSP , whetherRAMB'''
    
    '''def processCongForAllNets(cong_Bin_Grid, target_dataset, binWidth, binHeight, startX, startY):
        def getGridXY(cellx, celly, startX, startY, binWidth, binHeight, cong_Bin_Grid):
            coord_offsetX = cellx - startX
            coord_offsetY = celly - startY
            binIdX = int(coord_offsetX / binWidth)
            binIdY = int(coord_offsetY / binHeight)
            if binIdY < 0:
                binIdY = 0
            if binIdX < 0:
                binIdX = 0
            if binIdY >= len(cong_Bin_Grid):
                binIdY = len(cong_Bin_Grid) - 1
            if binIdX >= len(cong_Bin_Grid[0]):
                binIdX = len(cong_Bin_Grid[0]) - 1
            return binIdX, binIdY
        
        
        for cell in target_dataset:
            for net in target_dataset[cell]:
                if net == 'outNet':
                    _,_, minx, miny, maxx, maxy = getNetsWidthLength(target_dataset[cell][net], 1)
                    leftBinX, bottomBinY = getGridXY(minx, miny, startX, startY, binWidth, binHeight, cong_Bin_Grid)
                    rightBinX, topBinY = getGridXY(maxx, maxy, startX, startY, binWidth, binHeight, cong_Bin_Grid)
                    total_r = 0
                    count = 0

                    for i in range(leftBinX, rightBinX + 1):
                        for j in range(bottomBinY, topBinY + 1):
                            total_r += cong_Bin_Grid[j][i][7]
                            count += 1
                    aveRCong = total_r / count
                    

                    cell_x_driver, cell_y_driver = target_dataset[cell][net][-1][4], target_dataset[cell][net][-1][5]
                    d_x, d_y = getGridXY(cell_x_driver, cell_y_driver, startX, startY, binWidth, binHeight, cong_Bin_Grid)
                    for pin_item in target_dataset[cell][net]:
                        pin_item[3] = aveRCong
                        if pin_item[18] != 1:
                            continue
                        n_x, n_y = getGridXY(pin_item[6], pin_item[7], startX, startY, binWidth, binHeight, cong_Bin_Grid)
                        min_x = min(d_x, n_x)
                        max_x = max(d_x, n_x)
                        min_y = min(n_y, d_y)
                        max_y = max(n_y, d_y)
                        total_p = 0
                        count = 0
                        for i in range(min_x, max_x + 1):
                            for j in range(min_y, max_y + 1):
                                total_p += cong_Bin_Grid[j][i][6]
                                count += 1
                        pCong = total_p / count
                        pin_item[22] = pCong / 1e6
                else:
                    _,_, minx, miny, maxx, maxy = getNetsWidthLength(target_dataset[cell][net], 2)
                    leftBinX, bottomBinY = getGridXY(minx, miny, startX, startY, binWidth, binHeight, cong_Bin_Grid)
                    rightBinX, topBinY = getGridXY(maxx, maxy, startX, startY, binWidth, binHeight, cong_Bin_Grid)
                    total_r = 0
                    count = 0

                    for i in range(leftBinX, rightBinX + 1):
                        for j in range(bottomBinY, topBinY + 1):
                            total_r += cong_Bin_Grid[j][i][7]
                            count += 1
                    aveRCong = total_r / count
                    for pin_item in target_dataset[cell][net]:
                        pin_item[15] = aveRCong
                 
        return target_dataset'''
    


    target_dataset = {}
    #line-by-line processing
    with open(ori_path_file, 'r') as net_info:
        cur_cell = ''
        for line in tqdm(net_info, desc="Processing lines"):
            line_s = line.strip().split(' ')
            if line_s[0] == 'curCell=>':
                #### before get new check legal
                if len(target_dataset) >= 1:
                    last_key = list(target_dataset.keys())[-1]
                    if not checkCellItemLegal(target_dataset[last_key]):
                        del target_dataset[cur_cell]
                        #pass
                ####
                net_type = 0 ## 1 outNet; 2 inNet
                target_dataset[line_s[1]] = {}
                cur_cell = line_s[1]
                logic_count = -1
            

            elif line_s[0] == 'outNet=>':
                net_type = 1
                target_dataset[cur_cell]['outNet'] = []
            elif line_s[0] == 'inNet=>':
                net_type = 2
                target_dataset[cur_cell]['inNet'] = []
            

            elif line_s[0] == 'inPin=>' or line_s[0] == 'outPin=>':
                if line_s[3] == '':
                    continue
                if net_type == 1:
                    new_item = [0] * 24
                    cell_x, cell_y = getCellXY(line_s[3])
                    type_index, ifLUT = getCellTYpeIndex(line_s[5],net_type)
                    if ifLUT:
                        new_item[8] = type_index
                    else:
                        new_item[type_index] = 1
                    
                    if line_s[0] == 'inPin=>':
                        new_item[18] = 1
                        if line_s[-1] == '':
                            new_item[-1] = -1
                        else:
                            new_item[-1] = int(line_s[-1])   ##float or int
                        new_item[6] = cell_x
                        new_item[7] = cell_y
                    else:
                        new_item[4] = cell_x
                        new_item[5] = cell_y
                    target_dataset[cur_cell]['outNet'].append(new_item)
                        





                if net_type == 2:
                    new_item = [0] * 17
                    cell_x, cell_y = getCellXY(line_s[3])
                    
                    type_index, ifLUT = getCellTYpeIndex(line_s[5],net_type)
                    if ifLUT:
                        new_item[4] = type_index
                    else:
                        new_item[type_index] = 1
                        
                    if cur_cell in line_s[1]:
                        logic_count = len(target_dataset[cur_cell]['inNet'])
 #                       if ifLUT and line_s[0] == 'inPin=>':
                            #print(line_s[1])
 #                           new_item[16] = int(line_s[1].split('/')[-1][-1]) + 1
                            #print(new_item[16])
                    if line_s[0] == 'inPin=>':
                        new_item[14] = 1
                        new_item[2] = cell_x
                        new_item[3] = cell_y
                    else:
                        new_item[0] = cell_x
                        new_item[1] = cell_y
                    target_dataset[cur_cell]['inNet'].append(new_item)
            elif line_s[0] == 'fanall=>':
                if net_type == 1:
                    #### width,length,Fanout,if I/O Crossing,if DSP Crossing,if BRAM Crossing
                    width, length, _ ,_ ,_ ,_ = getNetsWidthLength(target_dataset[cur_cell]['outNet'], net_type)
                    for item in target_dataset[cur_cell]['outNet']:
                        item[0] = width
                        item[1] = length
                        item[2] = int(line_s[1])
                        if item[18] != 1:
                            continue
                        #item[19], item[20], item[21] = getWhetherCross(item[6], target_dataset[cur_cell]['outNet'][-1][4])
                    
            
            elif line_s[0] == 'logicDelay=>':
                if logic_count != -1:
                    if line_s[1] == '':
                        target_dataset[cur_cell]['inNet'][logic_count][-1] = -1
                    else:
                        target_dataset[cur_cell]['inNet'][logic_count][-1] = int(float(line_s[1]))
            
            else:
                continue
    net_info.close()
    target_dataset = getAveRUDYCong(route_utilization_map, target_dataset)

    with open(target_path_file, 'wb') as dataset:
        pickle.dump(target_dataset, dataset)
    dataset.close()
    

    return target_dataset


def net_wdm_weight(num_pins: int) -> float:
    if num_pins <= 3:
        return 1.0000
    elif num_pins == 4:
        return 1.0828
    elif num_pins == 5:
        return 1.1536
    elif num_pins == 6:
        return 1.2206
    elif num_pins == 7:
        return 1.2823
    elif num_pins == 8:
        return 1.3385
    elif num_pins == 9:
        return 1.3991
    elif num_pins == 10:
        return 1.4493
    elif 11 <= num_pins <= 15:
        return 1.6899
    elif 16 <= num_pins <= 20:
        return 1.8924
    elif 21 <= num_pins <= 25:
        return 2.0743
    elif 26 <= num_pins <= 30:
        return 2.2334
    elif 31 <= num_pins <= 35:
        return 2.3892
    elif 36 <= num_pins <= 40:
        return 2.5356
    elif 41 <= num_pins <= 45:
        return 2.6625
    else:
        return 2.7933


def rudy(site_loc_dict, ori_path_file,
         xl=0.0, yl=0.0, xh=168.0, yh=480.0,
         bin_size_x=1.0, bin_size_y=1.0,
         unit_horizontal_capacity=1.0,
         unit_vertical_capacity=1.0):

    num_bins_x = int((xh - xl) / bin_size_x)
    num_bins_y = int((yh - yl) / bin_size_y)

    horizontal = np.zeros((num_bins_x, num_bins_y), dtype=np.float64)
    vertical   = np.zeros_like(horizontal)

    def get_xy(loc):
        return site_loc_dict.get(loc, None)

    def flush_outnet(pins):
        if len(pins) < 2:
            return

        xs = [p[0] for p in pins]
        ys = [p[1] for p in pins]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        if x_max == x_min or y_max == y_min:
            return

        bin_xl = max(int((x_min - xl) / bin_size_x), 0)
        bin_xh = min(int((x_max - xl) / bin_size_x) + 1, num_bins_x)
        bin_yl = max(int((y_min - yl) / bin_size_y), 0)
        bin_yh = min(int((y_max - yl) / bin_size_y) + 1, num_bins_y)

        wt = net_wdm_weight(len(pins))
        eps = 1e-12

        for bx in range(bin_xl, bin_xh):
            for by in range(bin_yl, bin_yh):
                bx0 = xl + bx * bin_size_x
                by0 = yl + by * bin_size_y
                bx1 = bx0 + bin_size_x
                by1 = by0 + bin_size_y

                overlap = max(min(x_max, bx1) - max(x_min, bx0), 0.0) * \
                          max(min(y_max, by1) - max(y_min, by0), 0.0)

                if overlap <= 0:
                    continue

                overlap *= wt
                horizontal[bx, by] += overlap / (y_max - y_min + eps)
                vertical[bx, by]   += overlap / (x_max - x_min + eps)

    # =======================
    # Parse file
    # =======================
    cur_outnet_pins = []
    collecting_outnet = False
    valid_outnet = True

    with open(ori_path_file, 'r') as f:
        for line in tqdm(f, desc="RUDY (outNet only)"):
            s = line.strip().split(' ')
            if not s:
                continue

            key = s[0]

            if key == 'outNet=>':
                cur_outnet_pins = []
                collecting_outnet = True
                valid_outnet = True

            elif key == 'inNet=>':
                collecting_outnet = False  # ignore inNet completely

            elif key in ('inPin=>', 'outPin=>') and collecting_outnet:
                loc = s[3]
                xy = get_xy(loc)
                if xy is None:
                    valid_outnet = False
                else:
                    cur_outnet_pins.append(xy)

            elif key.startswith('===='):
                if collecting_outnet and valid_outnet:
                    flush_outnet(cur_outnet_pins)
                collecting_outnet = False
                cur_outnet_pins = []

        # last outNet
        if collecting_outnet and valid_outnet:
            flush_outnet(cur_outnet_pins)

    bin_area = bin_size_x * bin_size_y
    horizontal /= (bin_area * unit_horizontal_capacity)
    vertical   /= (bin_area * unit_vertical_capacity)

    return np.maximum(np.abs(horizontal), np.abs(vertical))
     
                

if __name__ == '__main__':

    device_info_path = './device_info/'
    site_loc_dict = {}
    site_loc_dict = processDeviceInfo(device_info_path + 'loc2site_map_full.txt')
    projects = ['digitRecognition', 'faceDetect', 'halfsqueezenet']
    
    final_dataset_path = '../dataset/processed_data/dataset.pkl'
    final_dataset = {}
    
    for project in projects:
        print("process {}".format(project))
        target_path_file = '../dataset/processed_data/{}.pkl'.format(project)
        ori_path_file = '../dataset/ori_data/{}/{}'.format(project, project)
        net_info_cong = '../dataset/ori_data/{}/{}'.format(project, project)
        route_utilization_map = rudy(site_loc_dict, net_info_cong)
        target_dataset = parseNetinfo(ori_path_file, target_path_file, site_loc_dict, route_utilization_map)
        final_dataset.update(target_dataset)
    
    # Write to dataset.pkl for split train val and test
    
    with open(final_dataset_path, 'wb') as dataset:
        pickle.dump(final_dataset, dataset)
    dataset.close()
    
    
    
    
        
    
    