# Diff-Placer
## [Diff-Placer] Differentiable Timing-Driven FPGA Placement with Learning and Convergence Optimization
![The overview of Diff-Placer to perform timing-driven FPGA placement](./framework.png)
## Introduction:
Diff-Placer consists of three components: (1) a differentiable timing model, (2) a timing-driven global placer, and (3) a convergence-enhanced optimizer. The timing model constructs a topology-aware delay predictor from geometric distance and net-topology features. The global placer performs differentiable STA and back-propagates timing objectives to instance coordinates while co-optimizing wirelength and density. The optimizer stabilizes ill-conditioned timing gradients via log-slack balancing and curvature-aware preconditioning, enabling stable convergence and smooth TNS-to-WNS optimization.

**Requirements:**
1. **Python 3.7**
2. **PyTorch 1.6 / 1.7 / 1.8**
3. **cudatoolkit < 12.0**
4. **torch-geometric = 1.7.0**

## Dataset:
we provide data preprocessing scripts with Vivado interface support:
- **`./STA/data_preprocess/`** - scripts to extract device and netlist information directly from Vivado projects.
1. After performing placement and routing in Vivado, run `extract_dataset.tcl` to obtain the necessary raw netlist information.
2. Running `process_ori_dataset.py` will generate netlist information files in .pkl format under `/STA/dataset/processed_data`.
3. Running `split_train_val_test.py` generates the training set, test set, and validation set for training the timing model.

## Training:
1. Modify the training hyperparameters and path information in `config.py` under `/STA/config/`.
2. Run `python train.py`
3. After training is completed, run `python test.py` to obtain performance evaluation on the test set.

* Note: So far, we have obtained a base model capable of jointly predicting net delays.

## Placement Flow in Diff-Placer:

1. **Prepare dependencies**

   * Python 2.7 or Python 3.5/3.6/3.7
   * CMake ≥ 3.8.2
   * PyTorch 1.6 / 1.7 / 1.8

     * PyTorch 2.0+ is not supported
   * GCC 5.1 or later is recommended
   * Flex, Bison, Boost
   * CUDA 9.1+ is optional for GPU acceleration

     * CUDA 12.0+ is not supported
   * GPU compute capability should be ≥ 6.0 if GPU mode is used


2. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Build the project**

   ```bash
   cd DREAMPlaceFPGA
   mkdir build
   cd build
   cmake .. -DCMAKE_INSTALL_PREFIX=path_to_root_dir
   make
   make install
   ```

4. Copy the weight files from `\STA\model\weight` to the following directory: `DREAMPlaceFPGA\dreamplacefpga\ops\timing_model_diff\weights`

5. **Run Diff-Placer on the example design FPGA01**

   ```bash
   python dreamplacefpga/Placer.py test/timing_FPGA01.json
   ```

   The timing constraint used for `FPGA01` is `4100 ps`.

   A stricter ***timing constraint*** is employed in the input `.json` file for the [ISPD'2016 benchmarks](http://www.ispd.cc/contests/16/FAQ.html).

   | Benchmark | Timing Constraint (ps) |
   | --------- | ---------------------- |
   | FPGA01    | 4100                   |
   | FPGA02    | 5100                   |
   | FPGA03    | 8200                   |
   | FPGA04    | 11200                  |
   | FPGA05    | 19400                  |
   | FPGA06    | 15300                  |
   | FPGA07    | 25500                  |
   | FPGA08    | 8800                   |
   | FPGA09    | 23200                  |
   | FPGA10    | 20300                  |
   | FPGA11    | 18500                  |
   | FPGA12    | 18700                  |


6. **GPU-only mode**

   * Currently, the timing-driven version only supports GPU execution.

## Use Vivado to Generate the Timing Report

To evaluate the placement result in Vivado, first enable TCL generation by setting `write_tcl_flag` to `1` in the input `.json` file. Diff-Placer will generate a `place_cells.tcl` file containing the placement locations of all design instances.

Then, use Vivado to load the placement solution, run routing, and generate the post-route timing report. For example, on `FPGA01`:

```tcl
open_checkpoint /DREAMPlaceFPGA/benchmarks/ispd2016/FPGA01/output.dcp
create_clock -period 4.100 -name clk1 [get_ports clk1]
source ./timing_results/FPGA01/place_cells.tcl
route_design -directive AggressiveExplore
report_timing_summary
```

In our experiments, Vivado 2025.2 was used for routing and post-route timing evaluation.


## Acknowledgements
Diff-Placer is implemented based on DREAMPlaceFPGA. The original repository is available at: `https://github.com/rachelselinar/DREAMPlaceFPGA.git`



