# CPU-initiated High IOPS GNN Training

We study if disk-based GNN training can leverage high random read performance (IOPS) of modern SSDs via CPU-initiated IO rather than GPU-initiated IO.

## System Requirements

The computational environment we tested is as follows.

|Part     |Specifications |
|---------|---------------|
|CPU      |2 of Intel Xeon Gold 6430 (32 cores/CPU, 2.10 GHz) |
|DRAM     |DDR5 4800 MHz 512 GB (32 GB × 8 ch./CPU) |
|GPU      |NVIDIA GeForce RTX 5070 (12 GB, PCIe 5.0 x16) |
|SSD      |19 of Kioxia CM7-V (6.4 TB, 2.45 MIOPS) |
|OS       |Ubuntu 24.04.4 LTS, Linux kernel 6.8.0  |
|SW       |CUDA 12.9, PyTorch 2.8|

## Setup

1. Set up a virtual environment

   ```
   python3 -m venv .venv/chignn
   source .venv/chignn/bin/activate
   ```
   
1. Build SPDK

   ```
   sudo apt install -y meson
   bash scripts/build_spdk.sh
   ```

1. Build the SPDK data writer

   ```
   pushd src
   make
   popd
   ```
   
1. Install PyTorch and related modules

   PyTorch 2.7 or newer is required to support Blackwell GPUs. We tested PyTorch 2.8.
   ```
   pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
   pip install cmake==3.31.4 cython==3.0.12 torchmetrics
   ```

1. Clone and build our fork of DGL

   ```
   bash scripts/build_dgl.sh
   ```

1. Load the SPDK driver

   The following command unbind NVMe SSDs from the standard NVMe driver and bind them to the SPDK driver.
   
   **The data on those SSDs will be lost.** 
   ```
   ./spdk/scripts/setup.sh
   ```
   
   
## Run

1. Run on DRAM

   Run GNN training by placing graph data on the host DRAM.
   Upon running the following command for the first time, graph data (Papers100M in this case) will be downloaded under the directory specified for `--root`.
   ```
   cd python
   python train.py --dataset=ogbn-papers100M --root=<path_to_data_dir> --sample-mode=sample_neighbors_all --num-sampling-buffers=8 --num-threads-sample=12 --num-threads-fetch=16 
   ```

2. Run on SSDs via SPDK
   
   Write the graph feature data to the SSDs bound to the SPDK driver.
   ```
   sudo src/write_npy_to_disk <path_to_data_dir>/ogbn-papers100M-seeds/preprocessed/data/node-feat.npy 0 1 128 1 0
   ```
   Run GNN training by placing feature data on the SSDs.
   ```
   cd python
   sudo ../../.venv/chignn/bin/python train.py --dataset=ogbn-papers100M --root=<path_to_data_dir> --sample-mode=sample_neighbors_all --num-sampling-buffers=8 --num-threads-sample=12 --num-threads-fetch=2 --disk-based-feature=spdk --fetch-mode=3 --num-contexts=192 
   ```
