# RoDiff: Residual-Offset Diffusion for Structure-Consistent Low-Dose PET Reconstruction

<p align="center">
  <em>用于结构一致的低剂量 PET 重建的残差偏移扩散 — MICCAI 2026</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/MICCAI-2026-blue" alt="Conference">
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-orange" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

---

## 📌Overview

Low-dose PET (LPET) reconstruction is clinically appealing for radiation reduction, yet severe count deficiency induces structural distortion, contrast collapse, and unreliable lesion depiction. Existing deep regression models oversmooth fine metabolic patterns, while diffusion-based approaches remain inefficient and prone to structural uncertainty due to noise-initiated sampling.

**RoDiff** reformulates LPET-to-SPET reconstruction as a **distributional offset process**, constraining reverse sampling to the realistic PET manifold and enabling fast inference with only **4 sampling steps**. Key contributions include:

### ✨ 核心特点

- 🔬 **Residual-Offset Diffusion**: Bridges LPET and SPET distributions directly, avoiding pure-noise initialization and dramatically reducing sampling steps.
- 🧠 **Swin-Enhanced U-Net Backbone**: Captures long-range contextual dependencies under severe noise via hierarchical window-based attention.
- 🔗 **Auxiliary Cross-Slice Guidance (AuxNet)**: Injects 3D volumetric priors into slice-wise reconstruction for axial continuity.
- 📊 **Frequency-Aware Hybrid Supervision**: Joint constraints in Fourier and wavelet domains to recover high-frequency metabolic details.

**Keywords**: Low-Dose PET · Image Reconstruction · Diffusion Model · Residual Offset · Structure Consistency · Wavelet Transform

---

## 🏗️Framework

<p align="center">
  <img src="figs/model.png" alt="RoDiff Framework" width="100%">
</p>
<p align="center"><em>Overview of the RoDiff framework. (Top) Residual-offset reverse diffusion process with Swin-TransU-Net backbone, conditioned on LPET input and cross-slice structural priors. (Bottom-left) Auxiliary network extracts structural features from neighboring slices. (Bottom-right) Frequency-aware hybrid loss combining MSE, FFT, and DWT supervision.</em></p>

<p align="center">
  <img src="figs/wholebody.png" alt="Test-Time Adaptation Paradigm" width="100%"/>
</p>
<p align="center"><b></b> UDPET 数据集上重建结果和误差图的比较。上排显示带有放大细节的重建结果，下排显示相应的差异图。</p>

---

## 🔧Installation

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.5.1 with CUDA support
- NVIDIA GPU with ≥ 40 GB memory (recommended)

### Setup

```bash
# Create conda environment
conda create -n rodiff python=3.10 -y
conda activate rodiff

# Install PyTorch (adjust CUDA version as needed)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install nibabel pytorch-wavelets piq timm tensorboard natsort scikit-image pandas tqdm h5py

# Optional: xformers for efficient attention
pip install xformers
```

Or install from the provided requirements file:

```bash
pip install -r requirements.txt
```

---

## 📦 Dataset

### Supported Datasets

| Dataset                                              | Resolution    | Dose Factor | Split     | `image_size` |
| ---------------------------------------------------- | ------------- | ----------- | --------- | -------------- |
| [UDPET](https://udpet-challenge.github.io/) | 440×440×644 | ×10        | 300/15/49 | 448            |
| WB-PET (private)                                     | 144×144×266 | ×12        | 5-fold CV | 128            |
| [BrainWeb](http://www.bic.mni.mcgill.ca/brainweb/)      | 128×128×128 | ×50        | 5-fold CV | 128            |

### Data Format

All data should be in **NIfTI format** (`.nii.gz`). Organize your data as follows:

```
data_root/
├── train/
│   ├── LPET/
│   │   ├── patient001_LPET.nii.gz
│   │   └── ...
│   └── SPET/
│       ├── patient001_SPET.nii.gz
│       └── ...
├── val/
│   ├── LPET/
│   └── SPET/
└── test/
    ├── LPET/
    └── SPET/
```

> **Naming Convention**: LPET filenames must contain `_LPET`, with the corresponding SPET file using `_SPET` (e.g., `patient001_LPET.nii.gz` ↔ `patient001_SPET.nii.gz`).

---

## 📁 Project Structure

```
RoDiff/
├── train.py / train_WB-PET.py / train_phantom.py  # Training scripts per dataset
├── test.py / test_WB-PET.py / test_phantom.py      # Inference scripts per dataset
├── build.py                    # Core Model class (train/validate/infer/save/load)
├── metric.py                   # Standalone evaluation script
├── utils.py                    # Utility functions
├── convert_144-128.py          # Data preprocessing for WB-PET
├── datasets/
│   └── dataset.py              # PETDataset2D / PETDataset2D_ data loaders
├── diffusion/
│   ├── Gaussian_model.py       # Diffusion model factory
│   ├── gaussian_diffusion.py   # Gaussian diffusion core (forward/reverse process)
│   └── respace.py              # Timestep respacing
└── networks/
    ├── unet.py                 # UNetModelSwin (backbone) & AuxNetSwin (auxiliary)
    └── swin_transformer.py     # Swin Transformer blocks
```

---

## 🚀 Training

### 1. Configure Paths

Edit the data paths in the corresponding training script (e.g., `train.py`):

```python
train_lpet = '/path/to/train/LPET'
train_spet = '/path/to/train/SPET'
valid_lpet = '/path/to/val/LPET'
valid_spet = '/path/to/val/SPET'
```

Also update the NIfTI affine reference path in `build.py` (line 25):

```python
nii_path = "/path/to/reference.nii.gz"
```

### 2. Set GPU

Modify the GPU index at the top of the script:

```python
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
```

### 3. Run Training

```bash
# UDPET dataset
python train.py \
    --out_dir /path/to/save/models \
    --out_dir_test /path/to/save/results \
    --image_size 448 \
    --epochs 15 \
    --batch_size 2 \
    --lr 5e-7

# WB-PET dataset (per fold)
python train_WB-PET.py \
    --out_dir /path/to/models_fold1 \
    --image_size 128 \
    --epochs 100 \
    --batch_size 4

# BrainWeb dataset (per fold)
python train_phantom.py \
    --out_dir /path/to/models_phantom_fold1 \
    --image_size 128 \
    --epochs 100 \
    --batch_size 4
```

### 🧩 Key Training Features

| Feature                         | Description                                                      |
| ------------------------------- | ---------------------------------------------------------------- |
| **Resume Training**       | `--resume False` (default), loads from `out_dir/content.pth` |
| **Gradient Accumulation** | `--accum_iter 8`, updates every 8 steps                        |
| **EMA Model**             | `--ema_rate 0.999`, maintains exponential moving average       |
| **Validation**            | Every 5 epochs + first and last epoch                            |
| **Best Model**            | Auto-saved when validation PSNR improves                         |
| **TensorBoard**           | Logs to `out_dir/` (mse, fft, dwt, aux, total)                 |

---

## Inference

```bash
# UDPET
python test.py \
    --out_dir /path/to/saved/models \
    --out_dir_test /path/to/output/results \
    --image_size 448 \
    --test_batch_size 8

# WB-PET
python test_WB-PET.py \
    --out_dir /path/to/models_fold1 \
    --out_dir_test /path/to/results_fold1 \
    --image_size 128

# BrainWeb
python test_phantom.py \
    --out_dir /path/to/models_phantom_fold1 \
    --out_dir_test /path/to/results_phantom_fold1 \
    --image_size 128
```

### Outputs

| File                      | Description                    |
| ------------------------- | ------------------------------ |
| `{patient}_Pred.nii.gz` | Reconstructed SPET 3D volume   |
| `{patient}_GT.nii.gz`   | Ground truth SPET 3D volume    |
| `metrics_summary.csv`   | Per-patient PSNR / SSIM / NMSE |

---

## Evaluation

### Built-in Metrics (during inference)

PSNR, SSIM, NMSE and NCC are automatically computed and reported.

### Standalone Evaluation

For offline evaluation of saved NIfTI results:

```bash
# Edit lpet_dir and spet_dir in metric.py, then run:
python metric.py
```

This evaluates **PSNR, SSIM, NMSE, and NCC** with robust normalization and background masking, and exports results to CSV.

---

## Results

### Quantitative Comparison

<table>
<thead>
<tr><th>Method</th><th colspan="4">UDPET</th><th colspan="4">WB-PET</th><th colspan="4">BrainWeb</th></tr>
<tr><th></th><th>PSNR↑</th><th>SSIM↑</th><th>NMSE↓</th><th>NCC↑</th><th>PSNR↑</th><th>SSIM↑</th><th>NMSE↓</th><th>NCC↑</th><th>PSNR↑</th><th>SSIM↑</th><th>NMSE↓</th><th>NCC↑</th></tr>
</thead>
<tbody>
<tr><td>DeepPET</td><td>15.60</td><td>0.9576</td><td>0.1097</td><td>0.8138</td><td>20.37</td><td>0.9474</td><td>0.0503</td><td>0.9254</td><td>20.41</td><td>0.8700</td><td>0.0652</td><td>0.9346</td></tr>
<tr><td>stillGAN</td><td>24.60</td><td>0.9739</td><td>0.1678</td><td>0.9747</td><td>21.07</td><td>0.9574</td><td>0.0410</td><td>0.9174</td><td>14.66</td><td>0.8187</td><td>0.2286</td><td>0.8214</td></tr>
<tr><td>PCCGAN</td><td>20.14</td><td>0.9635</td><td>0.0399</td><td>0.9403</td><td>21.93</td><td>0.9639</td><td>0.0351</td><td>0.9471</td><td>21.16</td><td>0.9259</td><td>0.0588</td><td>0.9446</td></tr>
<tr><td>PET-Recon</td><td>18.52</td><td>0.9367</td><td>0.1370</td><td>0.8953</td><td>17.73</td><td>0.9166</td><td>0.1222</td><td>0.8821</td><td>20.38</td><td>0.9336</td><td>0.0352</td><td>0.9525</td></tr>
<tr><td>cWDM</td><td>22.48</td><td>0.9704</td><td>0.0283</td><td>0.9626</td><td>16.86</td><td>0.9187</td><td>0.1487</td><td>0.8154</td><td>18.42</td><td>0.9377</td><td>0.0511</td><td>0.9507</td></tr>
<tr><td>PET-CM</td><td>25.50</td><td>0.9759</td><td>0.0131</td><td>0.9792</td><td>21.63</td><td>0.9590</td><td>0.0349</td><td>0.9450</td><td>21.02</td><td>0.9334</td><td>0.0299</td><td>0.9473</td></tr>
<tr><td>MADM</td><td>24.24</td><td>0.9691</td><td>0.0172</td><td>0.9722</td><td>20.77</td><td>0.9540</td><td>0.0431</td><td>0.9345</td><td>15.21</td><td>0.8776</td><td>0.1506</td><td>0.8709</td></tr>
<tr><td><strong>Ours</strong></td><td><strong>25.62</strong></td><td><strong>0.9762</strong></td><td><strong>0.0126</strong></td><td><strong>0.9797</strong></td><td><strong>22.15</strong></td><td><strong>0.9636</strong></td><td><strong>0.0319</strong></td><td><strong>0.9506</strong></td><td><strong>21.22</strong></td><td><strong>0.9458</strong></td><td><strong>0.0241</strong></td><td><strong>0.9601</strong></td></tr>
</tbody>
</table>

### Ablation Study (UDPET)

| Setting           | PSNR↑          | SSIM↑           | NMSE↓           | NCC↑            |
| ----------------- | --------------- | ---------------- | ---------------- | ---------------- |
| Baseline          | 24.81           | 0.9729           | 0.0154           | 0.9757           |
| + Hybrid Loss     | 24.94           | 0.9732           | 0.0146           | 0.9763           |
| + AuxNet          | 25.27           | 0.9744           | 0.0130           | 0.9782           |
| + Aux Loss (Full) | **25.69** | **0.9765** | **0.0122** | **0.9801** |

---

## Hyperparameters

### Diffusion Parameters

| Parameter           | Value       | Description               |
| ------------------- | ----------- | ------------------------- |
| `training steps`  | 15          | Number of training steps |
| `sampling steps`  | 4           | Number of sampling steps |
| `schedule_name`   | exponential | Noise schedule type       |
| `predict_type`    | xstart      | Predicts x₀ directly     |
| `min_noise_level` | 0.2         | Minimum noise level       |
| `kappa`           | 2.0         | κ parameter              |
| `ema_rate`        | 0.999       | EMA decay rate            |

### Per-Dataset Configuration

| Parameter                 | UDPET          | WB-PET       | BrainWeb     |
| ------------------------- | -------------- | ------------ | ------------ |
| `image_size`            | 448            | 128          | 128          |
| `epochs`                | 15             | 100          | 100          |
| `batch_size`            | 2              | 4            | 4            |
| `lr`                    | 5e-7           | 5e-7         | 5e-7         |
| `model_channels`        | 160            | 160          | 160          |
| `attention_resolutions` | (112,56,28,14) | (64,32,16,8) | (64,32,16,8) |

---

## License

This project is released under the [MIT License](LICENSE).
