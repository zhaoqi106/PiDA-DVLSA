# DVLSA (GT + HGT + Fusion)

This repository provides an implementation of **DVLSA**, a dual-view learning framework that integrates:
- **Graph Transformer (GT)** on homogeneous graphs
- **Heterogeneous Graph Transformer (HGT)** on the heterogeneous graph
- **Two-token multi-head self-attention** for feature fusion
- Optional **Autoencoder (AE)** for representation learning with reconstruction loss

This branch/version is configured as a **no-save** workflow:
- **No file I/O** during training/evaluation (no checkpoints, no npy/csv/json dumps).
- All evaluation results are printed to the **console**.

---

## 1. Requirements

Recommended environment:
- Python >= 3.8
- PyTorch (CUDA optional)
- DGL (CUDA build matches your PyTorch/CUDA version if using GPU)
- NumPy, scikit-learn, tqdm


## Environment (Conda)

This project is tested with the Conda environment defined in `environment.yml` (Python 3.10.18, PyTorch CUDA 11.8, DGL CUDA build, etc.).

### 1) Create the environment

`environment.yml` does not include an environment name, so please specify one when creating it (e.g., `dvlsa`):

```bash
conda env create -f environment.yml -n dvlsa


Example installation (adjust to your CUDA/PyTorch versions):
```bash
pip install torch torchvision torchaudio
pip install dgl
pip install numpy scikit-learn tqdm
