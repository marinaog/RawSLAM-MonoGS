<h1 align="center">RawSLAM: MonoGS </h1>

<p align="center">
    <a href="https://scholar.google.com/citations?user=vg4rVmUAAAAJ&hl=es"><strong>Marina Orozco González</strong></a>
    ·
    <a href="https://scholar.google.es/citations?user=BNdMkI8AAAAJ&hl=es"><strong>Luis Merino</strong></a>
  </p>
  <p align="center"><a href="https://robotics.upo.es/">Service Robotics Lab</a> · Universidad Pablo de Olavide</p>

<h3 align="center">3DV 2027</h3>
<h3 align="center">
  <a href="https://arxiv.org/abs/2609.20589">Paper</a> |
  <a href="https://huggingface.co/datasets/marinaog00/RawSLAM">Dataset</a> |
  <a href="https://github.com/marinaog/RawSLAM">Main repository</a> |
  <a href="https://marinaog.github.io/RawSLAM/">Project Page</a>
</h3>

<p align="center">
  <a href="https://marinaog.github.io/RawSLAM/">
    <img src="https://raw.githubusercontent.com/marinaog/RawSLAM/main/docs/static/videos/christmas/readme_video.webp" alt="RawSLAM: novel views of the christmas scene from the MonoGS baseline and from RawSLAM on 8-bit LDR and 16-bit HDR input, with the exposure changed after capture" width="100%">
  </a>
</p>
<p align="center">
This software implements the dense SLAM system presented in our paper <a href="https://arxiv.org/abs/2609.20589">RawSLAM: Online HDR Gaussian SLAM from Linear Radiance</a> in 3DV'27.
The method demonstrates the first online Gaussian Splatting SLAM that tracks and maps directly on 16-bit linear HDR images, and it also supports standard 8-bit LDR inputs, where it improves tracking and rendering over the MonoGS baseline.
</p>
<br>

> [!NOTE]
> This repository is one part 🧩 of the RawSLAM project: it contains our method, built on top of [MonoGS](https://github.com/muskie82/MonoGS).
> The HDR adaptations of the baselines (SplaTAM, Gaussian SLAM, DROID-W and ORB-SLAM2) and the code used to record the dataset
> are listed in the [main repository](https://github.com/marinaog/RawSLAM).


---

## 1. Clone the repository

The CUDA rasterizer and `simple-knn` are git submodules, so clone recursively:

```bash
git clone --recursive https://github.com/marinaog/RawSLAM-MonoGS.git
cd RawSLAM-MonoGS
```

If you already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

## 2. Install with Docker (recommended)

The whole pipeline, including the modified CUDA kernels, runs in a Docker container to avoid dependency problems.

### Requirements

- Linux with an NVIDIA GPU
- [Docker](https://docs.docker.com/engine/install/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), so that containers can access the GPU

The image is based on `nvidia/cuda:11.6.2-devel-ubuntu20.04` and creates the `MonoGS` conda environment
from `environment.yml` (Python 3.7, PyTorch 1.12.1, CUDA 11.6).

### Get the image

**Option A: download the prebuilt image** from [Docker Hub](https://hub.docker.com/r/marinaog/rawslam-monogs):

```bash
docker pull marinaog/rawslam-monogs:3dv2027
```

**Option B: build it yourself** from the root of the repository:

```bash
docker build -t marinaog/rawslam-monogs:3dv2027 .
```

Both give the same image, so the rest of the instructions are the same.

### Start a container

The code is not copied into the image. Mount the repository as a volume so that your code, datasets and results stay on the host:

```bash
docker run --gpus all -it --rm \
  --ipc=host \
  -e TORCH_CUDA_ARCH_LIST="7.5" \
  -v "$(pwd)":/workspace/MonoGS \
  -w /workspace/MonoGS \
  marinaog/rawslam-monogs:3dv2027
```

`--ipc=host` gives PyTorch multiprocessing enough shared memory, because tracking and mapping run in separate processes.

> **GPU architecture.** `TORCH_CUDA_ARCH_LIST` sets the GPU the CUDA extensions are compiled for in the next step.
> `7.5` is for Turing GPUs (e.g. RTX 20xx, Quadro RTX 5000, T4). For other GPUs, change it, for example to `8.6` for RTX 30xx or `8.9` for RTX 40xx.
> You can check yours with `nvidia-smi --query-gpu=compute_cap --format=csv`.

### Install the CUDA extensions (first time only)

Inside the container, activate the environment and compile the two submodules:

```bash
conda activate MonoGS
git config --global --add safe.directory '*'
pip install submodules/simple-knn
pip install submodules/diff-gaussian-rasterization
```

The extensions are installed inside the container. If you start a new container with `--rm`, run the two `pip install`
commands again, or drop `--rm` and reuse the same container with `docker start -ai <container_name>`.

### Without Docker

You can also install everything directly with conda:

```bash
conda env create -f environment.yml
conda activate MonoGS
pip install submodules/simple-knn
pip install submodules/diff-gaussian-rasterization
```

If needed, change the `pytorch` / `cudatoolkit` versions in `environment.yml` to match your setup
(see [previous PyTorch versions](https://pytorch.org/get-started/previous-versions/)).

## 3. Weights & Biases

Runs started with `--eval` are logged to [Weights & Biases](https://wandb.ai). Either log in:

```bash
export WANDB_API_KEY=<your_key>
```

or log locally, without an account:

```bash
export WANDB_MODE=offline
```

## 4. Prepare the RawSLAM dataset

RawSLAM has 10 indoor sequences (about 1,700 frames each) recorded with an Intel RealSense D435i. Each sequence has 16-bit RAW frames,
aligned depth, IMU data and OptiTrack ground-truth poses. The dataset is split across two Hugging Face repositories,
and each scene is a zip file with the RAW sensor data only. Full details are in the
[dataset card](https://huggingface.co/datasets/marinaog00/RawSLAM).

**4.1 Download** both parts, or a single scene:

```bash
pip install -U huggingface_hub
hf download marinaog00/RawSLAM   --repo-type dataset --local-dir RawSLAM_part1
hf download marinaog002/rawslam2 --repo-type dataset --local-dir RawSLAM_part2

# a single scene, e.g. bottles
hf download marinaog00/RawSLAM bottles_light.zip --repo-type dataset --local-dir RawSLAM_part1
```

**4.2 Unzip and rename**, so that every scene is in `datasets/rawslam/<scene>/`:

```bash
mkdir -p datasets/rawslam
for z in RawSLAM_part1/*.zip RawSLAM_part2/candles.zip; do
  unzip -q "$z" -d datasets/rawslam
done

cd datasets/rawslam
mv bottles_light   bottles
mv christmas_light christmas
mv coat_rack2      coat_rack
mv coffee_light    coffee
mv kitchen2_light  kitchen
cd ../..
```

**4.3 Extract the HDR and LDR images** with `extract.py`, from the root of this repository:

```bash
python extract.py --scene bottles

# or all ten scenes
for s in bottles boxes cabin candles christmas coat_rack coffee kitchen nerdy_robot small_city; do
  python extract.py --scene "$s"
done
```

For every frame with a ground-truth pose, this writes two aligned images:

- `datasets/rawslam/<scene>/raw_linear_sRGB/<frame>.png`: **HDR**, linear, 16 bits per channel
- `datasets/rawslam/<scene>/sRGB/<frame>.png`: **LDR**, gamma-corrected, 8 bits per channel

The extracted images take about 13–14 MB per frame (about 250 GB for all ten scenes).

## 5. Run RawSLAM

All runs use `slam.py` with a configuration file:

```bash
python slam.py --config <config.yaml> --eval
```

`--eval` runs without the GUI, saves the results and computes the tracking metric (ATE RMSE) and the rendering metrics
(PSNR, SSIM, LPIPS, and PSNR-μ for HDR runs).

The configurations for each scene are in `configs/rgbd/rawslam/<scene>/`. Whether a run uses HDR or LDR images
is set by `Dataset.raw` in the config: `True` reads `raw_linear_sRGB/` (HDR), `False` reads `sRGB/` (LDR).

### The four pipelines

| Pipeline | Input | Config in `configs/rgbd/rawslam/<scene>/` |
|---|---|---|
| MonoGS baseline | LDR | `<scene>.yaml` (`candles_srgb_l1.yaml` for *candles*) |
| **Ours (LDR)** | LDR | `<scene>_l1reinhard_logexp_maxgradweight.yaml` |
| Vanilla HDR | HDR | `<scene>_raw_l1.yaml` |
| **Ours (HDR)** | HDR | `<scene>_raw_l1reinhard_logexp_maxgradweight_ssimTrue.yaml` |

Example on the *bottles* scene:

```bash
# Ours (HDR)
python slam.py --config configs/rgbd/rawslam/bottles/bottles_raw_l1reinhard_logexp_maxgradweight_ssimTrue.yaml --eval

# Ours (LDR): our modifications applied to the 8-bit LDR images
python slam.py --config configs/rgbd/rawslam/bottles/bottles_l1reinhard_logexp_maxgradweight.yaml --eval

# Baselines
python slam.py --config configs/rgbd/rawslam/bottles/bottles.yaml --eval          # MonoGS (LDR)
python slam.py --config configs/rgbd/rawslam/bottles/bottles_raw_l1.yaml --eval   # Vanilla HDR
```

> The SSIM term is on by default for LDR runs, as in MonoGS, and off by default for HDR runs. This is why the HDR config
> name ends in `_ssimTrue` and the LDR one does not: both use SSIM.

### Output

Results are written to:

```
results/datasets_rawslam/<scene>/<scene>_<srgb|raw>_<options>[_<n>]/
├── config.yml                        the resolved configuration of the run
├── plot/stats_final.json             ATE RMSE
├── plot/trj_final.json               estimated trajectory
├── psnr/after_opt/final_result.json  rendering metrics
└── point_cloud/final/point_cloud.ply final Gaussian map
```

A suffix `_2`, `_3`, … is added when a folder with the same name already exists, so repeated runs do not overwrite each other.
Use `--forcename <name>` to choose the folder name yourself.

To watch a run in the GUI, set `Results.use_gui: True` in `configs/rgbd/rawslam/base_config.yaml` and run without `--eval`.

## 6. Ablation configurations

Besides the four pipelines above, each scene folder `configs/rgbd/rawslam/<scene>/` contains the configurations
used for the ablation study in the paper and the supplementary material. Every file inherits from
`configs/rgbd/rawslam/base_config.yaml` and only changes the options in its name:

| Token in the file name | Config option | Meaning |
|---|---|---|
| `raw` | `Dataset.raw: True` | HDR input (no `raw` = LDR input) |
| `l1` | default loss | plain L1 loss |
| `l1reinhard` | `Training.loss: "l1_reinhard"` | L1-Reinhard loss |
| `logexp` | `pipeline_params.use_logexp: True` | logarithmic colour parametrisation |
| `maxgradweight` | `Training.use_grad_weight: "max_grad_weight"` | spatial gradient weighting during tracking |
| `ssimTrue` / `ssimFalse` | `Training.use_ssim` | turn the SSIM term on (HDR) or off (LDR) |
| `perc` | `Training.use_perceptual_transform: True` | perceptual transform variant (supplementary material) |
| `mlp`, `l2`, `reg` | `pipeline_params.use_mlp`, `Training.loss: "rawnerf"`, `pipeline_params.use_reg` | colour-MLP / RawNeRF-style baselines (supplementary material) |
| `short` | `Dataset.short: [start, end]` | run only on a segment of the sequence |

For example, the LDR rows of the ablation table correspond to:

| + Weight | + L_SSIM | + L1-Reinhard | + log | Config |
|:-:|:-:|:-:|:-:|---|
| | ✓ | | | `<scene>.yaml` |
| | ✓ | | ✓ | `<scene>_logexp.yaml` |
| | ✓ | ✓ | | `<scene>_l1reinhard.yaml` |
| | ✓ | ✓ | ✓ | `<scene>_l1reinhard_logexp.yaml` |
| | | ✓ | ✓ | `<scene>_l1reinhard_logexp_ssimFalse.yaml` |
| ✓ | | ✓ | ✓ | `<scene>_l1reinhard_logexp_maxgradweight_ssimFalse.yaml` |
| ✓ | ✓ | ✓ | ✓ | `<scene>_l1reinhard_logexp_maxgradweight.yaml` |

and the HDR rows to the same names with `_raw_` added (e.g. `<scene>_raw_l1reinhard_logexp.yaml`), adding `_ssimTrue`
where SSIM is used.

The TUM RGB-D configurations used to evaluate our LDR pipeline on a standard benchmark are in `configs/rgbd/tum/`
(`fr1_desk`, `fr2_xyz`, `fr3_office`, each with the baseline and `_l1reinhard_logexp_maxgradweight` variants).

## 7. Post-evaluation

`post_evaluation.py` reloads a finished run (final Gaussian map and estimated poses) and renders it again, so that
HDR and LDR runs can be compared from the same camera poses. Pass the name of the run folder:

```bash
python post_evaluation.py --scene bottles_raw_l1reinhard_logexp_max_grad_weight_ssimTrue
```

The metrics are saved in `rendering_result.txt` inside the run folder.

## 8. Other datasets

The original MonoGS datasets also work, for example TUM RGB-D:

```bash
bash scripts/download_tum.sh
python slam.py --config configs/rgbd/tum/fr3_office_l1reinhard_logexp_maxgradweight.yaml --eval
```

The RawNeRF scenes are in `configs/rgbd/rawnerf/` and are prepared with `extract_rawnerf.py`.

## Citation

If you use this code or the dataset, please cite:

```bibtex
@inproceedings{orozco2027rawslam,
  title     = {{RawSLAM}: Online {HDR} Gaussian {SLAM} from Linear Radiance},
  author    = {Orozco Gonz{\'a}lez, Marina and Merino, Luis},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2027}
}
```

and the work this code is built on:

```bibtex
@inproceedings{Matsuki:Murai:etal:CVPR2024,
  title     = {{G}aussian {S}platting {SLAM}},
  author    = {Hidenobu Matsuki and Riku Murai and Paul H. J. Kelly and Andrew J. Davison},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2024}
}
```

## License

This code is derived from MonoGS and is released under the same license, see [LICENSE.md](LICENSE.md).
Third-party dependencies are listed in [Dependencies.md](Dependencies.md).

---

The original README of MonoGS can be found in the original repository: [muskie82/MonoGS](https://github.com/muskie82/MonoGS).
