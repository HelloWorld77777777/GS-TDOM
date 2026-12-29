# GS-TDOM

## Setup

### Environment

We use Python 3.10.18 and PyTorch 1.12.1 with CUDA 11.6. Install [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html), the CUDA 11.6 toolkit and a compatible C++ compiler. Run the following commands in Bash to recreate the `gs` environment. The upstream `environment.yml` targets Python 3.7.

```bash
# 1. Clone GS-TDOM and its CUDA submodules
git clone --recursive https://github.com/HelloWorld77777777/GS-TDOM.git
cd GS-TDOM

# 2. Create and activate the Conda environment
conda create -n gs python=3.10.18 pip=25.1 -y
conda activate gs

# 3. Install PyTorch and the Python dependencies
python -m pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 \
    --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install numpy==1.23.0 pillow==10.4.0 opencv-python==4.8.1.78 \
    plyfile==1.1.2 tqdm==4.67.1 joblib==1.5.1 matplotlib==3.10.5

# 4. Build the CUDA extensions
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization \
    ./submodules/simple-knn ./submodules/fused-ssim
```

### Data & Pretrained models

**NPU DroneMap.** We use the NPU DroneMap dataset introduced by Bu et al. in [Map2DFusion](https://doi.org/10.1109/IROS.2016.7759672). The download below provides the data shared by Chen et al. for [Ortho-NeRF](https://doi.org/10.1080/10095020.2023.2296014).

> [**Download NPU DroneMap from Baidu Netdisk**](https://pan.baidu.com/s/1bW-4qtNzJzdQAo8QdOG-KA?pwd=vaxv) · Access code `vaxv`

Extract one scene, such as `phantom3-freeway-kfs`. Set `SCENE` to its absolute path and run the remaining commands from the GS-TDOM root in the same shell. On Windows, use a path without spaces or non-ASCII characters.

```bash
SCENE=/path/to/phantom3-freeway-kfs
```

**Camera calibration and sparse reconstruction.** Install [COLMAP](https://colmap.github.io/install.html) (tested with 3.9.1) and make sure the `colmap` command is on your `PATH`. Place the raw images from one camera in `$SCENE/input/`. From the GS-TDOM root, run [`convert.py`](./convert.py) to estimate camera poses, reconstruct a sparse point cloud and undistort the images.

```bash
python convert.py -s "$SCENE"
```

The script writes undistorted images to `$SCENE/images/` and the corresponding COLMAP model to `$SCENE/sparse/0/`. If you already have these images and the matching `cameras.bin`, `images.bin` and `points3D.bin`, skip conversion and proceed to depth estimation.

**Weights for monocular depth estimation.** Following [Hierarchical 3D Gaussians](https://github.com/graphdeco-inria/hierarchical-3d-gaussians#weights-for-monocular-depth-estimation), we use [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) with the ViT-L backbone. Download [Depth-Anything-V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth?download=true) to `submodules/Depth-Anything-V2/checkpoints/` using the commands below.

```bash
git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git submodules/Depth-Anything-V2
mkdir -p submodules/Depth-Anything-V2/checkpoints
curl -fL "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth?download=true" \
    -o submodules/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth
```

**Depth maps and scale alignment.** Generate one relative inverse-depth map per undistorted image. Then use the [depth alignment script](https://github.com/graphdeco-inria/hierarchical-3d-gaussians/blob/main/preprocess/make_depth_scale.py) to estimate a scale and offset for each view from the sparse COLMAP points.

```bash
# 1. Generate depth maps for the scene
(
    cd submodules/Depth-Anything-V2
    python run.py --encoder vitl --img-path "$SCENE/images" \
        --outdir "$SCENE/depth" --pred-only --grayscale
)

# 2. Align the depth maps with the COLMAP reconstruction
git clone --depth 1 https://github.com/graphdeco-inria/hierarchical-3d-gaussians.git ../hierarchical-3d-gaussians
python ../hierarchical-3d-gaussians/preprocess/make_depth_scale.py \
    --base_dir "$SCENE" --depths_dir "$SCENE/depth"
```

The prepared scene should have the following layout. Each depth PNG must share its source image's filename stem.

```text
phantom3-freeway-kfs/
├── images/
│   └── 1458466557.200000.jpg
├── depth/
│   └── 1458466557.200000.png
└── sparse/0/
    ├── cameras.bin
    ├── images.bin
    ├── points3D.bin
    └── depth_params.json
```
