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

**Depth maps and scale alignment.** From the GS-TDOM root, run [`preprocess/generate_depth.py`](./preprocess/generate_depth.py) with the Depth Anything V2 checkpoint prepared above. Pass the scene directory containing `images/` and `sparse/0/` as `--project_dir`.

```bash
python preprocess/generate_depth.py --project_dir "$SCENE" --depth_generator Depth-Anything-V2
```

The script saves one relative inverse-depth PNG per undistorted image in `$SCENE/depth/`. It then calls [`make_depth_scale.py`](./preprocess/make_depth_scale.py) to estimate each view's scale and offset from the sparse COLMAP points and save them in `$SCENE/sparse/0/depth_params.json`.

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

### Training

With the `gs` environment active, run [`train.py`](./train.py) from the GS-TDOM root. Use the same `SCENE` as above and a separate `MODEL` directory for each run.

```bash
MODEL=./output/phantom3-freeway-kfs
python train.py -s "$SCENE" -m "$MODEL" -r 2 --eval --iterations 35000 --disable_viewer
```

**Input resolution.** The main NPU DroneMap experiments use `-r 2` (η = 1/2). Keep the undistorted images in `$SCENE/images/` at their native size. The loader divides both width and height by two and rounds each dimension to the nearest pixel. For example, our undistorted `phantom3-freeway-kfs` images are 1899 × 1071 pixels, giving 950 × 536 pixels at `-r 2`.

For the `phantom3-ieu` resolution study, train a separate model for each setting. Use `-r 1` explicitly for full resolution. Omitting `-r` during training enables automatic downsampling for images wider than 1600 pixels.

| Width and height ratio (η) | Training flag |
| --- | --- |
| 1 | `-r 1` |
| **1/2** | **`-r 2`** |
| 1/4 | `-r 4` |
| 1/8 | `-r 8` |

**Test split.** With `--eval`, the loader sorts registered images by filename and holds out every eighth image starting with the first (indices 0, 8, 16, …). The remaining views are used for training.

The default run includes 30,000 optimization iterations followed by 5,000 iterations with opacity-based Gaussian pruning. The final saved model is `$MODEL/point_cloud/iteration_35000/point_cloud.ply`.

### Rendering

Run [`render.py`](./render.py) to render the held-out **perspective views** for image quality evaluation. Keep the prepared scene at its original path. The command below reads the split and resolution from `$MODEL/cfg_args`, so predictions and reference images use the same resolution as training. The `-r` flag controls image dimensions, independently of the TDOM pixel spacing.

```bash
python render.py -m "$MODEL" --iteration 35000 --skip_train
```

Each prediction in `$MODEL/test/ours_35000/renders/` has a matching reference image in `$MODEL/test/ours_35000/gt/`. Omit `--skip_train` to also render the training views.

### Metrics

Run [`metrics.py`](./metrics.py) to evaluate all rendered iterations under `$MODEL/test/`. The first run downloads the VGG16 and LPIPS weights if they are not already cached.

```bash
python metrics.py -m "$MODEL"
```

The script computes PSNR (dB, higher is better), SSIM (higher is better) and LPIPS (VGG, lower is better) on paired test images. These scores measure perspective view synthesis quality. They do not measure the planimetric accuracy of a TDOM.

| Output | Contents |
| --- | --- |
| `$MODEL/results.json` | Mean of each metric over the test views, grouped by rendered iteration |
| `$MODEL/per_view.json` | Individual scores keyed by iteration, metric and image filename |
