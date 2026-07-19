# Minimalist NeRF

A robust, from-scratch PyTorch implementation of the original [Neural Radiance Fields (NeRF)](https://arxiv.org/abs/2003.08934) paper. The volume rendering equations, camera mathematics, and sampling logic are written exactly as they appear in the paper.

## Architecture & Data Flow

The pipeline takes a raw video, extracts camera poses using `pycolmap`, trains a hierarchical (coarse-to-fine) neural radiance field, and synthesizes novel views.

```text
                   INPUT VIDEO
                        │
                        ▼
               ┌─────────────────┐
               │ Frame Extraction│
               └────────┬────────┘
                        │
                        ▼
               selected RGB frames
                        │
                        ▼
               ┌─────────────────┐
               │    COLMAP       │
               │                 │
               │ Feature extract │
               │ Matching        │
               │ SfM             │
               └────────┬────────┘
                        │
                        ▼
               Camera intrinsics K
               Camera poses [R|t]
               Scene reconstruction
                        │
                        ▼
             ┌─────────────────────┐
             │   NeRF Dataset      │
             │                     │
             │ images              │
             │ poses               │
             │ intrinsics          │
             │ near/far bounds     │
             └──────────┬──────────┘
                        │
                        ▼
                 TRAINING LOOP
                        │
             ┌──────────┴──────────┐
             ▼                     ▼
       Coarse NeRF            Fine NeRF
             │                     │
             └──────────┬──────────┘
                        ▼
                 Volume Rendering
                        │
                        ▼
                    RGB image
                        │
                        ▼
                 Compare to GT
                        │
                        ▼
                     MSE loss
                        │
                        ▼
                   Backpropagation
                        │
                        └──────► repeat
```

## Installation
Create a virtual environment and install the required dependencies (requires PyTorch and pycolmap):

```code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Quickstart
The pipeline is split into three parts.

### Data Preparation
Convert a raw video into a NeRF-ready coordinate system. This extracts frames, runs COLMAP for Structure-from-Motion, and normalizes the camera poses.
```code
python prepare_dataset.py ./test/video.mp4 ./test/dataset_output --frame_step 20 --max_size 512
```

### Training
Train the Coarse and Fine MLPs. The script automatically handles learning rate decay, ray sampling, and periodic checkpointing/validation.
```code
python train.py ./test/dataset_output
```

### Inference (Novel View Synthesis)
Generate a smooth fly-through video by interpolating novel camera poses through the learned radiance field.
```code
python infer.py \
    --checkpoint ./test/checkpoints/step_200000.pt \
    --dataset ./test/dataset_output \
    --out ./test/final_render.mp4 \
    --frames 120
```

## Project Structure

- **prepare_dataset.py** & **data/prepare.py**: Handles all messy real-world video processing, COLMAP interfacing, and OpenGL coordinate conversions.
- **data/dataset.py**: Loads the normalized dataset and strictly handles fast, flattened ray sampling.
- **model.py**: The raw NeRF MLP architecture with skip connections. Outputs pure density and RGB.
- **render.py**: The mathematical heart of the project. Contains the differentiable volume rendering equations and noise-injection physics.
- **sampling.py**: Stratified (coarse) and Hierarchical Inverse Transform (fine) ray sampling.
- **camera.py**: Pure PyTorch matrix operations mapping pixels to 3D world rays.
- **encoding.py**: Stateless Fourier positional encoding.
- **train.py** & **infer.py**: Clean, functional orchestration loops (no bloated Trainer classes).