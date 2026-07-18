import os
import cv2
import json
import torch
import argparse
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

from config import Config
from model import NeRF
from render import render_image

def load_model(checkpoint_path: str, device: str) -> Tuple[NeRF, Optional[NeRF], Config]:
    """Loads a trained NeRF model and config from a checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = Config()
    
    coarse_model = NeRF(hidden_width=config.hidden_width, num_layers=config.num_layers).to(device)
    coarse_model.load_state_dict(ckpt['coarse_state_dict'])
    coarse_model.eval()
    
    fine_model = None
    if 'fine_state_dict' in ckpt:
        fine_model = NeRF(hidden_width=config.hidden_width, num_layers=config.num_layers).to(device)
        fine_model.load_state_dict(ckpt['fine_state_dict'])
        fine_model.eval()
        
    return coarse_model, fine_model, config

def render_view(pose: torch.Tensor, coarse_model: NeRF, fine_model: Optional[NeRF], config: Config, intrinsics: dict, bounds: dict, device: str) -> np.ndarray:
    """Renders a single novel view to a numpy array."""
    h, w, focal = intrinsics['height'], intrinsics['width'], intrinsics['focal']
    near, far = bounds['near'], bounds['far']
    
    with torch.no_grad():
        img_tensor = render_image(
            pose.to(device), h, w, focal, 
            coarse_model, fine_model, config, near, far
        )
        
    # Convert PyTorch tensor [0, 1] to Numpy uint8 [0, 255] for video saving
    img_np = img_tensor.cpu().numpy()
    img_np = np.clip(img_np, 0.0, 1.0)
    img_uint8 = (img_np * 255.0).astype(np.uint8)
    return img_uint8

def render_path(poses: torch.Tensor, coarse_model: NeRF, fine_model: Optional[NeRF], config: Config, intrinsics: dict, bounds: dict, device: str) -> List[np.ndarray]:
    """Renders a sequence of novel camera poses into a list of frames."""
    frames = []
    print(f"[infer] Rendering {len(poses)} frames...")
    
    for i, pose in enumerate(poses):
        frame = render_view(pose, coarse_model, fine_model, config, intrinsics, bounds, device)
        frames.append(frame)
        print(f"[infer] Rendered frame {i+1}/{len(poses)}")
        
    return frames

def save_video(frames: List[np.ndarray], output_path: str, fps: int = 30):
    """Saves a list of RGB frames as an MP4 video."""
    if not frames:
        print("[infer] No frames to save.")
        return
        
    h, w, _ = frames[0].shape
    
    # cv2 expects BGR format for writing videos
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    for frame in frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
        
    out.release()
    print(f"[infer] Video saved to {output_path}")

def generate_novel_poses(dataset_poses: np.ndarray, num_frames: int = 60) -> torch.Tensor:
    """
    Generates a novel camera path by interpolating between the existing dataset poses.
    This creates a smooth fly-through of the scene.
    """
    p0 = dataset_poses[0]
    p1 = dataset_poses[-1] if len(dataset_poses) > 1 else dataset_poses[0]
    
    t_vals = np.linspace(0, 1, num_frames)
    novel_poses = np.zeros((num_frames, 4, 4))
    
    # Simple linear interpolation for the camera matrix
    # (In a production NeRF, this is often replaced with a spiral path algorithm)
    for i, t in enumerate(t_vals):
        novel_poses[i] = (1.0 - t) * p0 + t * p1
        
    return torch.from_numpy(novel_poses).float()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a video fly-through from a trained NeRF")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint.pt")
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset directory (for intrinsics)")
    parser.add_argument("--out", type=str, default="nerf_render.mp4", help="Output video path")
    parser.add_argument("--frames", type=int, default=60, help="Number of frames to render")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load models
    coarse, fine, cfg = load_model(args.checkpoint, device)
    
    # Load dataset metadata to get the original poses and intrinsics
    with open(os.path.join(args.dataset, "transforms.json"), "r") as f:
        manifest = json.load(f)
        
    original_poses = np.load(os.path.join(args.dataset, "poses.npy"))
    
    # Generate a novel path
    path_poses = generate_novel_poses(original_poses, num_frames=args.frames)
    
    # Render all frames along the path
    video_frames = render_path(
        path_poses, coarse, fine, cfg, 
        manifest['intrinsics'], manifest['bounds'], device
    )
    
    # Compile into an MP4
    save_video(video_frames, args.out)