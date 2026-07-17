import os
import cv2
import json
import numpy as np
import pycolmap
from pathlib import Path
from config import Config

def extract_frames(video_path: str, output_dir: Path, config: Config) -> Path:
    """
    Extracts frames from a video, optionally resizes them, and saves them.
    Returns the path to the directory containing the images.
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"[prepare][extract_frames] Could not open video: {video_path}")
        
    frame_idx = 0
    saved_idx = 0
    
    print(f"[prepare][extract_frames] Extracting frames ...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % config.frame_step == 0:
            h, w = frame.shape[:2]
            
            # Compute new dimensions if max_size is set
            if config.image_max_size and max(h, w) > config.image_max_size:
                scale = config.image_max_size / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Save image
            img_path = images_dir / f"{saved_idx:04d}.jpg"
            cv2.imwrite(str(img_path), frame)
            saved_idx += 1
            
        frame_idx += 1
        
    cap.release()
    print(f"[prepare][extract_frames] Extracted {saved_idx} frames.")
    return images_dir

def run_colmap(image_dir: Path, colmap_dir: Path):
    """
    Runs PYCOLMAP to extract features, match them, and build a 3D reconstruction.
    """
    colmap_dir.mkdir(parents=True, exist_ok=True)
    database_path = colmap_dir / "database.db"
    
    if database_path.exists():
        database_path.unlink()
        
    print("[prepare][run_colmap] Running COLMAP feature extraction...")
    pycolmap.extract_features(database_path, image_dir)
    
    print("[prepare][run_colmap] Running COLMAP exhaustive matching...")
    pycolmap.match_exhaustive(database_path)
    
    print("[prepare][run_colmap] Running COLMAP incremental mapping...")
    maps = pycolmap.incremental_mapping(database_path, image_dir, colmap_dir)
    
    if not maps:
        raise RuntimeError("[prepare][run_colmap] COLMAP failed to reconstruct any models.")
        
    # The first map is usually the largest/best one
    reconstruction = maps[0]
    sparse_dir = colmap_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(sparse_dir)
    print(f"[prepare][run_colmap] COLMAP reconstruction saved to {sparse_dir}")
    
    return sparse_dir

def load_colmap_data(sparse_dir: Path):
    """
    Loads the COLMAP reconstruction, extracts intrinsics, and converts
    World-to-Camera poses to NeRF-compatible Camera-to-World poses.
    """
    reconstruction = pycolmap.Reconstruction(sparse_dir)
    
    poses = []
    image_names = []
    
    # Sort images by their names to maintain frame sequence order
    valid_images = sorted(reconstruction.images.values(), key=lambda img: img.name)
    
    for img in valid_images:
        # Extract COLMAP World-to-Camera Matrix
        # COLMAP stores rotation matrix and translation vector for W2C
        R_w2c = img.cam_from_world().rotation.matrix()
        t_w2c = img.cam_from_world().translation
        
        w2c = np.eye(4)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        
        # Invert to get Camera-to-World (C2W) Matrix
        c2w = np.linalg.inv(w2c)
        
        # Coordinate System Conversion
        # COLMAP: X right, Y down, Z forward
        # NeRF(OpenGL): X right, Y up, Z back
        # We multiply the Y and Z columns of the rotation matrix by -1
        c2w[0:3, 1:3] *= -1.0
        
        poses.append(c2w)
        image_names.append(img.name)
        
    poses = np.stack(poses, axis=0) # Shape: (N, 4, 4)
    
    # Extract Camera Intrinsics (a single camera was used for the video)
    camera_id = valid_images[0].camera_id
    camera = reconstruction.cameras[camera_id]
    
    # COLMAP camera params depend on the camera model. For PINHOLE/SIMPLE_PINHOLE:
    if camera.model.name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        focal_length = camera.focal_length
        cx, cy = camera.principal_point_x, camera.principal_point_y
    elif camera.model.name in ("PINHOLE", "OPENCV"):
        fx, fy = camera.params[0], camera.params[1]
        focal_length = (fx + fy) / 2.0
        cx, cy = camera.params[2], camera.params[3]
    else:
        raise ValueError(f"[prepare][load_colmap_data] Unsupported COLMAP camera model: {camera.model_name}")
        
    intrinsics = {
        "focal": float(focal_length),
        "cx": float(cx),
        "cy": float(cy),
        "width": int(camera.width),
        "height": int(camera.height)
    }
    
    # Extract Near/Far Bounds using reconstructed 3D points
    points3d = np.array([p.xyz for p in reconstruction.points3D.values()])
    
    # Filter extreme outliers using percentiles
    near = np.percentile(np.linalg.norm(points3d, axis=1), 0.1)
    far = np.percentile(np.linalg.norm(points3d, axis=1), 99.9)
    
    bounds = {"near": float(near), "far": float(far)}
    
    return image_names, poses, intrinsics, bounds

def prepare_dataset(video_path: str, output_dir: str, config: Config):
    """
    Main orchestration function.
    Turns video -> frames -> COLMAP -> normalized poses -> serialized NeRF dataset.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Extract Frames
    images_dir = extract_frames(video_path, out_path, config)
    
    # Run COLMAP
    colmap_dir = out_path / "colmap"
    sparse_dir = run_colmap(images_dir, colmap_dir)
    
    # Load & Convert Data
    print("[prepare][load_colmap_data] Extracting poses and converting coordinate systems...")
    image_names, poses, intrinsics, bounds = load_colmap_data(sparse_dir)
    
    # Dataset Normalization (Centering and Scaling)
    # Move the center of the scene to the origin
    center = poses[:, :3, 3].mean(axis=0)
    poses[:, :3, 3] -= center
    
    # Scale poses so all cameras lie within a unit sphere
    max_radius = np.max(np.linalg.norm(poses[:, :3, 3], axis=1))
    poses[:, :3, 3] /= max_radius
    bounds["near"] /= max_radius
    bounds["far"] /= max_radius
    
    # Save Everything
    print("[prepare][load_colmap_data] Saving processed dataset parameters...")
    
    # Save the poses as a NumPy array for fast loading
    np.save(out_path / "poses.npy", poses)
    
    # Save a JSON manifest mapping images to metadata
    manifest = {
        "intrinsics": intrinsics,
        "bounds": bounds,
        "image_names": image_names
    }
    
    with open(out_path / "transforms.json", "w") as f:
        json.dump(manifest, f, indent=4)
        
    print(f"[prepare][load_colmap_data] Preprocessing complete. Data saved to {out_path}")