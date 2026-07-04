import os
import cv2
import numpy as np
import pycolmap


def extract_frames(video_path:str,output_dir:str,frame_step:int = 1):
    """Extract frames from a video at a given step interval"""
    os.makedirs(output_dir,exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    frame_index = 0
    saved_index = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success : 
            break

        if frame_index % frame_step == 0 : 
            out_path = os.path.join(output_dir, f"frame_{saved_index:04d}.png")
            cv2.imwrite(out_path,frame)
            saved_index += 1

        frame_index += 1

    cap.release()

def run_colmap(image_dir:str, colmap_dir:str):
    """Runs pycolmap pipeline on the extracted frames from the video"""
    os.makedirs(colmap_dir,exist_ok=True)
    database_path = os.path.join(colmap_dir,"database.db")
    if os.path.exists(database_path) : os.remove(database_path)

    print("[prepare.py][run_colmap]Extracting features...")
    pycolmap.extract_features(database_path=database_path,image_path=image_dir)

    print("[prepare.py][run_colmap]Matching features...")
    pycolmap.match_exhaustive(database_path)

    print("[prepare.py][run_colmap]Running incremental mapping...")
    maps = pycolmap.incremental_mapping(database_path=database_path,image_path=image_dir,output_path=colmap_dir)
    if not maps : raise RuntimeError("[prepare.py][run_colmap] Ecxtracting scene failed")

    # Save the best reconstruction
    maps[0].write(colmap_dir)
    print("[prepare.py][run_colmap]Results saved.")

def load_colmap_data(colmap_dir:str)-> dict:
    """ Load Poses, intrinstics, and bounds from the colmap output """
    reconstruction = pycolmap.Reconstruction(colmap_dir)

    #All images shared the same camera !!!!
    camera_id = list(reconstruction.cameras.keys())[0]
    camera = reconstruction.cameras[camera_id]

    #Simple pinhole parameters [focal_length, cx, cy]
    focal = float(camera.params[0])
    width = camera.width
    height = camera.height

    image_names = []
    poses = []

    for image_id, image in sorted(reconstruction.images.items(), key=lambda x: x[1].name):
        image_names.append(image.name)

        cam_from_world = image.cam_from_world()

        R_w2c = cam_from_world.rotation.matrix()
        t_w2c = cam_from_world.translation

        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c

        c2w = np.eye(4)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = t_c2w

        # Convert from colmap's OpenCV coordinate system (x right, y down, z forward) to NeRF's OpenGL coordinate system (x right, y up, z backward)
        c2w[:3, 1:3] *= -1

        poses.append(c2w)

    poses = np.stack(poses, axis=0)

    # Near/far bounds can be estimated from the sparse point cloud
    points3d = np.array([p.xyz for p in reconstruction.points3D.values()])
    near = np.percentile(np.linalg.norm(points3d, axis=1), 5)  # 5th percentile distance
    far = np.percentile(np.linalg.norm(points3d, axis=1), 95)  # 95th percentile distance
    
    return {
        "image_names": image_names,
        "poses": poses,
        "focal": focal,
        "height": height,
        "width": width,
        "near": float(near),
        "far": float(far)
    }

def prepare_dataset(video_path: str, output_dir: str, frame_step):
    """Main entry point for dataset preparation."""
    image_dir = os.path.join(output_dir, "images")
    colmap_dir = os.path.join(output_dir, "colmap")
    
    extract_frames(video_path, image_dir, frame_step)
    run_colmap(image_dir, colmap_dir)
    data_dict = load_colmap_data(colmap_dir)
    data_dict["image_dir"] = image_dir        
    return data_dict
