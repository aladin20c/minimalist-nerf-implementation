import os
import torch
import argparse
from pathlib import Path

from config import Config
from data.dataset import NeRFDataset
from model import NeRF
from render import render_rays, render_image
from utils import mse, psnr, save_image

def save_checkpoint(path: Path, step: int, coarse: NeRF, fine: NeRF, optimizer: torch.optim.Optimizer, config: Config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'step': step,
        'coarse_state_dict': coarse.state_dict(),
        'fine_state_dict': fine.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)

def load_checkpoint(path: str, coarse: NeRF, fine: NeRF, optimizer: torch.optim.Optimizer):
    ckpt = torch.load(path)
    coarse.load_state_dict(ckpt['coarse_state_dict'])
    fine.load_state_dict(ckpt['fine_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    return ckpt['step']

def train_step(dataset: NeRFDataset, coarse_model: NeRF, fine_model: NeRF, optimizer: torch.optim.Optimizer, config: Config):
    optimizer.zero_grad()
    
    # Sample random rays from the entire dataset
    rays_o, rays_d, target_rgb = dataset.sample_rays(config.rays_per_batch)
    
    # Render rays
    ret = render_rays(rays_o, rays_d, dataset.near, dataset.far, coarse_model, fine_model, config, is_train=True)
    
    # Compute loss (Original NeRF trains coarse and fine models simultaneously)
    loss_coarse = mse(ret['rgb_coarse'], target_rgb)
    loss_fine = mse(ret['rgb_fine'], target_rgb)
    loss = loss_coarse + loss_fine
    
    # 4. Backprop
    loss.backward()
    optimizer.step()
    
    return loss.item(), psnr(ret['rgb_fine'], target_rgb).item()

def train(dataset: NeRFDataset, config: Config):
    device = config.device
    
    # Initialize models
    coarse_model = NeRF(hidden_width=config.hidden_width, num_layers=config.num_layers).to(device)
    fine_model = NeRF(hidden_width=config.hidden_width, num_layers=config.num_layers).to(device)
    
    # Setup optimizer
    params = list(coarse_model.parameters()) + list(fine_model.parameters())
    optimizer = torch.optim.Adam(params, lr=config.learning_rate)
    
    start_step = 0
    # Resume from checkpoint
    ckpt_path = Path(config.checkpoint_dir) / "latest.pt"
    if ckpt_path.exists():
        start_step = load_checkpoint(str(ckpt_path), coarse_model, fine_model, optimizer)
        print(f"Resumed from step {start_step}")

    print("[train] Starting training...")
    for step in range(start_step, config.iterations + 1):
        # Explicit Exponential Learning Rate Decay
        decay_rate = 0.1
        new_lr = config.learning_rate * (decay_rate ** (step / config.lr_decay_steps))
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
            
        # Perform optimization step
        loss, current_psnr = train_step(dataset, coarse_model, fine_model, optimizer, config)
        
        # Logging
        if step % config.log_every == 0:
            print(f"[train] Step {step:06d} | Loss: {loss:.5f} | PSNR: {current_psnr:.2f} | LR: {new_lr:.6f}")
            
        # Validation
        if step % config.validate_every == 0 and step > 0:
            print(f"[train] Validating at step {step}...")
            coarse_model.eval()
            fine_model.eval()
            
            # Render a single validation view (e.g., the first pose)
            pose = dataset.poses[0]
            with torch.no_grad():
                val_img = render_image(pose, dataset.height, dataset.width, dataset.focal, 
                                       coarse_model, fine_model, config, dataset.near, dataset.far)
            
            val_dir = Path("validation")
            val_dir.mkdir(exist_ok=True)
            save_image(val_img, str(val_dir / f"step_{step:06d}.png"))
            
            coarse_model.train()
            fine_model.train()
            
        # Save checkpoint
        if step % config.checkpoint_every == 0 and step > 0:
            save_checkpoint(Path(config.checkpoint_dir) / f"step_{step:06d}.pt", step, coarse_model, fine_model, optimizer, config)
            save_checkpoint(ckpt_path, step, coarse_model, fine_model, optimizer, config) # overwrite latest
            
    print("[train] Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a NeRF model")
    parser.add_argument("data_dir", type=str, help="Path to prepared dataset directory")
    args = parser.parse_args()
    
    cfg = Config()
    dataset = NeRFDataset(args.data_dir, device=cfg.device)
    train(dataset, cfg)