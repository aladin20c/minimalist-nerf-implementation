

### Instructions

```code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install requirements.txt
```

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