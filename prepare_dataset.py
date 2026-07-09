import argparse
from config import Config
from data.prepare import prepare_dataset

def main():
    parser = argparse.ArgumentParser(
        description="Turn an input video into a NeRF-ready dataset using COLMAP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required positional arguments
    parser.add_argument("video", type=str, help="Path to the input video file (e.g., scene.mp4)")
    parser.add_argument("output", type=str, help="Path to the output dataset directory")
    
    # Optional config overrides
    parser.add_argument("--frame_step", type=int, default=None, 
                        help="Extract every Nth frame. Overrides config.frame_step")
    parser.add_argument("--max_size", type=int, default=None,
                        help="Maximum image dimension (longest edge). Overrides config.image_max_size")

    args = parser.parse_args()

    # Load default configuration
    config = Config()

    # Apply CLI overrides if provided
    if args.frame_step is not None:
        config.frame_step = args.frame_step
    if args.max_size is not None:
        config.image_max_size = args.max_size

    print("========================================")
    print("      NeRF Dataset Preparation          ")
    print("========================================")
    print(f"Input Video: {args.video}")
    print(f"Output Dir:  {args.output}")
    print(f"Frame Step:  {config.frame_step}")
    print(f"Max Size:    {config.image_max_size}")
    print("========================================")

    # Dispatch to the core preparation logic
    prepare_dataset(args.video, args.output, config)

if __name__ == "__main__":
    main()