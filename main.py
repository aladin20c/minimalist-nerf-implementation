from data.prepare import prepare_dataset

def main():
    video_path = "./test/input_video.mp4"
    output_dir = "./test/test_scene"

    print("Running dataset preparation...")
    data = prepare_dataset(video_path, output_dir, config=None)

    print("\n--- Success! ---")
    print(f"Registered images: {len(data['image_names'])}")
    print(f"Poses shape:       {data['poses'].shape}")
    print(f"Focal length:      {data['focal']:.2f}")
    print(f"Resolution:        {data['width']}x{data['height']}")
    print(f"Near / Far bounds: {data['near']:.2f} / {data['far']:.2f}")

if __name__ == "__main__":
    main()