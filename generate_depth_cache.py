"""Generate depth map cache using Apple Depth Pro.

Runs Depth Pro on all images in a dataset and saves raw metric depth
maps (float32 .npy) to a cache directory. These can be loaded during
training with --depth_cache_dir.

Usage:
    python generate_depth_cache.py --data_root ./datasets/data --dataset voc --output_dir ./DepthCache/voc
    python generate_depth_cache.py --data_root ./datasets/data --dataset cityscapes --output_dir ./DepthCache/cityscapes
"""

import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm


def get_image_paths(data_root, dataset, year='2012'):
    """Collect all image paths from the specified dataset."""
    if dataset == 'voc':
        base_dir = {
            '2012': 'VOCdevkit/VOC2012',
            '2012_aug': 'VOCdevkit/VOC2012',
            '2011': 'TrainVal/VOCdevkit/VOC2011',
            '2007': 'VOCdevkit/VOC2007',
        }.get(year, 'VOCdevkit/VOC2012')
        voc_root = os.path.join(data_root, base_dir)
        image_dir = os.path.join(voc_root, 'JPEGImages')

        # Collect from train and val splits
        paths = {}
        for split in ['train', 'val']:
            if year == '2012_aug' and split == 'train':
                split_f = os.path.join(data_root, 'train_aug.txt')
            else:
                split_f = os.path.join(voc_root, 'ImageSets', 'Segmentation', split + '.txt')
            if not os.path.exists(split_f):
                continue
            with open(split_f, 'r') as f:
                file_names = [x.strip() for x in f.readlines()]
            for name in file_names:
                img_path = os.path.join(image_dir, name + '.jpg')
                if os.path.exists(img_path):
                    paths[name] = img_path
        return paths

    elif dataset == 'cityscapes':
        images_dir = os.path.join(data_root, 'leftImg8bit')
        paths = {}
        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(images_dir, split)
            if not os.path.isdir(split_dir):
                continue
            for city in os.listdir(split_dir):
                city_dir = os.path.join(split_dir, city)
                if not os.path.isdir(city_dir):
                    continue
                for file_name in os.listdir(city_dir):
                    if file_name.endswith('.png'):
                        base_name = os.path.splitext(file_name)[0]
                        paths[base_name] = os.path.join(city_dir, file_name)
        return paths
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def main():
    parser = argparse.ArgumentParser(description='Generate depth cache with Depth Pro')
    parser.add_argument('--data_root', type=str, required=True, help='path to dataset root')
    parser.add_argument('--dataset', type=str, required=True, choices=['voc', 'cityscapes'])
    parser.add_argument('--output_dir', type=str, required=True, help='output directory for cached depth maps')
    parser.add_argument('--year', type=str, default='2012', help='VOC year (only for voc dataset)')
    parser.add_argument('--device', type=str, default='cuda', help='device for Depth Pro inference')
    args = parser.parse_args()

    # Import depth_pro
    try:
        import depth_pro
    except ImportError:
        print("Error: depth_pro not found. Install it with: pip install depth-pro")
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load Depth Pro model (strict official API)
    print("Loading Depth Pro model...")
    model, transform = depth_pro.create_model_and_transforms()
    model.eval()
    if args.device == 'cuda' and torch.cuda.is_available():
        model = model.to(args.device)
    else:
        args.device = 'cpu'
    print(f"Depth Pro loaded on {args.device}")

    # Collect image paths
    image_paths = get_image_paths(args.data_root, args.dataset, args.year)
    print(f"Found {len(image_paths)} images")

    # Generate depth maps
    skipped = 0
    for name, img_path in tqdm(image_paths.items(), desc="Generating depth"):
        cache_path = os.path.join(args.output_dir, name + '.npy')

        # Skip if already cached
        if os.path.exists(cache_path):
            skipped += 1
            continue

        # Use official Depth Pro API
        image, _, f_px = depth_pro.load_rgb(img_path)
        image = transform(image)
        image = image.to(args.device)

        with torch.no_grad():
            prediction = model.infer(image, f_px=f_px)
        depth = prediction["depth"].cpu().numpy()  # (H, W) metric depth in meters

        # Save raw metric depth (no normalization)
        # Use atomic write: write to tmp file then rename
        tmp_path = cache_path + '.tmp'
        np.save(tmp_path, depth.astype(np.float32))
        os.rename(tmp_path, cache_path)

    print(f"Done! Generated {len(image_paths) - skipped} depth maps, skipped {skipped} existing.")
    print(f"Cache saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
