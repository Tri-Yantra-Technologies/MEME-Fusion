"""
Simple script to generate submission CSV from test data
Run this directly from terminal
"""

import sys
import argparse
from config import Config
from test import get_prediction_csv, check_config


def main():
    parser = argparse.ArgumentParser(
        description='Generate Submission CSV for Test Data',
        epilog='Example: python generate_submission.py --model outputs/best_model_fold_0.pt --test_images test_images --test_csv test.csv --output submission.csv'
    )
    
    # Required arguments
    parser.add_argument('--model', '--model_path', type=str, required=True,
                        dest='model_path',
                        help='Path to trained model (.pt file)')
    parser.add_argument('--test_images', '--image_folder', type=str, required=True,
                        dest='test_images',
                        help='Folder containing test images')
    parser.add_argument('--test_csv', '--csv_path', type=str, required=True,
                        dest='test_csv',
                        help='Path to test CSV file (must have "index" column)')
    parser.add_argument('--output', '-o', type=str, default='submission.csv',
                        help='Output submission CSV path (default: submission.csv)')
    
    # Optional configuration
    parser.add_argument('--modality', type=str, choices=['image', 'text', 'both'],
                        default='both', help='Modality to use (default: both)')
    parser.add_argument('--fusion', type=str,
                        choices=['early', 'late_voting', 'late_bagging', 'hybrid'],
                        default='hybrid', help='Fusion strategy (default: hybrid)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use: cuda or cpu (default: cuda)')
    
    args = parser.parse_args()
    

    # config_file = Path(args.model_path).parent / 'config.json'
    # with open(config_file) as f:
    #     saved_cfg = json.load(f)

    # config.update(
    #     USE_MODALITY=args.modality,
    #     FUSION_STRATEGY=args.fusion,
    #     DEVICE=args.device,
    #     NUM_CLASSES=saved_cfg.get('NUM_CLASSES', 5)
    # )
    # Create config
    config = Config()
    config.update(
        USE_MODALITY=args.modality,
        FUSION_STRATEGY=args.fusion,
        DEVICE=args.device,
        NUM_CLASSES =5
    )
    
    print("=" * 80)
    print("GENERATING SUBMISSION CSV")
    print("=" * 80)
    print(f"Model Type: ", end="")
    if args.modality == 'image':
        print("Image-Only")
    elif args.modality == 'text':
        print("Text-Only")
    else:
        print(f"Multimodal ({args.fusion.title()} Fusion)")
    print("-" * 80)
    print(f"Model: {args.model_path}")
    print(f"Test Images: {args.test_images}")
    print(f"Test CSV: {args.test_csv}")
    print(f"Output: {args.output}")
    print(f"Modality: {args.modality}")
    print(f"Fusion Strategy: {args.fusion}")
    print(f"Device: {args.device}")
    print("=" * 80)
    
    # Generate submission
    submission_df = get_prediction_csv(
        model_path=args.model_path,
        test_csv_path=args.test_csv,
        image_folder=args.test_images,
        output_path=args.output,
        config=config
    )
    
    print("\n" + "=" * 80)
    print("✓ SUBMISSION GENERATED SUCCESSFULLY!")
    print("=" * 80)
    print(f"File saved: {args.output}")
    print(f"Ready to submit!")
    print("=" * 80)
    print("\n💡 Note: Make sure modality/fusion match your training configuration!")
    print("   - Image-only model → --modality image")
    print("   - Text-only model → --modality text")
    print("   - Multimodal model → --modality both --fusion [strategy]")


if __name__ == '__main__':
    main()