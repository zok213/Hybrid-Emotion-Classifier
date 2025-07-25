"""
🎭 Command Line Interface for Emotion Classification
Simple CLI tool for testing emotion recognition from images

Usage:
    python cli_predictor.py --image path/to/image.jpg
    python cli_predictor.py --webcam  # Use webcam for real-time prediction
    python cli_predictor.py --batch path/to/folder/  # Process multiple images
"""

import argparse
import os
import sys
from pathlib import Path
import cv2
import time
from emotion_predictor_safetensors import EmotionPredictor

def predict_single_image(predictor, image_path):
    """Predict emotion for a single image"""
    print(f"\n🖼️  Processing: {image_path}")
    print("-" * 50)
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found: {image_path}")
        return
    
    try:
        # Make prediction
        emotion, confidence = predictor.predict_from_image(image_path)
        all_probs = predictor.get_all_predictions(image_path)
        
        # Display main result
        print(f"🎯 Predicted Emotion: {emotion}")
        print(f"📊 Confidence: {confidence:.3f} ({confidence*100:.1f}%)")
        
        # Display all probabilities
        print(f"\n📈 Detailed Probabilities:")
        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
        
        for i, (emo, prob) in enumerate(sorted_probs):
            bar_length = int(prob * 30)  # Scale to 30 characters
            bar = "█" * bar_length + "░" * (30 - bar_length)
            marker = "👑" if i == 0 else "  "
            print(f"{marker} {emo:>8}: {bar} {prob:.3f} ({prob*100:.1f}%)")
        
    except Exception as e:
        print(f"❌ Error processing image: {e}")

def predict_webcam(predictor):
    """Real-time emotion prediction from webcam"""
    print("\n📷 Starting webcam emotion recognition...")
    print("Press 'q' to quit, 'SPACE' to capture and analyze")
    print("-" * 50)
    
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return
        
        last_prediction_time = 0
        prediction_interval = 2.0  # Predict every 2 seconds
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Could not read frame from webcam")
                break
            
            # Display frame
            cv2.putText(frame, "Press SPACE to analyze, Q to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Emotion Recognition - Webcam', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # Quit on 'q'
            if key == ord('q'):
                break
            
            # Analyze on spacebar or automatic interval
            current_time = time.time()
            if (key == ord(' ') or 
                (current_time - last_prediction_time) > prediction_interval):
                
                print(f"\n🔍 Analyzing frame...")
                
                try:
                    # Make prediction
                    emotion, confidence = predictor.predict_from_array(frame)
                    print(f"🎯 Emotion: {emotion} (confidence: {confidence:.3f})")
                    
                    # Display result on frame
                    result_text = f"{emotion}: {confidence:.2f}"
                    cv2.putText(frame, result_text, (10, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    last_prediction_time = current_time
                    
                except Exception as e:
                    print(f"❌ Prediction error: {e}")
        
        cap.release()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"❌ Webcam error: {e}")

def predict_batch(predictor, folder_path):
    """Process multiple images in a folder"""
    print(f"\n📁 Processing folder: {folder_path}")
    print("-" * 50)
    
    if not os.path.exists(folder_path):
        print(f"❌ Error: Folder not found: {folder_path}")
        return
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    # Find all image files
    image_files = []
    for file_path in Path(folder_path).iterdir():
        if file_path.suffix.lower() in image_extensions:
            image_files.append(file_path)
    
    if not image_files:
        print("❌ No image files found in the folder")
        return
    
    print(f"📊 Found {len(image_files)} image files")
    
    # Process each image
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_path.name}")
        
        try:
            emotion, confidence = predictor.predict_from_image(str(image_path))
            results.append({
                'file': image_path.name,
                'emotion': emotion,
                'confidence': confidence
            })
            print(f"   Result: {emotion} ({confidence:.3f})")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            results.append({
                'file': image_path.name,
                'emotion': 'Error',
                'confidence': 0.0
            })
    
    # Summary
    print(f"\n📊 Batch Processing Summary:")
    print("=" * 60)
    print(f"{'Filename':<30} {'Emotion':<10} {'Confidence':<10}")
    print("-" * 60)
    
    for result in results:
        print(f"{result['file']:<30} {result['emotion']:<10} {result['confidence']:<10.3f}")
    
    # Emotion statistics
    emotion_counts = {}
    for result in results:
        if result['emotion'] != 'Error':
            emotion_counts[result['emotion']] = emotion_counts.get(result['emotion'], 0) + 1
    
    if emotion_counts:
        print(f"\n📈 Emotion Distribution:")
        print("-" * 30)
        total = sum(emotion_counts.values())
        for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total) * 100
            print(f"{emotion:>12}: {count:>3} ({percentage:>5.1f}%)")

def main():
    parser = argparse.ArgumentParser(
        description="🎭 Emotion Classification CLI Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli_predictor.py --image photo.jpg
  python cli_predictor.py --webcam
  python cli_predictor.py --batch ./test_images/
  python cli_predictor.py --info
        """
    )
    
    parser.add_argument('--image', '-i', type=str,
                       help='Path to image file for emotion prediction')
    parser.add_argument('--webcam', '-w', action='store_true',
                       help='Use webcam for real-time emotion recognition')
    parser.add_argument('--batch', '-b', type=str,
                       help='Process all images in a folder')
    parser.add_argument('--info', action='store_true',
                       help='Show model information')
    
    args = parser.parse_args()
    
    # Welcome message
    print("🎭 Emotion Classification CLI Tool")
    print("=" * 50)
    
    # Initialize predictor
    try:
        print("🔄 Loading emotion predictor...")
        predictor = EmotionPredictor()
        
        if not predictor.is_ready:
            print("❌ Error: Predictor is not ready. Check your models.")
            sys.exit(1)
        
        print("✅ Predictor ready!")
        
    except Exception as e:
        print(f"❌ Error initializing predictor: {e}")
        sys.exit(1)
    
    # Show model info if requested
    if args.info:
        info = predictor.get_model_info()
        print(f"\n📊 Model Information:")
        print("-" * 30)
        for key, value in info.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
        return
    
    # Execute based on arguments
    if args.image:
        predict_single_image(predictor, args.image)
    elif args.webcam:
        predict_webcam(predictor)
    elif args.batch:
        predict_batch(predictor, args.batch)
    else:
        print("❌ No action specified. Use --help for usage information.")
        parser.print_help()

if __name__ == "__main__":
    main()
