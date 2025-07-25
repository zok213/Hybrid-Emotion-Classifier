"""
🧪 Test Script for Emotion Classification Deployment
Verify that all components work correctly

Run this script to test your deployment:
    python test_deployment.py
"""

import os
import sys
import numpy as np
from PIL import Image
import tempfile
import requests
import time
import subprocess

def test_emotion_predictor():
    """Test the core emotion predictor module"""
    print("🧪 Testing EmotionPredictor module...")
    
    try:
        from emotion_predictor import EmotionPredictor
        
        # Initialize predictor
        predictor = EmotionPredictor()
        
        # Check if model is ready
        if not predictor.is_ready:
            print("❌ Predictor not ready")
            return False
        
        # Test model info
        info = predictor.get_model_info()
        print(f"   Model Type: {info['model_type']}")
        print(f"   Ready: {info['is_ready']}")
        
        # Create a test image
        test_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        
        # Save test image
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            Image.fromarray(test_image).save(tmp.name)
            
            # Test prediction
            emotion, confidence = predictor.predict_from_image(tmp.name)
            print(f"   Test Prediction: {emotion} (confidence: {confidence:.3f})")
            
            # Test all predictions
            all_probs = predictor.get_all_predictions(tmp.name)
            print(f"   Probabilities: {len(all_probs)} emotions")
            
            # Clean up
            os.unlink(tmp.name)
        
        print("✅ EmotionPredictor test passed")
        return True
        
    except Exception as e:
        print(f"❌ EmotionPredictor test failed: {e}")
        return False

def test_cli_tool():
    """Test the command line interface"""
    print("\n🧪 Testing CLI tool...")
    
    try:
        # Test info command
        result = subprocess.run([
            sys.executable, 'cli_predictor.py', '--info'
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("✅ CLI info command works")
        else:
            print(f"❌ CLI info command failed: {result.stderr}")
            return False
        
        # Create test image for CLI
        test_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            Image.fromarray(test_image).save(tmp.name)
            
            # Test image prediction
            result = subprocess.run([
                sys.executable, 'cli_predictor.py', '--image', tmp.name
            ], capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                print("✅ CLI image prediction works")
            else:
                print(f"❌ CLI image prediction failed: {result.stderr}")
                return False
            
            # Clean up
            os.unlink(tmp.name)
        
        print("✅ CLI tool test passed")
        return True
        
    except Exception as e:
        print(f"❌ CLI tool test failed: {e}")
        return False

def test_web_app():
    """Test the Flask web application"""
    print("\n🧪 Testing Flask web app...")
    
    try:
        # Start the web app in background
        import threading
        from web_app import app
        
        # Set testing mode
        app.config['TESTING'] = True
        
        def run_app():
            app.run(port=5001, debug=False, use_reloader=False)
        
        # Start app in thread
        app_thread = threading.Thread(target=run_app, daemon=True)
        app_thread.start()
        
        # Wait for app to start
        time.sleep(3)
        
        # Test health endpoint
        try:
            response = requests.get('http://localhost:5001/health', timeout=10)
            if response.status_code == 200:
                print("✅ Health endpoint works")
            else:
                print(f"❌ Health endpoint failed: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"❌ Health endpoint unreachable: {e}")
            return False
        
        # Test model info endpoint
        try:
            response = requests.get('http://localhost:5001/model_info', timeout=10)
            if response.status_code == 200:
                data = response.json()
                print(f"   Model info: {data.get('model_type', 'Unknown')}")
                print("✅ Model info endpoint works")
            else:
                print(f"❌ Model info endpoint failed: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"❌ Model info endpoint error: {e}")
            return False
        
        # Test file upload endpoint
        try:
            # Create test image
            test_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                Image.fromarray(test_image).save(tmp.name)
                
                # Upload file
                with open(tmp.name, 'rb') as f:
                    files = {'file': f}
                    response = requests.post(
                        'http://localhost:5001/predict', 
                        files=files, 
                        timeout=30
                    )
                
                if response.status_code == 200:
                    data = response.json()
                    if data.get('success'):
                        print(f"   Prediction: {data.get('emotion')} ({data.get('confidence')})")
                        print("✅ File upload prediction works")
                    else:
                        print(f"❌ Prediction failed: {data.get('error')}")
                        return False
                else:
                    print(f"❌ Upload endpoint failed: {response.status_code}")
                    return False
                
                # Clean up
                os.unlink(tmp.name)
                
        except requests.exceptions.RequestException as e:
            print(f"❌ Upload endpoint error: {e}")
            return False
        
        print("✅ Web app test passed")
        return True
        
    except Exception as e:
        print(f"❌ Web app test failed: {e}")
        return False

def test_dependencies():
    """Test that all required dependencies are available"""
    print("\n🧪 Testing dependencies...")
    
    required_packages = [
        'numpy', 'cv2', 'PIL', 'sklearn', 'joblib', 
        'flask', 'requests', 'skimage'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'sklearn':
                import sklearn
            elif package == 'skimage':
                import skimage
            else:
                __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("✅ All dependencies available")
        return True

def test_model_files():
    """Test that model files exist and are readable"""
    print("\n🧪 Testing model files...")
    
    model_dir = "models"
    expected_files = [
        "ensemble_classifier_FIXED.pkl",
        "ensemble_classifier_BACKUP.pkl", 
        "simple_test_model.pkl",
        "model.safetensors"
    ]
    
    if not os.path.exists(model_dir):
        print(f"❌ Model directory not found: {model_dir}")
        return False
    
    found_models = []
    for model_file in expected_files:
        model_path = os.path.join(model_dir, model_file)
        if os.path.exists(model_path):
            size_mb = os.path.getsize(model_path) / (1024 * 1024)
            print(f"   ✅ {model_file} ({size_mb:.1f} MB)")
            found_models.append(model_file)
        else:
            print(f"   ❌ {model_file} - NOT FOUND")
    
    if found_models:
        print(f"✅ Found {len(found_models)} model files")
        return True
    else:
        print("❌ No model files found")
        return False

def main():
    """Run all tests"""
    print("🧪 Emotion Classification Deployment Test Suite")
    print("=" * 60)
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Model Files", test_model_files),
        ("EmotionPredictor", test_emotion_predictor),
        ("CLI Tool", test_cli_tool),
        ("Web App", test_web_app),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<20}: {status}")
        if result:
            passed += 1
    
    print("-" * 60)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your deployment is ready.")
        print("\nNext steps:")
        print("1. Start the web app: python web_app.py")
        print("2. Or use CLI: python cli_predictor.py --help")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please fix the issues above.")
        print("Check the deployment guide for troubleshooting.")

if __name__ == "__main__":
    main()
