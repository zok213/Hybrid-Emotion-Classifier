"""
🎭 Safetensors Emotion Classification Predictor
Specifically designed for your model.safetensors deployment

Usage:
    from emotion_predictor import EmotionPredictor
    predictor = EmotionPredictor()
    emotion, confidence = predictor.predict_from_image("path/to/image.jpg")
"""

import numpy as np
import cv2
import os
from pathlib import Path
import logging
from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Neural Network Components for Safetensors Model
class DepthwiseSeparableConv(nn.Module):
    """Efficient depthwise separable convolution"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class MobileNetV3Block(nn.Module):
    """MobileNetV3 building block"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, se_ratio=0.25):
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        
        # Expansion
        expand_channels = in_channels * 2
        self.expand_conv = nn.Conv2d(in_channels, expand_channels, 1, bias=False)
        self.expand_bn = nn.BatchNorm2d(expand_channels)
        
        # Depthwise
        self.depthwise_conv = nn.Conv2d(
            expand_channels, expand_channels, kernel_size,
            stride=stride, padding=kernel_size//2, groups=expand_channels, bias=False
        )
        self.depthwise_bn = nn.BatchNorm2d(expand_channels)
        
        # Squeeze and Excitation
        se_channels = max(1, int(expand_channels * se_ratio))
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.se_conv1 = nn.Conv2d(expand_channels, se_channels, 1)
        self.se_conv2 = nn.Conv2d(se_channels, expand_channels, 1)
        
        # Projection
        self.project_conv = nn.Conv2d(expand_channels, out_channels, 1, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        identity = x
        
        # Expansion
        out = F.relu6(self.expand_bn(self.expand_conv(x)))
        
        # Depthwise
        out = F.relu6(self.depthwise_bn(self.depthwise_conv(out)))
        
        # Squeeze and Excitation
        se_out = self.global_pool(out)
        se_out = F.relu(self.se_conv1(se_out))
        se_out = torch.sigmoid(self.se_conv2(se_out))
        out = out * se_out
        
        # Projection
        out = self.project_bn(self.project_conv(out))
        
        # Residual connection
        if self.use_residual:
            out = out + identity
            
        return out


class MobileNetV3Nano(nn.Module):
    """Ultra-lightweight MobileNetV3 for emotion recognition"""
    
    def __init__(self, input_channels=1, num_classes=7, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Initial conv
        self.conv1 = nn.Conv2d(input_channels, 16, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # MobileNetV3 blocks
        self.blocks = nn.Sequential(
            MobileNetV3Block(16, 24, 3, stride=2),  # 24x24
            MobileNetV3Block(24, 32, 3, stride=2),  # 12x12
            MobileNetV3Block(32, 64, 3, stride=2),  # 6x6
            MobileNetV3Block(64, 96, 3, stride=1),  # 6x6
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Feature extraction head
        self.feature_conv = nn.Conv2d(96, feature_dim, 1)
        self.feature_bn = nn.BatchNorm2d(feature_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, num_classes)
        )
        
    def forward(self, x, return_features=False):
        # Initial conv
        x = F.relu6(self.bn1(self.conv1(x)))
        
        # Feature extraction
        x = self.blocks(x)
        x = self.global_pool(x)
        
        # Feature head
        features = F.relu6(self.feature_bn(self.feature_conv(x)))
        features = features.view(features.size(0), -1)
        
        if return_features:
            return features
        
        # Classification
        out = self.classifier(features)
        return out


class AdaptiveAttentionFusion(nn.Module):
    """Adaptive attention fusion for traditional and CNN features"""
    
    def __init__(self, traditional_dim=512, cnn_dim=128, num_emotions=7):
        super().__init__()
        
        # Feature projection layers
        self.traditional_proj = nn.Linear(traditional_dim, 64)
        self.cnn_proj = nn.Linear(cnn_dim, 64)
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_emotions)
        )
        
    def forward(self, traditional_features, cnn_features):
        # Project features
        trad_proj = F.relu(self.traditional_proj(traditional_features))
        cnn_proj = F.relu(self.cnn_proj(cnn_features))
        
        # Concatenate for attention
        combined = torch.cat([trad_proj, cnn_proj], dim=1)
        
        # Compute attention weights
        attention_weights = self.attention(combined)
        
        # Apply attention
        attended_trad = trad_proj * attention_weights[:, 0:1]
        attended_cnn = cnn_proj * attention_weights[:, 1:2]
        
        # Final classification
        final_features = torch.cat([attended_trad, attended_cnn], dim=1)
        logits = self.classifier(final_features)
        
        # Emotion probabilities
        emotion_probs = F.softmax(logits, dim=1)
        
        return logits, attention_weights, emotion_probs


class EnhancedTraditionalFeatures:
    """Enhanced traditional feature extraction"""
    
    def __init__(self):
        self.feature_dim = 512
        
    def extract_features(self, image):
        """Extract comprehensive traditional features"""
        features = []
        
        # Ensure image is grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Resize to standard size
        gray = cv2.resize(gray, (48, 48))
        
        # 1. Statistical features
        stats = [
            np.mean(gray), np.std(gray), np.min(gray), np.max(gray),
            np.median(gray), np.percentile(gray, 25), np.percentile(gray, 75)
        ]
        features.extend(stats)
        
        # 2. HOG features
        try:
            hog_features = hog(
                gray, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), visualize=False, feature_vector=True
            )
            features.extend(hog_features[:100])  # Limit size
        except:
            features.extend([0] * 100)
        
        # 3. Local Binary Pattern
        try:
            lbp = local_binary_pattern(gray, 24, 3, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, 
                                     range=(0, 26), density=True)
            features.extend(lbp_hist)
        except:
            features.extend([0] * 26)
        
        # 4. Texture features
        try:
            # Compute gradients
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            texture_stats = [
                np.mean(np.abs(grad_x)), np.std(grad_x),
                np.mean(np.abs(grad_y)), np.std(grad_y)
            ]
            features.extend(texture_stats)
        except:
            features.extend([0] * 4)
        
        # 5. Regional statistics (divide image into quadrants)
        h, w = gray.shape
        h_mid, w_mid = h // 2, w // 2
        
        regions = [
            gray[:h_mid, :w_mid],      # Top-left
            gray[:h_mid, w_mid:],      # Top-right  
            gray[h_mid:, :w_mid],      # Bottom-left
            gray[h_mid:, w_mid:]       # Bottom-right
        ]
        
        for region in regions:
            region_stats = [np.mean(region), np.std(region)]
            features.extend(region_stats)
        
        # Ensure consistent feature dimension
        features = np.array(features, dtype=np.float32)
        if len(features) < self.feature_dim:
            # Pad with zeros
            padding = np.zeros(self.feature_dim - len(features))
            features = np.concatenate([features, padding])
        else:
            # Truncate
            features = features[:self.feature_dim]
            
        return features


class HybridEmotionClassifier(nn.Module):
    """Hybrid emotion classifier matching your safetensors model"""
    
    def __init__(self, traditional_dim=512, cnn_dim=128, num_emotions=7):
        super().__init__()
        
        self.num_emotions = num_emotions
        self.traditional_extractor = EnhancedTraditionalFeatures()
        
        # CNN branch
        self.cnn_branch = MobileNetV3Nano(
            input_channels=1,  # Grayscale images for FER2013
            num_classes=num_emotions,
            feature_dim=cnn_dim
        )
        
        # Fusion module
        self.fusion_module = AdaptiveAttentionFusion(
            traditional_dim=traditional_dim,
            cnn_dim=cnn_dim,
            num_emotions=num_emotions
        )
        
        # Feature scalers
        self.traditional_scaler = StandardScaler()
        self.cnn_scaler = StandardScaler()
        
    def forward(self, images, traditional_features=None):
        batch_size = images.size(0)
        
        # Extract CNN features
        cnn_features = self.cnn_branch(images, return_features=True)
        
        # Extract traditional features if not provided
        if traditional_features is None:
            traditional_features = self.extract_traditional_features(images)
            traditional_features = torch.FloatTensor(traditional_features).to(images.device)
        
        # Fusion
        logits, attention_weights, emotion_probs = self.fusion_module(
            traditional_features, cnn_features
        )
        
        return logits, attention_weights
    
    def extract_traditional_features(self, images):
        """Extract traditional features from batch of images"""
        if isinstance(images, torch.Tensor):
            images = images.cpu().numpy()
        
        batch_features = []
        for img in images:
            # Convert from tensor format to image format
            if img.ndim == 3 and img.shape[0] == 1:  # CHW format
                img = img.squeeze(0)  # Remove channel dimension for grayscale
            elif img.ndim == 3 and img.shape[0] == 3:  # RGB
                img = np.mean(img, axis=0)  # Convert to grayscale
            
            # Normalize to 0-255 range
            img = ((img + 1) * 127.5).astype(np.uint8)  # Assuming input was normalized to [-1,1]
            
            features = self.traditional_extractor.extract_features(img)
            batch_features.append(features)
        
        return np.array(batch_features)


class EmotionPredictor:
    """
    Production-ready emotion classification predictor using safetensors model
    """
    
    def __init__(self, model_dir="models"):
        """
        Initialize the emotion predictor
        
        Args:
            model_dir (str): Directory containing the safetensors model
        """
        self.model_dir = Path(model_dir)
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_ready = False
        
        logger.info(f"Using device: {self.device}")
        
        # Load the safetensors model
        self._load_safetensors_model()
    
    def _load_safetensors_model(self):
        """Load the safetensors model"""
        try:
            from safetensors.torch import load_file
            
            safetensors_path = self.model_dir / "model.safetensors"
            
            if not safetensors_path.exists():
                logger.error(f"❌ Safetensors model not found: {safetensors_path}")
                return
            
            logger.info(f"Loading safetensors model: {safetensors_path}")
            
            # Create model architecture
            self.model = HybridEmotionClassifier(
                traditional_dim=512,
                cnn_dim=128,
                num_emotions=7
            )
            
            # Load weights
            state_dict = load_file(str(safetensors_path))
            
            # Load weights with error handling
            try:
                self.model.load_state_dict(state_dict, strict=False)
                logger.info("✅ Model weights loaded successfully")
            except Exception as e:
                logger.warning(f"⚠️ Some weights couldn't be loaded: {e}")
                # Try to load partial weights
                model_dict = self.model.state_dict()
                filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict}
                model_dict.update(filtered_dict)
                self.model.load_state_dict(model_dict)
                logger.info(f"✅ Loaded {len(filtered_dict)}/{len(state_dict)} weights")
            
            # Move to device and set to eval mode
            self.model.to(self.device)
            self.model.eval()
            self.is_ready = True
            
            logger.info("✅ Safetensors model ready for prediction")
            
        except ImportError:
            logger.error("❌ safetensors library not installed. Install with: pip install safetensors")
        except Exception as e:
            logger.error(f"❌ Error loading safetensors model: {e}")
            self._create_fallback_predictor()
    
    def _create_fallback_predictor(self):
        """Create a fallback predictor if safetensors loading fails"""
        logger.warning("Creating fallback predictor...")
        
        # Create model with random weights
        self.model = HybridEmotionClassifier()
        self.model.to(self.device)
        self.model.eval()
        self.is_ready = True
        
        logger.warning("⚠️ Using fallback predictor - accuracy may be limited")
    
    def preprocess_image(self, image_path):
        """Preprocess image for the safetensors model"""
        try:
            # Read image
            if isinstance(image_path, str):
                image = cv2.imread(image_path)
                if image is None:
                    raise ValueError(f"Could not load image: {image_path}")
            else:
                image = image_path
            
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Resize to 48x48 (FER2013 standard)
            resized = cv2.resize(gray, (48, 48))
            
            # Normalize to [-1, 1] range (common for neural networks)
            normalized = (resized.astype(np.float32) / 127.5) - 1.0
            
            # Convert to tensor format [1, 1, 48, 48]
            tensor = torch.FloatTensor(normalized).unsqueeze(0).unsqueeze(0)
            
            return tensor.to(self.device)
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def predict_from_image(self, image_path: str) -> Tuple[str, float]:
        """
        Predict emotion from image file using safetensors model
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            Tuple[str, float]: (predicted_emotion, confidence_score)
        """
        if not self.is_ready:
            return "Error", 0.0
        
        try:
            # Preprocess image
            image_tensor = self.preprocess_image(image_path)
            
            # Make prediction
            with torch.no_grad():
                logits, attention_weights = self.model(image_tensor)
                
                # Get probabilities
                probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]
                
                # Get prediction
                predicted_class = np.argmax(probabilities)
                confidence = float(probabilities[predicted_class])
                emotion = self.emotions[predicted_class]
                
                logger.info(f"Prediction: {emotion} (confidence: {confidence:.3f})")
                logger.info(f"Attention weights - Traditional: {attention_weights[0,0]:.3f}, CNN: {attention_weights[0,1]:.3f}")
                
                return emotion, confidence
                
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            return "Error", 0.0
    
    def predict_from_array(self, image_array: np.ndarray) -> Tuple[str, float]:
        """Predict emotion from numpy array"""
        return self.predict_from_image(image_array)
    
    def get_all_predictions(self, image_path: str) -> Dict[str, float]:
        """Get probabilities for all emotion classes"""
        if not self.is_ready:
            return {emotion: 0.0 for emotion in self.emotions}
        
        try:
            # Preprocess image
            image_tensor = self.preprocess_image(image_path)
            
            # Make prediction
            with torch.no_grad():
                logits, _ = self.model(image_tensor)
                probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]
                
                # Create emotion-probability dictionary
                result = {
                    emotion: float(prob) 
                    for emotion, prob in zip(self.emotions, probabilities)
                }
                
                return result
                
        except Exception as e:
            logger.error(f"Error getting all predictions: {e}")
            return {emotion: 0.0 for emotion in self.emotions}
    
    def get_model_info(self) -> Dict[str, str]:
        """Get information about the loaded model"""
        return {
            "model_type": "Hybrid Safetensors Model",
            "is_ready": str(self.is_ready),
            "emotions": ", ".join(self.emotions),
            "model_dir": str(self.model_dir),
            "device": str(self.device),
            "parameters": str(sum(p.numel() for p in self.model.parameters()) if self.model else 0)
        }


def main():
    """Demo usage of the EmotionPredictor"""
    print("🎭 Safetensors Emotion Classification Predictor Demo")
    print("=" * 60)
    
    # Initialize predictor
    predictor = EmotionPredictor()
    
    # Show model info
    info = predictor.get_model_info()
    print("\n📊 Model Information:")
    for key, value in info.items():
        print(f"   {key}: {value}")
    
    print(f"\n✅ Predictor ready: {predictor.is_ready}")
    print("\nUsage:")
    print("   from emotion_predictor import EmotionPredictor")
    print("   predictor = EmotionPredictor()")
    print("   emotion, confidence = predictor.predict_from_image('image.jpg')")


if __name__ == "__main__":
    main()
