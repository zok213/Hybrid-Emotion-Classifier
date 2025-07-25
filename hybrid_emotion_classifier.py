"""
🔬 Novel Hybrid Emotion Classification Architecture
Publication-Ready Implementation: Traditional Features + Lightweight CNN Fusion

Research Paper: "Adaptive Multi-Scale Feature Fusion for Emotion Recognition: 
Bridging Traditional Computer Vision and Lightweight Deep Learning"

Authors: [Your Name]
Date: June 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import logging
from typing import Tuple, Dict, List, Optional
import time
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class MobileNetV3Nano(nn.Module):
    """
    Ultra-lightweight CNN for emotion recognition
    Novel contribution: <500K parameters, optimized for 48x48 faces
    """
    
    def __init__(self, input_channels=3, num_classes=7, feature_dim=128):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # Efficient feature extraction backbone
        self.features = nn.Sequential(
            # Initial convolution
            nn.Conv2d(input_channels, 16, 3, stride=2, padding=1, bias=False),  # 48->24
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            # Depthwise separable blocks
            DepthwiseSeparableConv(16, 24, 3, stride=1, padding=1),  # 24x24
            DepthwiseSeparableConv(24, 32, 3, stride=2, padding=1),  # 12x12
            
            # Add SE block for attention
            SEBlock(32),
            
            DepthwiseSeparableConv(32, 48, 3, stride=1, padding=1),  # 12x12
            DepthwiseSeparableConv(48, 64, 3, stride=2, padding=1),  # 6x6
            
            # Another SE block
            SEBlock(64),
            
            # Final feature extraction
            DepthwiseSeparableConv(64, feature_dim, 3, stride=1, padding=1),  # 6x6
            
            # Global average pooling
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        # Classification head (optional, for standalone use)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, num_classes)
        )
          # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, return_features=True):
        features = self.features(x)
        
        if return_features:
            return features
        else:
            logits = self.classifier(features)
            return logits

class EnhancedTraditionalFeatures:
    """
    Novel multi-scale traditional feature extraction
    Research contribution: Adaptive spatial-aware feature engineering
    """
    
    def __init__(self):
        self.feature_dim = 512  # Total traditional feature dimension
        
        # HOG parameters for multi-scale extraction
        self.hog_configs = [
            {'orientations': 9, 'pixels_per_cell': (4, 4), 'cells_per_block': (2, 2)},  # Fine details
            {'orientations': 9, 'pixels_per_cell': (8, 8), 'cells_per_block': (2, 2)},  # Standard
            {'orientations': 9, 'pixels_per_cell': (16, 16), 'cells_per_block': (1, 1)} # Coarse
        ]
        
        # LBP parameters for multi-scale extraction
        self.lbp_configs = [
            {'radius': 1, 'n_points': 8},   # Fine texture
            {'radius': 2, 'n_points': 16},  # Medium texture
            {'radius': 3, 'n_points': 24}   # Coarse texture
        ]
    
    def extract_multiscale_hog(self, image: np.ndarray) -> np.ndarray:
        """Extract HOG features at multiple scales"""
        hog_features = []
        
        for config in self.hog_configs:
            try:
                features = hog(
                    image,
                    orientations=config['orientations'],
                    pixels_per_cell=config['pixels_per_cell'],
                    cells_per_block=config['cells_per_block'],
                    block_norm='L2-Hys',
                    visualize=False,
                    feature_vector=True
                )
                hog_features.append(features)
            except Exception as e:
                logger.warning(f"HOG extraction failed for config {config}: {e}")
                # Add zeros as fallback
                hog_features.append(np.zeros(100))  # Approximate feature length
        
        return np.concatenate(hog_features)
    
    def extract_multiscale_lbp(self, image: np.ndarray) -> np.ndarray:
        """Extract LBP features at multiple scales"""
        lbp_features = []
        
        for config in self.lbp_configs:
            try:
                lbp = local_binary_pattern(
                    image, 
                    config['n_points'], 
                    config['radius'], 
                    method='uniform'
                )
                
                # Calculate histogram
                hist, _ = np.histogram(
                    lbp.ravel(), 
                    bins=config['n_points'] + 2,
                    range=(0, config['n_points'] + 1),
                    density=True
                )
                lbp_features.append(hist)
            except Exception as e:
                logger.warning(f"LBP extraction failed for config {config}: {e}")
                # Add zeros as fallback
                lbp_features.append(np.zeros(config['n_points'] + 2))
        
        return np.concatenate(lbp_features)
    
    def extract_spatial_statistics(self, image: np.ndarray) -> np.ndarray:
        """Extract spatial-aware statistical features"""
        h, w = image.shape
        features = []
        
        # Global statistics
        features.extend([
            np.mean(image), np.std(image), np.var(image),
            np.min(image), np.max(image), np.median(image),
            np.percentile(image, 25), np.percentile(image, 75)
        ])
        
        # Regional statistics (divide image into 3x3 grid)
        for i in range(3):
            for j in range(3):
                region = image[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3]
                if region.size > 0:
                    features.extend([
                        np.mean(region), np.std(region),
                        np.max(region) - np.min(region)  # Range
                    ])
                else:
                    features.extend([0, 0, 0])
        
        # Edge features
        edges = cv2.Canny((image * 255).astype(np.uint8), 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        features.append(edge_density)
        
        # Intensity distribution features
        hist, _ = np.histogram(image, bins=8, range=(0, 1), density=True)
        features.extend(hist)
        
        return np.array(features)
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract all traditional features"""
        # Ensure image is grayscale and normalized
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0
        
        # Resize to standard size
        image = cv2.resize(image, (48, 48))
        
        # Extract different feature types
        hog_features = self.extract_multiscale_hog(image)
        lbp_features = self.extract_multiscale_lbp(image)
        stat_features = self.extract_spatial_statistics(image)
        
        # Combine all features
        all_features = np.concatenate([hog_features, lbp_features, stat_features])
        
        # Pad or truncate to fixed dimension
        if len(all_features) > self.feature_dim:
            all_features = all_features[:self.feature_dim]
        elif len(all_features) < self.feature_dim:
            padding = np.zeros(self.feature_dim - len(all_features))
            all_features = np.concatenate([all_features, padding])
        
        return all_features

class AdaptiveAttentionFusion(nn.Module):
    """
    Novel adaptive attention mechanism for fusing traditional and CNN features
    Research contribution: Dynamic feature weighting based on input and emotion type
    """
    
    def __init__(self, traditional_dim=512, cnn_dim=128, hidden_dim=256, num_emotions=7):
        super().__init__()
        
        self.traditional_dim = traditional_dim
        self.cnn_dim = cnn_dim
        self.num_emotions = num_emotions
        
        # Feature projection layers
        self.traditional_proj = nn.Linear(traditional_dim, hidden_dim)
        self.cnn_proj = nn.Linear(cnn_dim, hidden_dim)
        
        # Cross-attention mechanism
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Feature importance scoring
        self.importance_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2),  # Weights for traditional vs CNN
            nn.Softmax(dim=1)
        )
        
        # Emotion-specific adaptation
        self.emotion_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, hidden_dim)
            )
            for _ in range(num_emotions)
        ])
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_emotions)
        )
    
    def forward(self, traditional_features, cnn_features):
        batch_size = traditional_features.size(0)
        
        # Project features to common space
        trad_proj = self.traditional_proj(traditional_features)  # [B, hidden_dim]
        cnn_proj = self.cnn_proj(cnn_features)  # [B, hidden_dim]
        
        # Cross-attention between feature types
        # Reshape for attention: [B, 1, hidden_dim] for each feature type
        trad_expanded = trad_proj.unsqueeze(1)  # [B, 1, hidden_dim]
        cnn_expanded = cnn_proj.unsqueeze(1)    # [B, 1, hidden_dim]
        
        # Attention: traditional features attend to CNN features
        attended_trad, _ = self.cross_attention(
            trad_expanded, cnn_expanded, cnn_expanded
        )
        attended_trad = attended_trad.squeeze(1)  # [B, hidden_dim]
        
        # Attention: CNN features attend to traditional features  
        attended_cnn, _ = self.cross_attention(
            cnn_expanded, trad_expanded, trad_expanded
        )
        attended_cnn = attended_cnn.squeeze(1)  # [B, hidden_dim]
        
        # Compute importance weights
        combined_features = torch.cat([attended_trad, attended_cnn], dim=1)
        importance_weights = self.importance_net(combined_features)  # [B, 2]
        
        # Weighted fusion
        fused_features = (
            importance_weights[:, 0:1] * attended_trad +
            importance_weights[:, 1:2] * attended_cnn
        )
        
        # Get preliminary predictions for emotion-specific adaptation
        prelim_logits = self.fusion_layer(fused_features)
        prelim_probs = F.softmax(prelim_logits, dim=1)
        
        # Emotion-specific adaptation
        adapted_features = torch.zeros_like(fused_features)
        for emotion_idx, adapter in enumerate(self.emotion_adapters):
            emotion_weight = prelim_probs[:, emotion_idx:emotion_idx+1]  # [B, 1]
            adapted_feat = adapter(fused_features)
            adapted_features += emotion_weight * adapted_feat
        
        # Final prediction
        final_logits = self.fusion_layer(adapted_features)
        
        return final_logits, importance_weights, prelim_probs

class UncertaintyEstimation(nn.Module):
    """
    Novel uncertainty quantification for emotion recognition
    Research contribution: Epistemic + Aleatoric uncertainty estimation
    """
    
    def __init__(self, input_dim, num_classes=7):
        super().__init__()
        
        # Mean prediction network
        self.mean_net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim // 2, num_classes)
        )
        
        # Variance prediction network (for aleatoric uncertainty)
        self.var_net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim // 2, num_classes),
            nn.Softplus()  # Ensure positive variance
        )
    
    def forward(self, x, training=True, num_samples=10):
        if training:
            # Single forward pass during training
            mean_logits = self.mean_net(x)
            var_logits = self.var_net(x)
            return mean_logits, var_logits
        else:
            # Monte Carlo sampling for epistemic uncertainty
            mean_predictions = []
            var_predictions = []
            
            for _ in range(num_samples):
                mean_logits = self.mean_net(x)
                var_logits = self.var_net(x)
                mean_predictions.append(F.softmax(mean_logits, dim=1))
                var_predictions.append(var_logits)
            
            # Compute uncertainties
            mean_preds = torch.stack(mean_predictions)  # [num_samples, batch, classes]
            epistemic_uncertainty = torch.var(mean_preds, dim=0)  # [batch, classes]
            aleatoric_uncertainty = torch.mean(torch.stack(var_predictions), dim=0)
            
            # Total uncertainty
            total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
            
            # Final prediction (mean of samples)
            final_prediction = torch.mean(mean_preds, dim=0)
            
            return final_prediction, epistemic_uncertainty, aleatoric_uncertainty, total_uncertainty

class HybridEmotionClassifier(nn.Module):
    """
    Novel Hybrid Emotion Classification Architecture
    Research contribution: Adaptive fusion of traditional CV and lightweight CNN features
    """
    
    def __init__(self, 
                 traditional_dim=512, 
                 cnn_dim=128, 
                 num_emotions=7,
                 use_uncertainty=True):
        super().__init__()
        
        self.num_emotions = num_emotions
        self.use_uncertainty = use_uncertainty
        
        # Traditional feature extractor (will be used externally)
        self.traditional_extractor = EnhancedTraditionalFeatures()
          # Lightweight CNN branch
        self.cnn_branch = MobileNetV3Nano(
            input_channels=3,  # RGB images
            num_classes=num_emotions,
            feature_dim=cnn_dim
        )
        
        # Adaptive fusion module
        self.fusion_module = AdaptiveAttentionFusion(
            traditional_dim=traditional_dim,
            cnn_dim=cnn_dim,
            num_emotions=num_emotions
        )
        
        # Uncertainty estimation (optional)
        if use_uncertainty:
            self.uncertainty_module = UncertaintyEstimation(
                input_dim=cnn_dim + traditional_dim,
                num_classes=num_emotions
            )
        
        # Feature scalers (will be fitted during training)
        self.traditional_scaler = StandardScaler()
        self.cnn_scaler = StandardScaler()
        
        # Performance tracking
        self.training_stats = {
            'traditional_importance': [],
            'cnn_importance': [],
            'uncertainty_scores': []
        }
    def extract_traditional_features(self, images):
        """Extract traditional features from batch of images"""
        if isinstance(images, torch.Tensor):
            images = images.cpu().numpy()
        
        batch_features = []
        for img in images:
            # img is in CHW format, convert to HWC for OpenCV
            if img.ndim == 3 and img.shape[0] == 3:  # RGB channels first
                img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
            elif img.ndim == 3 and img.shape[2] != 3:  # Incorrect format
                img = img.squeeze()  # Try to remove extra dims
                
            # Ensure we have a valid image
            if img.ndim == 2:
                # Already grayscale, good
                pass
            elif img.ndim == 3 and img.shape[2] == 3:
                # RGB image, will be converted to grayscale in extract_features
                pass
            else:
                # Fallback: use first channel or reshape
                if img.ndim == 3:
                    img = img[:, :, 0] if img.shape[2] > 0 else img[0, :, :]
                else:
                    img = img.reshape(224, 224) if img.size == 224*224 else cv2.resize(img.reshape(-1, 224), (224, 224))
            
            try:
                features = self.traditional_extractor.extract_features(img)
                batch_features.append(features)
            except Exception as e:
                logger.warning(f"Feature extraction failed for image: {e}")
                # Add zero features as fallback
                batch_features.append(np.zeros(self.traditional_extractor.feature_dim))
        
        return np.array(batch_features)
    
    def forward(self, images, traditional_features=None, return_uncertainty=False):
        """
        Forward pass through hybrid architecture
        
        Args:
            images: Input images [B, C, H, W] 
            traditional_features: Pre-computed traditional features [B, traditional_dim]
            return_uncertainty: Whether to compute uncertainty estimates
        """
        batch_size = images.size(0)
        
        # Extract CNN features
        cnn_features = self.cnn_branch(images, return_features=True)  # [B, cnn_dim]
        
        # Extract traditional features if not provided
        if traditional_features is None:
            traditional_features = self.extract_traditional_features(images)
            traditional_features = torch.FloatTensor(traditional_features).to(images.device)
        
        # Normalize features
        if self.training:
            # Fit scalers during training
            trad_np = traditional_features.detach().cpu().numpy()
            cnn_np = cnn_features.detach().cpu().numpy()
            
            # Update scalers (incremental learning could be added here)
            traditional_features_scaled = torch.FloatTensor(
                self.traditional_scaler.fit_transform(trad_np)
            ).to(images.device)
            cnn_features_scaled = torch.FloatTensor(
                self.cnn_scaler.fit_transform(cnn_np)
            ).to(images.device)
        else:
            # Use fitted scalers
            trad_np = traditional_features.detach().cpu().numpy()
            cnn_np = cnn_features.detach().cpu().numpy()
            
            traditional_features_scaled = torch.FloatTensor(
                self.traditional_scaler.transform(trad_np)
            ).to(images.device)
            cnn_features_scaled = torch.FloatTensor(
                self.cnn_scaler.transform(cnn_np)
            ).to(images.device)
        
        # Adaptive fusion
        fused_logits, importance_weights, emotion_probs = self.fusion_module(
            traditional_features_scaled, cnn_features_scaled
        )
        
        # Track importance weights for analysis
        if self.training:
            self.training_stats['traditional_importance'].append(
                importance_weights[:, 0].mean().item()
            )
            self.training_stats['cnn_importance'].append(
                importance_weights[:, 1].mean().item()
            )
        
        # Uncertainty estimation
        if return_uncertainty and self.use_uncertainty:
            combined_features = torch.cat([
                traditional_features_scaled, cnn_features_scaled
            ], dim=1)
            
            if self.training:
                mean_logits, var_logits = self.uncertainty_module(
                    combined_features, training=True
                )
                return fused_logits, importance_weights, mean_logits, var_logits
            else:
                uncertainty_pred, epistemic, aleatoric, total = self.uncertainty_module(
                    combined_features, training=False
                )
                return fused_logits, importance_weights, uncertainty_pred, epistemic, aleatoric, total
        
        return fused_logits, importance_weights
    
    def __call__(self, images):
        """Simple forward call for compatibility - returns only main predictions"""
        outputs = self.forward(images, return_uncertainty=False)
        if isinstance(outputs, tuple):
            return outputs[0]  # Return just the main logits
        return outputs
    
    def get_feature_importance_stats(self):
        """Get statistics about feature importance during training"""
        if not self.training_stats['traditional_importance']:
            return None
        
        return {
            'traditional_mean': np.mean(self.training_stats['traditional_importance']),
            'traditional_std': np.std(self.training_stats['traditional_importance']),
            'cnn_mean': np.mean(self.training_stats['cnn_importance']),
            'cnn_std': np.std(self.training_stats['cnn_importance']),
        }
    def count_parameters(self):
        """Count total number of parameters"""
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        cnn_params = sum(p.numel() for p in self.cnn_branch.parameters() if p.requires_grad)
        fusion_params = sum(p.numel() for p in self.fusion_module.parameters() if p.requires_grad)
        
        if self.use_uncertainty:
            uncertainty_params = sum(p.numel() for p in self.uncertainty_module.parameters() if p.requires_grad)
        else:
            uncertainty_params = 0
        
        return {
            'total': total_params,
            'cnn_branch': cnn_params,
            'fusion_module': fusion_params,
            'uncertainty_module': uncertainty_params
        }
    
    def predict_with_uncertainty(self, images, n_samples=10):
        """
        Predict with uncertainty quantification for research validation
        
        Args:
            images: Input images [B, C, H, W]
            n_samples: Number of Monte Carlo samples for uncertainty
            
        Returns:
            predictions: Softmax predictions [B, num_classes]
            uncertainties: Total uncertainty scores [B]
        """
        self.eval()
        
        with torch.no_grad():
            # Get basic predictions
            if len(images.shape) == 3:
                images = images.unsqueeze(0)  # Add batch dimension if needed
                
            # Extract features
            traditional_features = self.extract_traditional_features(images)
            traditional_features = torch.FloatTensor(traditional_features).to(images.device)
            
            # Forward pass
            if self.use_uncertainty:
                fused_logits, importance_weights = self.forward(
                    images, traditional_features, return_uncertainty=False
                )
                
                # Monte Carlo dropout for uncertainty estimation
                uncertainties = []
                predictions_list = []
                
                for _ in range(n_samples):
                    # Enable dropout
                    self.train()
                    with torch.no_grad():
                        sample_logits, _ = self.forward(
                            images, traditional_features, return_uncertainty=False
                        )
                        sample_probs = F.softmax(sample_logits, dim=1)
                        predictions_list.append(sample_probs.cpu().numpy())
                
                # Calculate uncertainty metrics
                predictions_array = np.array(predictions_list)  # [n_samples, batch, classes]
                mean_predictions = np.mean(predictions_array, axis=0)  # [batch, classes]
                epistemic_uncertainty = np.var(predictions_array, axis=0)  # [batch, classes]
                
                # Total uncertainty as sum of variances across classes
                total_uncertainty = np.sum(epistemic_uncertainty, axis=1)  # [batch]
                
                self.eval()  # Reset to eval mode
                
                return mean_predictions, total_uncertainty
            else:
                # Simple prediction without uncertainty
                fused_logits, _ = self.forward(images, traditional_features)
                predictions = F.softmax(fused_logits, dim=1).cpu().numpy()
                
                # Simple confidence-based uncertainty (1 - max_prob)
                uncertainties = 1.0 - np.max(predictions, axis=1)
                
                return predictions, uncertainties

class HybridLoss(nn.Module):
    """
    Novel loss function for hybrid architecture training
    Research contribution: Multi-objective optimization for fusion learning
    """
    
    def __init__(self, 
                 alpha=1.0,      # Main classification loss weight
                 beta=0.1,       # Uncertainty loss weight  
                 gamma=0.05,     # Feature importance regularization weight
                 use_uncertainty=True):
        super().__init__()
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.use_uncertainty = use_uncertainty
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, predictions, targets, importance_weights=None, 
                mean_logits=None, var_logits=None):
        """
        Compute hybrid loss
        
        Args:
            predictions: Main predictions [B, num_classes]
            targets: Ground truth labels [B]
            importance_weights: Feature importance weights [B, 2]
            mean_logits: Mean predictions for uncertainty [B, num_classes]
            var_logits: Variance predictions for uncertainty [B, num_classes]
        """
        # Main classification loss
        main_loss = self.ce_loss(predictions, targets)
        total_loss = self.alpha * main_loss
        
        # Uncertainty loss (if available)
        if self.use_uncertainty and mean_logits is not None and var_logits is not None:
            # Negative log likelihood with learned variance
            mean_probs = F.log_softmax(mean_logits, dim=1)
            nll_loss = F.nll_loss(mean_probs, targets, reduction='none')
            
            # Gather variances for correct classes
            target_vars = var_logits.gather(1, targets.unsqueeze(1)).squeeze(1)
            
            # Uncertainty-aware loss: NLL weighted by inverse variance + regularization
            uncertainty_loss = torch.mean(nll_loss / target_vars + 0.5 * torch.log(target_vars))
            total_loss += self.beta * uncertainty_loss
        
        # Feature importance regularization (encourage balanced usage)
        if importance_weights is not None:
            # Encourage both features to be used (prevent collapse to one)
            trad_weight = importance_weights[:, 0]
            cnn_weight = importance_weights[:, 1]
            
            # Penalty for extreme weights (too close to 0 or 1)
            balance_penalty = torch.mean(
                torch.abs(trad_weight - 0.5) + torch.abs(cnn_weight - 0.5)            )
            total_loss += self.gamma * balance_penalty
        
        return total_loss, {
            'main_loss': main_loss.item(),
            'uncertainty_loss': uncertainty_loss.item() if 'uncertainty_loss' in locals() else 0.0,
            'balance_penalty': balance_penalty.item() if 'balance_penalty' in locals() else 0.0,
            'total_loss': total_loss.item()
        }

# Example usage and testing
if __name__ == "__main__":
    # Test the hybrid architecture
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = HybridEmotionClassifier(
        traditional_dim=512,
        cnn_dim=128,
        num_emotions=7,
        use_uncertainty=True
    ).to(device)
    
    # Print model statistics
    param_stats = model.count_parameters()
    print("🔬 Hybrid Emotion Classifier - Parameter Statistics:")
    print(f"  Total parameters: {param_stats['total']:,}")
    print(f"  CNN branch: {param_stats['cnn_branch']:,}")
    print(f"  Fusion module: {param_stats['fusion_module']:,}")
    print(f"  Uncertainty module: {param_stats['uncertainty_module']:,}")
    
    # Test forward pass
    batch_size = 4
    test_images = torch.randn(batch_size, 1, 48, 48).to(device)
    test_targets = torch.randint(0, 7, (batch_size,)).to(device)
    
    print(f"\n🧪 Testing forward pass with batch size {batch_size}...")
    
    # Forward pass
    model.train()
    start_time = time.time()
    
    outputs = model(test_images, return_uncertainty=True)
    if len(outputs) == 4:  # Training mode with uncertainty
        predictions, importance_weights, mean_logits, var_logits = outputs
    else:
        predictions, importance_weights = outputs
        mean_logits, var_logits = None, None
    
    inference_time = time.time() - start_time
    
    print(f"✅ Forward pass successful!")
    print(f"  Inference time: {inference_time*1000:.2f}ms")
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Importance weights shape: {importance_weights.shape}")
    print(f"  Traditional feature importance: {importance_weights[:, 0].mean().item():.3f}")
    print(f"  CNN feature importance: {importance_weights[:, 1].mean().item():.3f}")
    
    # Test loss computation
    criterion = HybridLoss(use_uncertainty=True)
    loss, loss_components = criterion(
        predictions, test_targets, importance_weights, mean_logits, var_logits
    )
    
    print(f"\n📊 Loss computation:")
    for component, value in loss_components.items():
        print(f"  {component}: {value:.4f}")
    
    print(f"\n🎯 Model ready for research experiments!")
    print(f"💡 Novel contributions implemented:")
    print(f"   ✅ Adaptive attention fusion")
    print(f"   ✅ Multi-scale traditional features")
    print(f"   ✅ Ultra-lightweight CNN (<500K params)")
    print(f"   ✅ Uncertainty quantification")
    print(f"   ✅ Feature importance analysis")
