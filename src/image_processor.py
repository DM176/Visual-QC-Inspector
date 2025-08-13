"""
Image Processor for Visual QC Inspector
Handles image preprocessing, enhancement, and analysis.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import matplotlib.pyplot as plt

class ImageProcessor:
    """Image processing utilities for defect detection."""
    
    def __init__(self):
        self.preprocessing_methods = {
            'gaussian_blur': self.apply_gaussian_blur,
            'median_blur': self.apply_median_blur,
            'bilateral_filter': self.apply_bilateral_filter,
            'sharpen': self.sharpen_image,
            'enhance_contrast': self.enhance_contrast,
            'normalize': self.normalize_image,
            'histogram_equalization': self.histogram_equalization,
            'edge_enhancement': self.enhance_edges
        }
        
    def preprocess_image(self, image, methods=None):
        """
        Apply preprocessing methods to an image.
        
        Args:
            image: Input image (numpy array)
            methods: List of preprocessing methods to apply
            
        Returns:
            Preprocessed image
        """
        if methods is None:
            methods = ['normalize', 'gaussian_blur']
            
        processed_image = image.copy()
        
        for method in methods:
            if method in self.preprocessing_methods:
                processed_image = self.preprocessing_methods[method](processed_image)
                
        return processed_image
        
    def apply_gaussian_blur(self, image, kernel_size=(5, 5), sigma=1.0):
        """Apply Gaussian blur to reduce noise."""
        return cv2.GaussianBlur(image, kernel_size, sigma)
        
    def apply_median_blur(self, image, kernel_size=5):
        """Apply median blur to reduce salt-and-pepper noise."""
        return cv2.medianBlur(image, kernel_size)
        
    def apply_bilateral_filter(self, image, d=15, sigma_color=75, sigma_space=75):
        """Apply bilateral filter to preserve edges while smoothing."""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        
    def sharpen_image(self, image):
        """Sharpen the image using unsharp masking."""
        # Convert to PIL Image for easier processing
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Apply unsharp mask
        sharpened = pil_image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        
        # Convert back to OpenCV format
        return cv2.cvtColor(np.array(sharpened), cv2.COLOR_RGB2BGR)
        
    def enhance_contrast(self, image, factor=1.5):
        """Enhance image contrast."""
        # Convert to PIL Image
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(pil_image)
        enhanced = enhancer.enhance(factor)
        
        # Convert back to OpenCV format
        return cv2.cvtColor(np.array(enhanced), cv2.COLOR_RGB2BGR)
        
    def normalize_image(self, image):
        """Normalize image pixel values."""
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        
    def histogram_equalization(self, image):
        """Apply histogram equalization to improve contrast."""
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            
            # Convert back to BGR
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # Grayscale image
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(image)
            
    def enhance_edges(self, image):
        """Enhance edges in the image."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate edges to make them more prominent
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Convert back to BGR
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        # Blend with original image
        alpha = 0.3
        enhanced = cv2.addWeighted(image, 1 - alpha, edges_bgr, alpha, 0)
        
        return enhanced
        
    def analyze_image_quality(self, image):
        """
        Analyze image quality metrics.
        
        Returns:
            Dictionary with quality metrics
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Calculate metrics
        metrics = {}
        
        # Brightness
        metrics['brightness'] = np.mean(gray)
        
        # Contrast
        metrics['contrast'] = np.std(gray)
        
        # Sharpness (using Laplacian variance)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        metrics['sharpness'] = laplacian.var()
        
        # Noise estimation
        # Apply Gaussian blur and compare with original
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = cv2.absdiff(gray, blurred)
        metrics['noise_level'] = np.mean(noise)
        
        # Dynamic range
        metrics['dynamic_range'] = np.max(gray) - np.min(gray)
        
        return metrics
        
    def detect_image_artifacts(self, image):
        """
        Detect common image artifacts that might affect defect detection.
        
        Returns:
            Dictionary with detected artifacts
        """
        artifacts = {}
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Check for motion blur
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        artifacts['motion_blur'] = laplacian.var() < 100
        
        # Check for overexposure
        artifacts['overexposure'] = np.mean(gray) > 200
        
        # Check for underexposure
        artifacts['underexposure'] = np.mean(gray) < 50
        
        # Check for noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = cv2.absdiff(gray, blurred)
        artifacts['high_noise'] = np.mean(noise) > 10
        
        return artifacts
        
    def resize_image(self, image, target_size=None, max_size=None):
        """
        Resize image while maintaining aspect ratio.
        
        Args:
            image: Input image
            target_size: Target size as (width, height)
            max_size: Maximum size (larger dimension)
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        
        if target_size:
            new_width, new_height = target_size
        elif max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * max_size / width)
            else:
                new_height = max_size
                new_width = int(width * max_size / height)
        else:
            return image
            
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
    def crop_image(self, image, x, y, width, height):
        """Crop image to specified region."""
        return image[y:y+height, x:x+width]
        
    def rotate_image(self, image, angle):
        """Rotate image by specified angle."""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height))
        
        return rotated
        
    def create_image_pyramid(self, image, levels=4):
        """
        Create image pyramid for multi-scale processing.
        
        Returns:
            List of images at different scales
        """
        pyramid = [image]
        
        for i in range(1, levels):
            # Resize by factor of 2
            height, width = pyramid[i-1].shape[:2]
            new_width = width // 2
            new_height = height // 2
            
            if new_width > 0 and new_height > 0:
                resized = cv2.resize(pyramid[i-1], (new_width, new_height))
                pyramid.append(resized)
            else:
                break
                
        return pyramid
        
    def extract_features(self, image, method='orb'):
        """
        Extract features from image for analysis.
        
        Args:
            image: Input image
            method: Feature extraction method ('orb', 'sift', 'surf')
            
        Returns:
            Features and descriptors
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        if method == 'orb':
            detector = cv2.ORB_create()
        elif method == 'sift':
            detector = cv2.SIFT_create()
        elif method == 'surf':
            detector = cv2.xfeatures2d.SURF_create()
        else:
            raise ValueError(f"Unknown feature extraction method: {method}")
            
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        
        return keypoints, descriptors
        
    def compare_images(self, image1, image2, method='ssim'):
        """
        Compare two images for similarity.
        
        Args:
            image1, image2: Images to compare
            method: Comparison method ('ssim', 'mse', 'psnr')
            
        Returns:
            Similarity score
        """
        if len(image1.shape) == 3:
            gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        else:
            gray1 = image1
            
        if len(image2.shape) == 3:
            gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
        else:
            gray2 = image2
            
        # Ensure same size
        if gray1.shape != gray2.shape:
            gray2 = cv2.resize(gray2, gray1.shape[::-1])
            
        if method == 'mse':
            return np.mean((gray1.astype(float) - gray2.astype(float)) ** 2)
        elif method == 'psnr':
            mse = np.mean((gray1.astype(float) - gray2.astype(float)) ** 2)
            if mse == 0:
                return float('inf')
            return 20 * np.log10(255.0 / np.sqrt(mse))
        elif method == 'ssim':
            # Simplified SSIM calculation
            mu1 = np.mean(gray1)
            mu2 = np.mean(gray2)
            sigma1 = np.std(gray1)
            sigma2 = np.std(gray2)
            sigma12 = np.mean((gray1 - mu1) * (gray2 - mu2))
            
            c1 = (0.01 * 255) ** 2
            c2 = (0.03 * 255) ** 2
            
            ssim = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / \
                   ((mu1 ** 2 + mu2 ** 2 + c1) * (sigma1 ** 2 + sigma2 ** 2 + c2))
            
            return ssim
        else:
            raise ValueError(f"Unknown comparison method: {method}") 