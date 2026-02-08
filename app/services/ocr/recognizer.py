from abc import ABC, abstractmethod
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import os
from typing import Tuple

class DigitRecognizer(ABC):
    @abstractmethod
    def predict(self, image_cell: np.ndarray) -> Tuple[str, float]:
        """Returns (recognized_string, confidence_score)."""
        pass

class MockDigitRecognizer(DigitRecognizer):
    def predict(self, image_cell: np.ndarray) -> Tuple[str, float]:
        # Placeholder
        return "0", 0.95

# Define the model architecture here as well to load state_dict
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) # 10 digits
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class ConvolutionalDigitRecognizer(DigitRecognizer):
    def __init__(self, model_path: str = "data/models/digit_recognizer.pth"):
        self.model = SimpleCNN()
        self.device = torch.device("cpu")
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"Loaded model from {model_path}")
            except Exception as e:
                print(f"Failed to load model: {e}")
        else:
            print(f"Model not found at {model_path}, using random weights.")
            
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def predict(self, image_cell: np.ndarray) -> Tuple[str, float]:
        # Preprocess cell: resize to 28x28, grayscale
        if len(image_cell.shape) == 3:
            gray = cv2.cvtColor(image_cell, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_cell
            
        resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Invert if needed (EMNIST is white on black)
        if np.mean(resized) > 127:
            resized = cv2.bitwise_not(resized)
            
        # Transform
        input_tensor = self.transform(resized).unsqueeze(0) # Add batch dim
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            val = str(predicted.item())
            conf = float(confidence.item())
            
        return val, conf

import pytesseract

class TesseractRecognizer(DigitRecognizer):
    def predict(self, image_cell: np.ndarray) -> Tuple[str, float]:
        """
        Uses Tesseract to recognize text/digits.
        """
        # Preprocess: Tesseract likes white background, black text.
        # But EMNIST preprocessing might have inverted it.
        # Let's ensure it's grayscale.
        if len(image_cell.shape) == 3:
            gray = cv2.cvtColor(image_cell, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_cell
            
        # Optional: thresholding? Tesseract does its own usually.
        # Configuration: --psm 6 (Assume a single uniform block of text) or 7 (Single text line)
        # -c tessedit_char_whitelist=0123456789.
        
        config = r'--psm 7 -c tessedit_char_whitelist=0123456789.'
        
        data = pytesseract.image_to_data(gray, config=config, output_type=pytesseract.Output.DICT)
        
        # Parse data to find the most confident result
        text = ""
        conf = 0.0
        
        n_boxes = len(data['text'])
        found_words = []
        confs = []
        
        for i in range(n_boxes):
            if int(data['conf'][i]) > -1:
                word = data['text'][i].strip()
                if word:
                    found_words.append(word)
                    confs.append(float(data['conf'][i]) / 100.0) # Tesseract is 0-100
                    
        if found_words:
            text = "".join(found_words)
            conf = sum(confs) / len(confs)
        else:
            text = ""
            conf = 0.0
            
        # Fallback if empty (sometimes Tesseract fails on single digits without correct page mode)
        # Try psm 10 (Single character) if text is empty? No, we expect multi-digit.
        
        if not text:
             # Try without whitelist restriction just in case
             try:
                 text = pytesseract.image_to_string(gray, config='--psm 7').strip()
                 conf = 0.5 # Unknown confidence
             except:
                 pass

        # Cleanup
        text = ''.join(filter(str.isdigit, text))
        if not text:
            text = "0"
            
        return text, conf
