import torch
import logging
from pathlib import Path
from transformers import DistilBertTokenizer
from model import NewsClassifier
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

class NewsPredictor:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = NewsClassifier().to(self.device)
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        # Load the latest model if no specific path is provided
        if model_path is None:
            checkpoints_dir = Path('checkpoints')
            model_files = list(checkpoints_dir.glob('best_model_*.pt'))
            if not model_files:
                raise FileNotFoundError("No model checkpoints found!")
            model_path = str(sorted(model_files)[-1])
        
        # Load model weights
        logging.info(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

    def predict_single(self, text):
        """Make a prediction for a single text with confidence score."""
        # Input validation
        if not isinstance(text, str):
            raise ValueError("Input must be a string")
        if not text.strip():
            raise ValueError("Input text cannot be empty")

        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            return_tensors='pt'
        )

        # Move to device
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)

        # Make prediction
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            prediction = torch.argmax(outputs, dim=1)
            confidence = probabilities[0][prediction].item()

        # Get prediction and confidence
        is_fake = prediction.item() == 1
        
        return {
            'prediction': 'FAKE' if is_fake else 'REAL',
            'confidence': confidence * 100,
            'probabilities': {
                'real': probabilities[0][0].item() * 100,
                'fake': probabilities[0][1].item() * 100
            }
        }

    def predict_batch(self, texts, batch_size=16):
        """Make predictions for a batch of texts."""
        if not texts:
            raise ValueError("Input texts list cannot be empty")
        
        results = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            
            # Make predictions
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                confidences = torch.max(probabilities, dim=1)[0]
            
            # Process batch results
            for j, pred in enumerate(predictions):
                is_fake = pred.item() == 1
                results.append({
                    'prediction': 'FAKE' if is_fake else 'REAL',
                    'confidence': confidences[j].item() * 100,
                    'probabilities': {
                        'real': probabilities[j][0].item() * 100,
                        'fake': probabilities[j][1].item() * 100
                    }
                })
        
        return results

def main():
    # Example usage
    predictor = NewsPredictor()
    
    # Example texts
    texts = [
        """WASHINGTON (Reuters) - The U.S. Senate passed a landmark bill today that will reshape the country's energy policy. According to officials, the legislation received bipartisan support with a vote of 68-32.""",
        
        """BREAKING: You won't believe what scientists just discovered! Mind-control chips are being secretly installed in COVID vaccines. Share this before they take it down!"""
    ]
    
    # Make predictions
    for i, text in enumerate(texts, 1):
        logging.info(f"\nAnalyzing Article {i}:")
        logging.info("-" * 50)
        logging.info(f"Text: {text[:100]}...")
        
        result = predictor.predict_single(text)
        
        logging.info(f"\nPrediction: {result['prediction']}")
        logging.info(f"Confidence: {result['confidence']:.1f}%")
        logging.info(f"Probability Distribution:")
        logging.info(f"  - Real: {result['probabilities']['real']:.1f}%")
        logging.info(f"  - Fake: {result['probabilities']['fake']:.1f}%")

if __name__ == "__main__":
    main()
