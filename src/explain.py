import torch
import logging
import numpy as np
from pathlib import Path
from transformers import DistilBertTokenizer
from model import NewsClassifier
import re

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

class NewsExplainer:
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
    
    def analyze_credibility_markers(self, text):
        """Analyze text for credibility markers."""
        markers = {
            'has_source': False,
            'has_location': False,
            'has_numbers': False,
            'has_quotes': False,
            'paragraph_length': 0
        }
        
        # Check for sources
        source_pattern = r'\b(Reuters|AP|AFP|according to|sources|officials)\b'
        markers['has_source'] = bool(re.search(source_pattern, text, re.IGNORECASE))
        
        # Check for locations
        location_pattern = r'\b(WASHINGTON|LONDON|PARIS|MOSCOW|BEIJING|TOKYO)\b'
        markers['has_location'] = bool(re.search(location_pattern, text))
        
        # Check for numbers
        markers['has_numbers'] = bool(re.search(r'\d+', text))
        
        # Check for quotes
        markers['has_quotes'] = bool(re.search(r'["\'"].+?["\']', text))
        
        # Get paragraph length
        markers['paragraph_length'] = len(text.split())
        
        return markers
    
    def explain_prediction(self, text):
        """Make a prediction and provide detailed explanation."""
        # Make prediction
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            return_tensors='pt'
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            prediction = torch.argmax(outputs, dim=1)
            confidence = probabilities[0][prediction].item()
        
        # Analyze credibility markers
        markers = self.analyze_credibility_markers(text)
        
        # Generate explanation
        is_fake = prediction.item() == 1
        explanation = {
            'prediction': 'FAKE' if is_fake else 'REAL',
            'confidence': confidence * 100,
            'probabilities': {
                'real': probabilities[0][0].item() * 100,
                'fake': probabilities[0][1].item() * 100
            },
            'credibility_markers': markers,
            'explanation': self._generate_explanation(
                is_fake, 
                confidence * 100, 
                markers
            )
        }
        
        return explanation
    
    def _generate_explanation(self, is_fake, confidence, markers):
        """Generate a human-readable explanation for the prediction."""
        explanation = []
        
        # Confidence level interpretation
        if confidence >= 90:
            confidence_desc = "very confident"
        elif confidence >= 70:
            confidence_desc = "confident"
        else:
            confidence_desc = "somewhat confident"
        
        explanation.append(f"The model is {confidence_desc} ({confidence:.1f}%) that this article is {is_fake and 'fake' or 'real'} news.")
        
        # Analyze credibility markers
        if is_fake:
            if not markers['has_source']:
                explanation.append("- The text lacks credible source citations, which is common in fake news.")
            if not markers['has_location']:
                explanation.append("- No specific location markers were found, which is typical of fake news.")
            if markers['paragraph_length'] > 300:
                explanation.append("- The text is unusually long for an opening paragraph, which can be a red flag.")
        else:
            if markers['has_source']:
                explanation.append("- The text cites credible sources, which is typical of real news.")
            if markers['has_location']:
                explanation.append("- The text includes specific location markers, common in real news reporting.")
            if markers['has_numbers']:
                explanation.append("- The text includes specific numbers or statistics, which adds credibility.")
        
        return "\n".join(explanation)

def main():
    # Initialize explainer
    explainer = NewsExplainer()
    
    # Example articles
    articles = [
        """WASHINGTON (Reuters) - The U.S. Senate passed a landmark bill today that will reshape the country's energy policy. According to officials, the legislation received bipartisan support with a vote of 68-32.""",
        
        """BREAKING: You won't believe what scientists just discovered! Mind-control chips are being secretly installed in COVID vaccines. Share this before they take it down!"""
    ]
    
    # Analyze each article
    for i, article in enumerate(articles, 1):
        logging.info(f"\nAnalyzing Article {i}:")
        logging.info("-" * 50)
        logging.info(f"Text: {article[:100]}...")
        
        result = explainer.explain_prediction(article)
        
        logging.info(f"\nPrediction: {result['prediction']}")
        logging.info(f"Confidence: {result['confidence']:.1f}%")
        logging.info("\nCredibility Analysis:")
        for marker, value in result['credibility_markers'].items():
            logging.info(f"- {marker}: {value}")
        
        logging.info("\nExplanation:")
        logging.info(result['explanation'])

if __name__ == "__main__":
    main()
