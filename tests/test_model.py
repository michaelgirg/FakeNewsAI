import unittest
import torch
from src.model import NewsClassifier
from src.predict import NewsPredictor

class TestNewsClassifier(unittest.TestCase):
    def setUp(self):
        self.model = NewsClassifier()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_model_output_shape(self):
        batch_size = 16
        max_length = 256
        input_ids = torch.randint(0, 1000, (batch_size, max_length))
        attention_mask = torch.ones((batch_size, max_length))
        
        outputs = self.model(input_ids, attention_mask)
        self.assertEqual(outputs.shape, (batch_size, 2))
        
    def test_model_predicts_probabilities(self):
        batch_size = 1
        max_length = 256
        input_ids = torch.randint(0, 1000, (batch_size, max_length))
        attention_mask = torch.ones((batch_size, max_length))
        
        outputs = torch.nn.functional.softmax(self.model(input_ids, attention_mask), dim=1)
        self.assertTrue(torch.allclose(outputs.sum(), torch.tensor(1.0)))

class TestNewsPredictor(unittest.TestCase):
    def setUp(self):
        self.predictor = NewsPredictor()
    
    def test_real_news_prediction(self):
        text = """WASHINGTON (Reuters) - The Senate passed a landmark bill today that 
        will reshape the country's energy policy, according to officials."""
        result = self.predictor.predict_single(text)
        self.assertIn('prediction', result)
        self.assertIn('confidence', result)
        self.assertTrue(isinstance(result['confidence'], float))
    
    def test_fake_news_prediction(self):
        text = """BREAKING: You won't believe what scientists just discovered! 
        Mind-control chips in vaccines! Share before they delete this!"""
        result = self.predictor.predict_single(text)
        self.assertIn('prediction', result)
        self.assertIn('confidence', result)
        self.assertTrue(isinstance(result['confidence'], float))

if __name__ == '__main__':
    unittest.main()
