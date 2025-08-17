# FakeNewsAI

An advanced machine learning system powered by DistilBERT and PyTorch for detecting fake news with 93.6% accuracy. Built with modern deep learning techniques and explainable AI principles.

## 🌟 Features

- Real-time fake news detection with confidence scores
- Comprehensive pattern analysis of news articles
- Explainable AI predictions
- GPU acceleration support
- Detailed visualization of model performance

## 🔧 Technical Architecture

- **Model**: Fine-tuned DistilBERT with custom classification head
- **Training**: PyTorch with mixed-precision training
- **Data Processing**: Robust text preprocessing pipeline
- **Evaluation**: Multi-metric evaluation suite with visualizations

## 📊 Performance

- Accuracy: 93.6%
- F1 Score: 0.936
- Precision: 0.942
- Recall: 0.931

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/FakeNewsAI.git
cd FakeNewsAI

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Unix or MacOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Usage

```python
from src.predict import NewsPredictor

# Initialize predictor
predictor = NewsPredictor()

# Make prediction
article = """
WASHINGTON (Reuters) - The Senate passed a landmark bill today...
"""
result = predictor.predict_single(article)
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2f}%")
```

## 📁 Project Structure

```
fake-news-detector/
├── data/
│   └── processed/          # Processed dataset splits
├── src/
│   ├── model.py           # Model architecture
│   ├── train_visual.py    # Training pipeline
│   ├── predict.py         # Inference script
│   ├── evaluate.py        # Evaluation metrics
│   └── analyze_patterns.py # Pattern analysis
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks
├── requirements.txt       # Project dependencies
└── README.md
```

## 🔍 Model Evaluation

Run the evaluation script to get detailed metrics:

```bash
python src/evaluate.py
```

This will generate:
- Confusion matrix
- ROC curve
- Precision-Recall curve
- Detailed classification report

## 🧪 Running Tests

```bash
pytest tests/
```

## 📈 Pattern Analysis

Analyze patterns in news articles:

```bash
python src/analyze_patterns.py
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- HuggingFace for the DistilBERT model
- PyTorch team for the deep learning framework
