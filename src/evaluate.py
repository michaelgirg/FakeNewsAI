import torch
import logging
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    roc_curve, 
    auc,
    precision_recall_curve
)
from transformers import DistilBertTokenizer
from torch.utils.data import DataLoader
from model import NewsClassifier, NewsDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

class ModelEvaluator:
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
        
    def evaluate_dataset(self, dataset_path, output_dir="evaluation_results"):
        """Perform comprehensive evaluation on a dataset."""
        # Create output directory
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Load dataset
        dataset = NewsDataset(dataset_path, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        # Collect predictions and probabilities
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label']
                
                outputs = self.model(input_ids, attention_mask)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of fake news
                all_labels.extend(labels.numpy())
        
        # Convert to numpy arrays
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        # Generate and save confusion matrix plot
        self._plot_confusion_matrix(all_labels, all_preds, output_dir)
        
        # Generate and save ROC curve
        self._plot_roc_curve(all_labels, all_probs, output_dir)
        
        # Generate and save Precision-Recall curve
        self._plot_precision_recall_curve(all_labels, all_probs, output_dir)
        
        # Generate and save prediction distribution plot
        self._plot_prediction_distribution(all_probs, all_labels, output_dir)
        
        # Generate classification report
        report = classification_report(all_labels, all_preds, 
                                    target_names=['0', '1'],
                                    output_dict=True)
        
        # Save metrics to file
        metrics_path = output_dir / "evaluation_metrics.txt"
        with open(metrics_path, 'w') as f:
            f.write("Classification Report:\n")
            f.write("-" * 50 + "\n")
            for label, name in [('0', 'Real'), ('1', 'Fake')]:
                f.write(f"\n{name} News:\n")
                f.write(f"Precision: {report[label]['precision']:.3f}\n")
                f.write(f"Recall: {report[label]['recall']:.3f}\n")
                f.write(f"F1-Score: {report[label]['f1-score']:.3f}\n")
            
            f.write(f"\nOverall Accuracy: {report['accuracy']:.3f}\n")
            f.write(f"Macro Avg F1: {report['macro avg']['f1-score']:.3f}\n")
            f.write(f"Weighted Avg F1: {report['weighted avg']['f1-score']:.3f}\n")
        
        logging.info(f"Evaluation results saved to {output_dir}")
        return report
    
    def _plot_confusion_matrix(self, y_true, y_pred, output_dir):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(output_dir / 'confusion_matrix.png')
        plt.close()
    
    def _plot_roc_curve(self, y_true, y_prob, output_dir):
        """Plot and save ROC curve."""
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / 'roc_curve.png')
        plt.close()
    
    def _plot_precision_recall_curve(self, y_true, y_prob, output_dir):
        """Plot and save Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='darkorange', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.tight_layout()
        plt.savefig(output_dir / 'precision_recall_curve.png')
        plt.close()
    
    def _plot_prediction_distribution(self, probabilities, labels, output_dir):
        """Plot and save prediction probability distribution."""
        plt.figure(figsize=(10, 8))
        
        # Plot distribution for real news
        real_probs = probabilities[labels == 0]
        if len(real_probs) > 0:
            plt.hist(real_probs, bins=50, alpha=0.5, label='Real News',
                    range=(0, 1), density=True)
        
        # Plot distribution for fake news
        fake_probs = probabilities[labels == 1]
        if len(fake_probs) > 0:
            plt.hist(fake_probs, bins=50, alpha=0.5, label='Fake News',
                    range=(0, 1), density=True)
        
        plt.xlabel('Probability of being Fake News')
        plt.ylabel('Density')
        plt.title('Distribution of Prediction Probabilities')
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / 'prediction_distribution.png')
        plt.close()

def main():
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate on test set
    logging.info("Evaluating model on test set...")
    results = evaluator.evaluate_dataset(
        "data/processed/test_clean_body.csv",
        "evaluation_results"
    )
    
    # Log summary results
    logging.info("\nEvaluation Results:")
    logging.info("-" * 50)
    logging.info(f"Overall Accuracy: {results['accuracy']:.3f}")
    logging.info(f"Macro Avg F1: {results['macro avg']['f1-score']:.3f}")
    logging.info(f"\nDetailed results saved in 'evaluation_results' directory")

if __name__ == "__main__":
    main()
