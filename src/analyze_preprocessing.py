import pandas as pd
import random
from model import NewsDataset
from transformers import DistilBertTokenizer
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

def analyze_samples(csv_path, num_samples=5):
    """Analyze sample articles before and after preprocessing."""
    # Load raw data
    df = pd.read_csv(csv_path)
    
    # Initialize tokenizer (needed for NewsDataset)
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Create NewsDataset which applies our preprocessing
    dataset = NewsDataset(csv_path, tokenizer)
    
    # Select random samples
    indices = random.sample(range(len(df)), num_samples)
    
    for idx in indices:
        label = "FAKE" if df.iloc[idx]['label'] == 1 else "REAL"
        logging.info(f"\n{'='*80}\nArticle {idx} ({label}):")
        
        # Original text
        logging.info("\nORIGINAL TEXT:")
        logging.info(df.iloc[idx]['text'][:1000] + "...")
        
        # Preprocessed text (get raw text before tokenization)
        preprocessed = dataset.remove_source_markers(df.iloc[idx]['text'])
        logging.info("\nPREPROCESSED TEXT:")
        logging.info(preprocessed[:1000] + "...")
        
        # Basic statistics
        orig_len = len(df.iloc[idx]['text'].split())
        prep_len = len(preprocessed.split())
        logging.info(f"\nSTATS:")
        logging.info(f"Original word count: {orig_len}")
        logging.info(f"Preprocessed word count: {prep_len}")
        logging.info(f"Words removed: {orig_len - prep_len} ({(orig_len - prep_len)/orig_len*100:.1f}%)")

if __name__ == "__main__":
    # Analyze samples from each dataset
    for split in ["train", "val", "test"]:
        logging.info(f"\n\n{'='*40} Analyzing {split} set {'='*40}")
        analyze_samples(f"data/processed/{split}_clean_body.csv", num_samples=3)
