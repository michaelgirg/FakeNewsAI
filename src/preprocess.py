import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import logging
from bs4 import BeautifulSoup
from langdetect import detect

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

class DataProcessor:
    def __init__(self):
        self.processed_dir = Path('data/processed')
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def clean_text(self, text):
        """Remove HTML tags and clean text"""
        soup = BeautifulSoup(text, "html.parser")
        clean_text = soup.get_text()
        clean_text = clean_text.replace('\n', ' ').strip()
        return clean_text
    
    def is_english(self, text):
        """Check if text is in English"""
        try:
            return detect(text) == 'en'
        except:
            return False
    
    def process_data(self, true_path, fake_path, subset_size=0.1):
        logging.info("Loading datasets...")
        true_df = pd.read_csv(true_path, on_bad_lines='skip')
        fake_df = pd.read_csv(fake_path, on_bad_lines='skip')
        
        logging.info(f"True articles: {len(true_df)}")
        logging.info(f"Fake articles: {len(fake_df)}")
        
        # Add labels
        true_df['label'] = 0
        fake_df['label'] = 1
        
        # Combine datasets
        df = pd.concat([true_df, fake_df], ignore_index=True)
        
        # Clean text
        logging.info("Cleaning text...")
        df['text'] = df['text'].apply(self.clean_text)
        
        # Filter criteria
        logging.info("Applying filters...")
        df = df[
            (df['text'].str.len() >= 30) & 
            (df['text'].str.len() <= 4096) &
            (df['text'].apply(self.is_english))
        ]
        
        # Create subset
        if subset_size < 1.0:
            logging.info(f"Creating {subset_size*100}% subset...")
            df = df.sample(frac=subset_size, random_state=42)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['text'])
        
        # Split data
        logging.info("Splitting data...")
        train_df, temp_df = train_test_split(
            df, test_size=0.2, stratify=df['label'], random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42
        )
        
        # Save splits
        logging.info("Saving processed datasets...")
        train_df.to_csv(self.processed_dir / 'train_clean_body.csv', index=False)
        val_df.to_csv(self.processed_dir / 'val_clean_body.csv', index=False)
        test_df.to_csv(self.processed_dir / 'test_clean_body.csv', index=False)
        
        logging.info(f"Final dataset sizes:")
        logging.info(f"Train: {len(train_df)}")
        logging.info(f"Validation: {len(val_df)}")
        logging.info(f"Test: {len(test_df)}")
        
        return train_df, val_df, test_df

if __name__ == "__main__":
    processor = DataProcessor()
    processor.process_data('archive/True.csv', 'archive/Fake.csv', subset_size=0.1)
