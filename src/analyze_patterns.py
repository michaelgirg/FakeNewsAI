import pandas as pd
import random
import logging
import re

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

def get_first_paragraph(text):
    """Extract the first paragraph of text."""
    paragraphs = text.split('\n')
    return paragraphs[0].strip()

def analyze_first_paragraphs(csv_path, num_samples=10):
    """Analyze patterns in the first paragraphs of articles."""
    df = pd.read_csv(csv_path)
    
    # Select random samples
    samples = df.sample(n=num_samples)
    
    # Analysis metrics
    real_stats = {
        'avg_length': 0,
        'has_location': 0,
        'has_source': 0,
        'starts_with_quote': 0,
        'has_numbers': 0
    }
    
    fake_stats = {
        'avg_length': 0,
        'has_location': 0,
        'has_source': 0,
        'starts_with_quote': 0,
        'has_numbers': 0
    }
    
    for _, row in samples.iterrows():
        first_para = get_first_paragraph(str(row['text']))
        stats = real_stats if row['label'] == 0 else fake_stats
        
        # Length
        stats['avg_length'] += len(first_para.split())
        
        # Location check (common city/country names)
        if re.search(r'\b(WASHINGTON|LONDON|PARIS|MOSCOW|BEIJING|TOKYO)\b', first_para):
            stats['has_location'] += 1
            
        # Source check
        if re.search(r'\b(Reuters|AP|AFP|according to|sources|officials)\b', first_para, re.IGNORECASE):
            stats['has_source'] += 1
            
        # Quote check
        if re.search(r'^["\']', first_para.strip()):
            stats['starts_with_quote'] += 1
            
        # Numbers check
        if re.search(r'\d+', first_para):
            stats['has_numbers'] += 1
    
    real_count = len(samples[samples['label'] == 0])
    fake_count = len(samples[samples['label'] == 1])
    
    if real_count > 0:
        real_stats['avg_length'] /= real_count
        logging.info("\nREAL NEWS STATS (from %d articles):", real_count)
        logging.info("Average first paragraph length: %.1f words", real_stats['avg_length'])
        logging.info("Articles with location marker: %.1f%%", (real_stats['has_location'] / real_count) * 100)
        logging.info("Articles with source citation: %.1f%%", (real_stats['has_source'] / real_count) * 100)
        logging.info("Articles starting with quote: %.1f%%", (real_stats['starts_with_quote'] / real_count) * 100)
        logging.info("Articles with numbers: %.1f%%", (real_stats['has_numbers'] / real_count) * 100)
    
    if fake_count > 0:
        fake_stats['avg_length'] /= fake_count
        logging.info("\nFAKE NEWS STATS (from %d articles):", fake_count)
        logging.info("Average first paragraph length: %.1f words", fake_stats['avg_length'])
        logging.info("Articles with location marker: %.1f%%", (fake_stats['has_location'] / fake_count) * 100)
        logging.info("Articles with source citation: %.1f%%", (fake_stats['has_source'] / fake_count) * 100)
        logging.info("Articles starting with quote: %.1f%%", (fake_stats['starts_with_quote'] / fake_count) * 100)
        logging.info("Articles with numbers: %.1f%%", (fake_stats['has_numbers'] / fake_count) * 100)

if __name__ == "__main__":
    logging.info("\nAnalyzing patterns in articles...")
    for split in ["train", "val", "test"]:
        logging.info(f"\n{'='*40} Analyzing {split} set {'='*40}")
        # Analyze a larger sample for better statistics
        analyze_first_paragraphs(f"data/processed/{split}_clean_body.csv", num_samples=200)
