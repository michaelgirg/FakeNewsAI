import torch
from torch import nn
from transformers import DistilBertModel
from torch.utils.data import Dataset
import pandas as pd

class NewsDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_len=256):
        self.df = pd.read_csv(csv_path)
        # Remove source markers that might cause data leakage
        self.df['text'] = self.df['text'].apply(lambda x: self.remove_source_markers(str(x)))
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    @staticmethod
    def remove_source_markers(text):
        # Ultra-mega-aggressive preprocessing with structural randomization
        import re
        import nltk
        import random
        from nltk.tokenize import sent_tokenize, word_tokenize
        try:
            sent_tokenize("Test.")
        except LookupError:
            nltk.download('punkt')
            nltk.download('punkt_tab')
            nltk.download('averaged_perceptron_tagger')

        # Stage 1: Initial cleanup
        text = re.sub(r'\([^)]*\)', '', text)           # Content in parentheses
        text = re.sub(r'\[[^\]]*\]', '', text)          # Content in brackets
        text = re.sub(r'[\(\)\[\]\{\}]', '', text)      # Any remaining brackets
        text = re.sub(r'["\'"`""'']', '', text)         # ALL types of quotes
        text = re.sub(r'[!?.,;:&@#$%^*_+=~`<>]', ' ', text)  # ALL punctuation
        text = re.sub(r'-+', ' ', text)                 # Dashes to spaces
        text = re.sub(r'\\n|\\r|\\t', ' ', text)        # Newlines/tabs
        text = re.sub(r'https?://\S+', '', text)        # URLs
        
        # Stage 2: Structural Randomization
        sentences = sent_tokenize(text)
        processed_sentences = []
        
        for sent in sentences:
            # Random chance to reorder parts of sentence
            if random.random() < 0.3:
                words = sent.split()
                # Randomly shuffle adjectives and adverbs
                adjectives = [w for w in words if w.endswith(('ly', 'ive', 'ous', 'ful', 'ic', 'al', 'able', 'ible'))]
                other_words = [w for w in words if w not in adjectives]
                random.shuffle(adjectives)
                words = other_words + adjectives
                sent = ' '.join(words)
            
            # Randomly remove attribution phrases
            sent = re.sub(r'\b\w+\s+(?:said|says|reported|stated)\b.*?(?=\s*\w+|$)', '', sent, flags=re.I)
            sent = re.sub(r'\b(?:according to|reported by)\b.*?(?=\s*\w+|$)', '', sent, flags=re.I)
            
            # Randomly normalize source references
            if random.random() < 0.5:
                sent = re.sub(r'\b(?:reuters|ap|afp|bbc|cnn)\b', 'news source', sent, flags=re.I)
            else:
                sent = re.sub(r'\b(?:reuters|ap|afp|bbc|cnn)\b', '', sent, flags=re.I)
            
            processed_sentences.append(sent)
            
        text = ' '.join(processed_sentences)
        
        # Stage 3: Content Normalization
        # Remove or normalize location markers
        if random.random() < 0.5:
            text = re.sub(r'\b(?:washington|new york|london|moscow)\b', 'location', text, flags=re.I)
        else:
            text = re.sub(r'\b(?:washington|new york|london|moscow)\b', '', text, flags=re.I)
        
        # Stage 4: Entity and Term Normalization with Random Variation
        # Create sets of similar terms and randomly choose normalizations
        political_terms = {
            'official': ['president', 'senator', 'congressman', 'governor', 'minister', 'secretary'],
            'representative': ['spokesperson', 'official', 'representative'],
            'organization': ['administration', 'government', 'department', 'agency'],
            'group': ['republican', 'democrat', 'conservative', 'liberal', 'progressive'],
            'media': ['news', 'press', 'media', 'journalist', 'reporter', 'correspondent'],
            'institution': ['congress', 'senate', 'parliament', 'embassy', 'white house']
        }
        
        for normalized_term, terms in political_terms.items():
            if random.random() < 0.5:
                # Replace with normalized term
                pattern = r'\b(?:' + '|'.join(terms) + r')(?:s|ed|ing)?\b'
                text = re.sub(pattern, normalized_term, text, flags=re.I)
            else:
                # Remove completely
                pattern = r'\b(?:' + '|'.join(terms) + r')(?:s|ed|ing)?\b'
                text = re.sub(pattern, '', text, flags=re.I)
        
        # Stage 5: Advanced Structural Normalization
        # Split into sentences for processing
        sentences = sent_tokenize(text)
        normalized_sentences = []
        
        for sent in sentences:
            # Tokenize sentence
            words = word_tokenize(sent)
            
            # Remove or normalize temporal expressions
            words = [w for w in words if not re.match(r'\b(?:\d+|am|pm|gmt|est|pst)\b', w, re.I)]
            
            # Remove measurements and units
            words = [w for w in words if not re.match(r'\b\d+(?:\.\d+)?\s*(?:dollars?|usd|euro?s?|pound|gbp|yen|rupee|yuan|руб)\b', w, re.I)]
            
            # Replace dates with generic temporal markers
            date_patterns = [
                (r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b', 'time'),
                (r'\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', 'day'),
                (r'\b\d{4}\b', 'year'),
                (r'\b\d{1,2}(?:st|nd|rd|th)?\b', 'date')
            ]
            
            processed_words = []
            for word in words:
                normalized = word
                for pattern, replacement in date_patterns:
                    if re.match(pattern, word, re.I):
                        if random.random() < 0.5:  # 50% chance to keep temporal marker
                            normalized = replacement
                        else:
                            normalized = ''
                        break
                if normalized:
                    processed_words.append(normalized)
            
            # Randomly limit sentence length (between 10-20 words)
            if len(processed_words) > random.randint(10, 20):
                processed_words = processed_words[:random.randint(10, 20)]
            
            if processed_words:
                normalized_sentences.append(' '.join(processed_words))
        
        # Keep random number of sentences (1-3)
        if len(normalized_sentences) > random.randint(1, 3):
            normalized_sentences = normalized_sentences[:random.randint(1, 3)]
        
        text = ' '.join(normalized_sentences)
        
        # Final cleanup and normalization
        text = re.sub(r'\s+', ' ', text)                # Normalize spaces
        text = re.sub(r'\b\w\b', '', text)             # Remove single characters
        text = re.sub(r'^\W+|\W+$', '', text)          # Strip edge punctuation
        text = text.lower()                            # Convert to lowercase
        text = ' '.join(text.split())                  # Final space normalization
        
        return text.strip()
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['text'])
        label = row['label']
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

class NewsClassifier(nn.Module):
    def __init__(self, dropout_rate=0.5):  # Increased dropout
        super().__init__()
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # Freeze some BERT layers to prevent overfitting
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
        for i in range(3):  # Freeze first 3 layers
            for param in self.bert.transformer.layer[i].parameters():
                param.requires_grad = False
        
        # More aggressive dropout and smaller hidden sizes
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate + 0.1)  # Even more dropout here
        self.classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 256),  # Smaller hidden size
            nn.LayerNorm(256),  # Add normalization
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate + 0.1),
            nn.Linear(64, 2)
        )
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        x = self.dropout1(pooled)
        x = self.dropout2(x)
        logits = self.classifier(x)
        return logits
