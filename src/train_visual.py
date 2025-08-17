import torch
from tqdm.auto import tqdm
from pathlib import Path
from datetime import datetime
from transformers import DistilBertTokenizer
from torch.utils.data import DataLoader
from model import NewsClassifier, NewsDataset
from sklearn.metrics import accuracy_score, f1_score
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%H:%M:%S'
)

class EarlyStopping:
    def __init__(self, patience=3, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class Trainer:
    def __init__(self, dropout_rate=0.3, weight_decay=0.01):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = NewsClassifier(dropout_rate=dropout_rate).to(self.device)
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.best_val_f1 = 0
        self.best_val_loss = float('inf')
        self.save_dir = Path('checkpoints')
        self.save_dir.mkdir(exist_ok=True)
        self.weight_decay = weight_decay
        self.early_stopping = EarlyStopping(patience=3)
        
    def evaluate(self, dataloader, desc="Evaluating"):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        criterion = torch.nn.CrossEntropyLoss()
        
        with torch.no_grad():
            eval_pbar = tqdm(dataloader, desc=desc, colour='blue', leave=True)
            for batch in eval_pbar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        avg_loss = total_loss / len(dataloader)
        
        return {
            'loss': avg_loss,
            'accuracy': acc * 100,
            'f1_score': f1
        }
        
    def train(self):
        # Load data
        logging.info("Loading datasets...")
        train_dataset = NewsDataset("data/processed/train_clean_body.csv", self.tokenizer)
        val_dataset = NewsDataset("data/processed/val_clean_body.csv", self.tokenizer)
        test_dataset = NewsDataset("data/processed/test_clean_body.csv", self.tokenizer)
        
        # Verify dataset sizes and label distribution
        for name, dataset in [('Train', train_dataset), ('Val', val_dataset), ('Test', test_dataset)]:
            total = len(dataset)
            fake_count = sum(1 for i in range(total) if dataset[i]['label'] == 1)
            real_count = total - fake_count
            logging.info(f"{name} set label distribution:")
            logging.info(f"Real news: {real_count} ({real_count/total*100:.2f}%)")
            logging.info(f"Fake news: {fake_count} ({fake_count/total*100:.2f}%)")
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16)
        test_loader = DataLoader(test_dataset, batch_size=16)
        
        # Training setup
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=2e-5,
            weight_decay=self.weight_decay,
            eps=1e-8
        )
        criterion = torch.nn.CrossEntropyLoss()
        scaler = torch.cuda.amp.GradScaler()
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=2
        )
        
        logging.info(f"Starting training on {self.device}")
        logging.info(f"Training samples: {len(train_dataset):,}")
        logging.info(f"Validation samples: {len(val_dataset):,}")
        logging.info(f"Weight decay: {self.weight_decay}")
        print("="*50)
        
        for epoch in range(3):
            # Training phase
            self.model.train()
            train_pbar = tqdm(train_loader, 
                            desc=f'Epoch {epoch + 1}/3',
                            colour='green',
                            leave=True)
            
            running_loss = 0
            running_acc = 0
            running_f1 = 0
            
            for idx, batch in enumerate(train_pbar, 1):
                # Move data to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass with AMP
                with torch.cuda.amp.autocast():
                    outputs = self.model(input_ids, attention_mask)
                    loss = criterion(outputs, labels)
                
                # Backward pass
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()
                
                # Calculate metrics
                _, preds = torch.max(outputs, 1)
                acc = accuracy_score(labels.cpu(), preds.cpu())
                f1 = f1_score(labels.cpu(), preds.cpu(), average='macro')
                
                # Update running metrics
                running_loss += loss.item()
                running_acc += acc
                running_f1 += f1
                
                # Update progress bar
                train_pbar.set_postfix({
                    'loss': f'{running_loss/idx:.4f}',
                    'acc': f'{(running_acc/idx)*100:.2f}%',
                    'f1': f'{running_f1/idx:.4f}'
                })
            
            # Validation phase
            val_metrics = self.evaluate(val_loader, desc=f'Validation Epoch {epoch + 1}/3')
            logging.info(
                f"Epoch {epoch + 1}/3 Validation: "
                f"Loss: {val_metrics['loss']:.4f}, "
                f"Accuracy: {val_metrics['accuracy']:.2f}%, "
                f"F1: {val_metrics['f1_score']:.4f}"
            )
            
            # Update learning rate scheduler
            scheduler.step(val_metrics['loss'])
            
            # Early stopping check
            self.early_stopping(val_metrics['loss'])
            
            # Save best model based on validation loss
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.best_val_f1 = val_metrics['f1_score']
                model_path = self.save_dir / f'best_model_epoch{epoch+1}.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'val_f1': val_metrics['f1_score'],
                }, model_path)
                logging.info(f"Saved best model to {model_path} (val_loss: {val_metrics['loss']:.4f})")
            
            if self.early_stopping.should_stop:
                logging.info("Early stopping triggered!")
                break
        
        # Load best model for final evaluation
        best_model_path = sorted(self.save_dir.glob('best_model_*.pt'))[-1]
        checkpoint = torch.load(best_model_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Final test set evaluation
        logging.info("\nEvaluating on test set...")
        test_metrics = self.evaluate(test_loader, desc='Test Set Evaluation')
        logging.info(
            f"\nFinal Test Set Metrics:\n"
            f"Loss: {test_metrics['loss']:.4f}\n"
            f"Accuracy: {test_metrics['accuracy']:.2f}%\n"
            f"F1 Score: {test_metrics['f1_score']:.4f}"
        )

if __name__ == "__main__":
    trainer = Trainer()
    trainer.train()
