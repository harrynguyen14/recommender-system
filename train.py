# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pathlib import Path

# Import kiến trúc mô hình từ file ccfcrec.py
from ccfcrec import CCFCRec

# --- TẠO DATASET CHO PYTORCH ---
class AmazonRecSysDataset(Dataset):
    def __init__(self, dataframe, all_item_indices, content_embeddings, num_neg_samples=4):
        self.df = dataframe
        self.all_items = all_item_indices
        self.content_embeddings = content_embeddings
        self.num_neg_samples = num_neg_samples
        self.user_item_set = set(zip(self.df['user_idx'], self.df['item_idx']))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        user_idx = row['user_idx']
        item_idx = row['item_idx']
        label = 1.0 if row['rating'] >= 4.0 else 0.0

        item_content = self.content_embeddings[item_idx]

        neg_items = []
        while len(neg_items) < self.num_neg_samples:
            neg_candidate = np.random.choice(self.all_items)
            if (user_idx, neg_candidate) not in self.user_item_set:
                neg_items.append(neg_candidate)

        return {
            'user_idx': torch.tensor(user_idx, dtype=torch.long),
            'item_idx': torch.tensor(item_idx, dtype=torch.long),
            'item_content': torch.tensor(item_content, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.float32),
            'negative_items': torch.tensor(neg_items, dtype=torch.long),
        }

# --- HÀM HUẤN LUYỆN VÀ KIỂM ĐỊNH ---
def run_training_pipeline(data_dir: Path, model_save_path: Path, config: dict):
    print("Loading preprocessed data...")
    df = pd.read_parquet(data_dir / 'preprocessed_reviews.parquet')
    user_map = pd.read_csv(data_dir / 'user_mapping.csv')
    item_map = pd.read_csv(data_dir / 'item_mapping.csv')

    num_users = len(user_map)
    num_items = len(item_map)

    print("Vectorizing item content...")
    encoder_model = SentenceTransformer('all-MiniLM-L6-v2', device=config['device'])
    item_contents = df.drop_duplicates(subset=['item_idx']).sort_values('item_idx')
    content_embeddings = encoder_model.encode(
        item_contents['content_text'].fillna('').tolist(),
        show_progress_bar=True,
        batch_size=128
    )
    content_dim = content_embeddings.shape[1]
    print(f"Content vectorized. Embedding dimension: {content_dim}")

    print("Splitting data into training and validation sets...")
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    split_point = int(len(df) * 0.85)
    train_df = df.iloc[:split_point]
    val_df = df.iloc[split_point:]

    print(f"Training set size: {len(train_df):,}, Validation set size: {len(val_df):,}")

    all_item_indices = item_map['item_idx'].values
    train_dataset = AmazonRecSysDataset(train_df, all_item_indices, content_embeddings, config['num_neg_samples'])
    val_dataset = AmazonRecSysDataset(val_df, all_item_indices, content_embeddings, config['num_neg_samples'])

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2, pin_memory=True)

    model = CCFCRec(
        num_users=num_users,
        num_items=num_items,
        item_content_dim=content_dim,
        embedding_dim=config['embedding_dim']
    ).to(config['device'])
    
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    bce_loss_fn = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')
    for epoch in range(config['num_epochs']):
        model.train()
        total_train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']} [Train]")

        for batch in pbar:
            optimizer.zero_grad()
            # Đã đổi tên các tham số để khớp với model
            outputs = model(
                user_ids=batch['user_idx'].to(config['device']),
                item_ids=batch['item_idx'].to(config['device']),
                item_content_features=batch['item_content'].to(config['device']),
                negative_items=batch['negative_items'].to(config['device'])
            )
            
            loss_pred = (bce_loss_fn(outputs['pred_cbce'], batch['label'].to(config['device'])) + 
                         bce_loss_fn(outputs['pred_coce'], batch['label'].to(config['device']))) / 2
            loss_contrastive = outputs['contrastive_loss']
            
            total_loss = config['lambda_pred'] * loss_pred + config['lambda_contrast'] * loss_contrastive
            total_loss.backward()
            optimizer.step()
            
            total_train_loss += total_loss.item()
            pbar.set_postfix({'loss': f"{total_loss.item():.4f}"})

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']} [Val]"):
                outputs = model(
                    user_ids=batch['user_idx'].to(config['device']),
                    item_ids=batch['item_idx'].to(config['device']),
                    item_content_features=batch['item_content'].to(config['device']),
                    negative_items=batch['negative_items'].to(config['device'])
                )
                loss_pred = (bce_loss_fn(outputs['pred_cbce'], batch['label'].to(config['device'])) + 
                             bce_loss_fn(outputs['pred_coce'], batch['label'].to(config['device']))) / 2
                loss_contrastive = outputs['contrastive_loss']
                total_loss = config['lambda_pred'] * loss_pred + config['lambda_contrast'] * loss_contrastive
                total_val_loss += total_loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"✓ Best model saved to {model_save_path} with Val Loss: {best_val_loss:.4f}")

    print("\n✅ Training complete!")


if __name__ == '__main__':
    config = {
        'batch_size': 2048,
        'learning_rate': 0.001,
        'embedding_dim': 128,
        'num_epochs': 20,
        'num_neg_samples': 4,
        'lambda_pred': 1.0,
        'lambda_contrast': 0.1,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    data_directory = Path('C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/data_preprocessed')
    model_save_file = Path('C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/models/ccfcrec_best.pth')
    
    model_save_file.parent.mkdir(exist_ok=True)
    
    print(f"Using device: {config['device']}")
    run_training_pipeline(data_directory, model_save_file, config)
