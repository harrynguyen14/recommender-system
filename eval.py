# evaluate.py

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pathlib import Path

# Import kiến trúc mô hình từ file ccfcrec.py của bạn
from ccfcrec import CCFCRec

# --- 1. HÀM TÍNH TOÁN CÁC CHỈ SỐ ĐÁNH GIÁ ---
def calculate_metrics(predictions, ground_truth, k):
    """
    Tính toán Precision@k, Recall@k, và NDCG@k.
    predictions: list các item_idx đã được sắp xếp.
    ground_truth: set các item_idx mà người dùng thực sự thích.
    """
    top_k_preds = predictions[:k]
    
    # Tính Precision and Recall
    num_hit = len(set(top_k_preds) & ground_truth)
    precision = num_hit / k
    recall = num_hit / len(ground_truth) if len(ground_truth) > 0 else 0.0
    
    # Tính NDCG
    dcg = 0.0
    for i, item in enumerate(top_k_preds):
        if item in ground_truth:
            dcg += 1.0 / np.log2(i + 2)
            
    idcg = 0.0
    for i in range(min(len(ground_truth), k)):
        idcg += 1.0 / np.log2(i + 2)
        
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    return precision, recall, ndcg

# --- 2. HÀM CHẠY QUY TRÌNH ĐÁNH GIÁ ---
def run_evaluation(data_dir: Path, model_path: Path, config: dict):
    # --- Tải dữ liệu ---
    print("Loading preprocessed data...")
    df = pd.read_parquet(data_dir / 'preprocessed_reviews.parquet')
    user_map = pd.read_csv(data_dir / 'user_mapping.csv')
    item_map = pd.read_csv(data_dir / 'item_mapping.csv')
    num_users = len(user_map)
    num_items = len(item_map)
    
    # --- Vector hóa nội dung (giống như trong train.py) ---
    print("Vectorizing item content...")
    encoder_model = SentenceTransformer('all-MiniLM-L6-v2', device=config['device'])
    item_contents_df = df.drop_duplicates(subset=['item_idx']).sort_values('item_idx')
    content_embeddings = encoder_model.encode(
        item_contents_df['content_text'].fillna('').tolist(),
        show_progress_bar=True, batch_size=256
    )
    content_dim = content_embeddings.shape[1]
    
    # --- Chuẩn bị tập dữ liệu Test ---
    print("Preparing test set...")
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    split_point = int(len(df) * 0.85)
    test_df = df.iloc[split_point:]
    
    # Tạo một dictionary chứa các item mà mỗi user đã thích trong tập test
    test_user_ground_truth = test_df[test_df['rating'] >= 4.0].groupby('user_idx')['item_idx'].apply(set).to_dict()
    
    # --- Tải mô hình đã huấn luyện ---
    print(f"Loading trained model from {model_path}...")
    model = CCFCRec(
        num_users=num_users,
        num_items=num_items,
        item_content_dim=content_dim,
        embedding_dim=config['embedding_dim']
    ).to(config['device'])
    model.load_state_dict(torch.load(model_path, map_location=config['device']))
    model.eval() # Chuyển mô hình sang chế độ đánh giá

    # --- Bắt đầu quá trình đánh giá ---
    print("\nStarting evaluation...")
    all_precisions, all_recalls, all_ndcgs = [], [], []
    
    # Lấy tất cả các item và content embedding để dự đoán
    all_item_indices = torch.tensor(item_map['item_idx'].values, dtype=torch.long).to(config['device'])
    all_content_embeddings = torch.tensor(content_embeddings, dtype=torch.float32).to(config['device'])
    
    # Chỉ đánh giá trên những user có trong tập test
    test_users_to_evaluate = list(test_user_ground_truth.keys())
    
    with torch.no_grad():
        # Lấy embedding cho tất cả các item một lần để tiết kiệm thời gian
        # Chúng ta dùng content_encoder vì đây là thế mạnh của CCFCRec cho cả item cold và warm
        all_item_embeddings = model.content_encoder(all_content_embeddings)
        
        for user_idx in tqdm(test_users_to_evaluate, desc="Evaluating users"):
            ground_truth_items = test_user_ground_truth[user_idx]
            
            # Lấy embedding của người dùng hiện tại
            user_tensor = torch.tensor([user_idx], dtype=torch.long).to(config['device'])
            user_embedding = model.user_embedding(user_tensor)
            
            # Tính điểm cho tất cả các item đối với người dùng này
            scores = torch.matmul(user_embedding, all_item_embeddings.T).squeeze()
            
            # Lấy K item có điểm cao nhất
            _, top_indices = torch.topk(scores, k=config['top_k'])
            recommended_items = top_indices.cpu().numpy().tolist()
            
            # Tính toán các chỉ số
            precision, recall, ndcg = calculate_metrics(recommended_items, ground_truth_items, config['top_k'])
            all_precisions.append(precision)
            all_recalls.append(recall)
            all_ndcgs.append(ndcg)
            
    # --- In kết quả cuối cùng ---
    print("\n--- Evaluation Results ---")
    print(f"Precision@{config['top_k']}: {np.mean(all_precisions):.4f}")
    print(f"Recall@{config['top_k']}:    {np.mean(all_recalls):.4f}")
    print(f"NDCG@{config['top_k']}:      {np.mean(all_ndcgs):.4f}")
    print("--------------------------")

if __name__ == '__main__':
    # --- CẤU HÌNH ĐÁNH GIÁ ---
    config = {
        'embedding_dim': 128,
        'top_k': 20, # Đánh giá top 20 sản phẩm được đề xuất
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    # --- ĐƯỜNG DẪN ---
    data_directory = Path('C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/data_preprocessed')
    model_path = Path('C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/models/ccfcrec_best.pth')
    
    print(f"Using device: {config['device']}")
    run_evaluation(data_directory, model_path, config)
