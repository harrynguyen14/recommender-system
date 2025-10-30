import json
import pandas as pd
from pathlib import Path

def auto_read_jsonl(filepath: str) -> pd.DataFrame:
    """
    Hàm đọc file .jsonl một cách an toàn, bỏ qua các dòng trống.
    """
    data = []
    print(f"Reading data from {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    print("Data loaded successfully.")
    return pd.DataFrame(data)

def data_preprocessing(review_path: str, meta_path: str, output_dir: str) -> None:
    """
    Thực hiện toàn bộ quy trình tiền xử lý dữ liệu cho Amazon Reviews 2023.
    """
    df_review = auto_read_jsonl(review_path)
    df_meta = auto_read_jsonl(meta_path)

    print("\nCreating user and item mappings...")
    # Thống nhất sử dụng parent_asin làm định danh sản phẩm chính
    user_ids = df_review['user_id'].unique()
    item_ids = df_review['parent_asin'].unique()

    user2idx = {user_id: i for i, user_id in enumerate(user_ids)}
    item2idx = {item_id: i for i, item_id in enumerate(item_ids)}

    # Tạo cột chỉ số cho user và item (dựa trên parent_asin)
    df_review['user_idx'] = df_review['user_id'].map(user2idx)
    df_review['item_idx'] = df_review['parent_asin'].map(item2idx)
    print(f"Created mappings for {len(user_ids):,} users and {len(item_ids):,} items.")

    print("\nMerging review and metadata dataframes...")
    
    # === SỬA LỖI 1: Chọn cột một cách linh hoạt và đúng đắn ===
    desired_meta_cols = ['parent_asin', 'title', 'description', 'features', 'categories']
    
    # Chỉ giữ lại các cột thực sự tồn tại trong df_meta để tránh KeyError
    meta_columns_to_keep = [col for col in desired_meta_cols if col in df_meta.columns]
    print(f"Columns found and kept from metadata: {meta_columns_to_keep}")
    
    if 'parent_asin' not in meta_columns_to_keep:
        raise ValueError("Lỗi: File metadata không chứa cột 'parent_asin' để kết hợp. Vui lòng kiểm tra lại file.")
        
    df_meta_subset = df_meta[meta_columns_to_keep]

    # === SỬA LỖI 2: Sử dụng 'parent_asin' làm khóa để kết hợp ===
    df_merged = pd.merge(df_review, df_meta_subset, on='parent_asin', how='left')
    print("Merge completed.")

    print("\nGenerating content text for embedding...")
    
    def extract_text_features(row) -> str:
        texts = []
        # 'title_x' từ review, 'title_y' từ meta. Ưu tiên meta title.
        title = row.get('title_y') or row.get('title_x')
        if pd.notna(title): texts.append(str(title))
            
        description = row.get('description')
        if isinstance(description, list): texts.append(' '.join(description))
            
        features = row.get('features')
        if isinstance(features, list): texts.append(' '.join(features))

        categories = row.get('categories')
        if isinstance(categories, list):
            flat_categories = [item for sublist in categories for item in sublist]
            texts.append(' '.join(map(str, flat_categories)))
            
        return ' '.join(texts).strip().replace('\n', ' ')

    df_merged['content_text'] = df_merged.apply(extract_text_features, axis=1)
    print("Content text generated.")

    print("\nSaving preprocessed data and mappings...")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    final_columns = ['user_idx', 'item_idx', 'rating', 'timestamp', 'content_text', 'user_id', 'parent_asin']
    
    df_final = df_merged.dropna(subset=['item_idx'])[final_columns].copy()
    df_final['item_idx'] = df_final['item_idx'].astype(int)

    df_final.to_parquet(output_path / 'preprocessed_reviews.parquet', index=False)
    pd.DataFrame(user2idx.items(), columns=['user_id', 'user_idx']).to_csv(output_path / 'user_mapping.csv', index=False)
    pd.DataFrame(item2idx.items(), columns=['parent_asin', 'item_idx']).to_csv(output_path / 'item_mapping.csv', index=False)

    print(f"\n✅ Preprocessing complete! Files saved in '{output_path}'")
    print(f"  - {output_path / 'preprocessed_reviews.parquet'}")
    print(f"  - {output_path / 'user_mapping.csv'}")
    print(f"  - {output_path / 'item_mapping.csv'}")


if __name__ == '__main__':
    review_file = 'C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/data_extracted/All_Beauty.jsonl'
    meta_file = 'C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/data_extracted/meta_All_Beauty.jsonl'
    output_directory = 'C:/Users/Mivenz/Documents/EcommerMarketplace/RecommenderSystem/data_preprocessed'
    
    data_preprocessing(review_file, meta_file, output_directory)
