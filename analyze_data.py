import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
from data_extracted import auto_read

# Thiết lập style cho biểu đồ
sns.set_style("whitegrid")

def analyze_amazon_reviews(review_path: str, meta_path: str) -> None:
    """
    Thực hiện phân tích khám phá toàn diện trên bộ dữ liệu Amazon Reviews.
    Phiên bản này đã được cập nhật để tương thích với Amazon Reviews 2023.
    """
    try:
        print(f"Reading data from {review_path}...")
        df_review = auto_read(review_path)
        print("Data loaded successfully.")
        
        print(f"Reading data from {meta_path}...")
        df_meta = auto_read(meta_path)
        print("Data loaded successfully.")

    except FileNotFoundError as e:
        print(f"Lỗi: Không tìm thấy file. Vui lòng kiểm tra lại đường dẫn: {e}")
        return

    print("\n--- Phân Tích Dữ Liệu Review ---")
    print(f"Số lượng reviews: {df_review.shape[0]:,}")
    print(f"Số lượng cột: {df_review.shape[1]}")
    print(f"Các cột có trong dữ liệu review: {list(df_review.columns)}")
    print("\nCấu trúc dữ liệu review (5 dòng đầu):")
    print(df_review.head())

    if 'timestamp' in df_review.columns:
        df_review['reviewTime'] = pd.to_datetime(df_review['timestamp'], unit='ms', errors='coerce')
        print("\nĐã chuyển đổi cột 'timestamp' sang định dạng datetime.")
    else:
        print("\nCảnh báo: Không tìm thấy cột 'timestamp'. Các phân tích theo thời gian sẽ bị bỏ qua.")

    unique_users = df_review['user_id'].nunique() if 'user_id' in df_review.columns else 0
    unique_items_in_reviews = df_review['asin'].nunique() if 'asin' in df_review.columns else 0
    
    print(f"\nSố lượng người dùng duy nhất: {unique_users:,}")
    print(f"Số lượng sản phẩm duy nhất có review: {unique_items_in_reviews:,}")
    
    if unique_users > 0 and unique_items_in_reviews > 0:
        sparsity = 1.0 - (len(df_review) / (unique_users * unique_items_in_reviews))
        print(f"Độ thưa của ma trận User-Item: {sparsity:.2%}")
    else:
        print("Không thể tính độ thưa do không có đủ thông tin về người dùng hoặc sản phẩm.")

    if 'overall' in df_review.columns:
        plt.figure(figsize=(10, 6))
        ax = sns.countplot(x='overall', data=df_review, palette='viridis')
        ax.set_title('Phân Bổ Điểm Đánh Giá (Rating)', fontsize=16)
        ax.set_xlabel('Điểm Đánh Giá', fontsize=12)
        ax.set_ylabel('Số Lượng Review', fontsize=12)
        plt.show()

    if 'reviewTime' in df_review.columns and pd.api.types.is_datetime64_any_dtype(df_review['reviewTime']):
        reviews_per_year = df_review['reviewTime'].dt.year.value_counts().sort_index()
        if not reviews_per_year.empty:
            plt.figure(figsize=(12, 6))
            reviews_per_year.plot(kind='bar', color=sns.color_palette('mako', len(reviews_per_year)))
            plt.title('Số Lượng Review Theo Năm', fontsize=16)
            plt.xlabel('Năm', fontsize=12)
            plt.ylabel('Số Lượng Review', fontsize=12)
            plt.xticks(rotation=45)
            plt.show()

    if 'user_id' in df_review.columns:
        reviews_per_user = df_review.groupby('user_id').size()
        print("\nThống kê số review trên mỗi người dùng:")
        print(reviews_per_user.describe())

    print("\n--- Phân Tích Dữ Liệu Metadata ---")
    print(f"Số lượng sản phẩm trong metadata: {df_meta.shape[0]:,}")
    print("\nCấu trúc dữ liệu meta (5 dòng đầu):")
    print(df_meta.head())
    
    if 'category' in df_meta.columns:
        df_meta['main_category'] = df_meta['category'].apply(lambda x: x[0] if isinstance(x, list) and x else 'Unknown')
        top_categories = df_meta['main_category'].value_counts().nlargest(15)

        plt.figure(figsize=(12, 8))
        sns.barplot(y=top_categories.index, x=top_categories.values, palette='crest')
        plt.title('15 Danh Mục Sản Phẩm Phổ Biến Nhất', fontsize=16)
        plt.xlabel('Số Lượng Sản Phẩm', fontsize=12)
        plt.ylabel('Danh Mục', fontsize=12)
        plt.show()

if __name__ == '__main__':
    base_dir = Path(__file__).parent
    extracted_dir = base_dir / 'data_extracted'
    
    review_path = extracted_dir / 'All_Beauty.jsonl'
    meta_path = extracted_dir / 'meta_All_Beauty.jsonl'
    
    analyze_amazon_reviews(str(review_path), str(meta_path))
