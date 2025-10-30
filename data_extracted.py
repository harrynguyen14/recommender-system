import gzip
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def read_jsonl_gz(filepath: str) -> pd.DataFrame:
    """
    Đọc file .jsonl.gz và chuyển thành pandas DataFrame.
    """
    data = []
    print(f"Reading data from {filepath}...")
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    print("Data loaded successfully.")
    return pd.DataFrame(data)


def read_jsonl(filepath: str) -> pd.DataFrame:
    """
    Đọc file .jsonl (không nén) và chuyển thành pandas DataFrame.
    """
    data = []
    print(f"Reading data from {filepath}...")
    with open(filepath, 'rt', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    print("Data loaded successfully.")
    return pd.DataFrame(data)


def decompress_gzip_to_folder(gz_path: Path, output_dir: Path) -> Path:
    """
    Giải nén một file .gz sang thư mục đích, trả về đường dẫn file đã giải nén (.jsonl).
    Bỏ qua nếu file đích đã tồn tại.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / gz_path.name.replace('.gz', '')

    if output_file.exists():
        print(f"Đã tồn tại file đã giải nén: {output_file}")
        return output_file

    print(f"Giải nén {gz_path} -> {output_file}")
    with gzip.open(gz_path, 'rt', encoding='utf-8') as src, open(output_file, 'wt', encoding='utf-8') as dst:
        for line in src:
            dst.write(line)
    print("Giải nén hoàn tất.")
    return output_file


def auto_read(path: str) -> pd.DataFrame:
    """
    Đọc tự động dựa trên phần mở rộng: .gz -> read_jsonl_gz, ngược lại -> read_jsonl
    """
    p = Path(path)
    if p.suffix == '.gz':
        return read_jsonl_gz(str(p))
    return read_jsonl(str(p))


if __name__ == '__main__':
    base_dir = Path(__file__).parent
    data_dir = base_dir / 'data'
    extracted_dir = base_dir / 'data_extracted'
    
    candidates = [
        data_dir / 'All_Beauty.jsonl.gz',
        data_dir / 'meta_All_Beauty.jsonl.gz',
    ]
    for gz in candidates:
        if gz.exists():
            decompress_gzip_to_folder(gz, extracted_dir)
        else:
            print(f"Bỏ qua, không tìm thấy: {gz}")

