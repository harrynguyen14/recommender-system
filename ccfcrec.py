# ccfcrec.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class CCFCRec(nn.Module):
    def __init__(self, num_users, num_items, item_content_dim,
                 embedding_dim=128, hidden_dims=[256, 128], dropout=0.2) -> None:
        super(CCFCRec, self).__init__()
        self.embedding_dim = embedding_dim
        
        self.content_encoder = self._build_mlp(
            item_content_dim, hidden_dims, embedding_dim, dropout
        )
        
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.cooc_encoder = self._build_mlp(
            embedding_dim, hidden_dims, embedding_dim, dropout
        )
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        
        self.cbce_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dims[0]),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dims[0], 1)
        )
        self.coce_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dims[0]),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dims[0], 1)
        )
        
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def _build_mlp(self, input_dim, hidden_dims, output_dim, dropout):
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, user_ids, item_ids, item_content_features,
                mode='train', negative_items=None):
        
        cbce = self.content_encoder(item_content_features)
        item_emb = self.item_embedding(item_ids)
        coce = self.cooc_encoder(item_emb)
        uce = self.user_embedding(user_ids)

        y_pred_cbce = self.cbce_predictor(torch.cat([uce, cbce], dim=1)).squeeze()
        y_pred_coce = self.coce_predictor(torch.cat([uce, coce], dim=1)).squeeze()

        if mode == 'inference':
            return (y_pred_cbce + y_pred_coce) / 2.0

        cbce_norm = F.normalize(cbce, p=2, dim=1)
        coce_norm = F.normalize(coce, p=2, dim=1)
        pos_sim = torch.sum(cbce_norm * coce_norm, dim=1) / self.temperature

        if negative_items is not None:
            # === BẮT ĐẦU SỬA LỖI RUNTIMEERROR ===
            neg_item_emb = self.item_embedding(negative_items) # Shape: [Batch, Num_Neg, Emb_Dim]
            
            batch_size, num_neg, emb_dim = neg_item_emb.shape
            
            # 1. Làm phẳng tensor từ 3D -> 2D để tương thích với BatchNorm1d
            neg_item_emb_flat = neg_item_emb.view(-1, emb_dim)
            
            # 2. Đưa tensor 2D đã làm phẳng vào encoder
            neg_coce_flat = self.cooc_encoder(neg_item_emb_flat)
            
            # 3. Định hình lại kết quả về 3D để tính toán tiếp
            neg_coce = neg_coce_flat.view(batch_size, num_neg, self.embedding_dim)
            # === KẾT THÚC SỬA LỖI ===
            
            neg_coce_norm = F.normalize(neg_coce, p=2, dim=2)
            cbce_expanded = cbce_norm.unsqueeze(1)
            neg_sim = torch.sum(cbce_expanded * neg_coce_norm, dim=2) / self.temperature
            
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
            contrastive_loss = F.cross_entropy(logits, labels)
        else:
            contrastive_loss = torch.tensor(0.0, device=cbce.device)

        return {
            'pred_cbce': y_pred_cbce,
            'pred_coce': y_pred_coce,
            'contrastive_loss': contrastive_loss
        }
