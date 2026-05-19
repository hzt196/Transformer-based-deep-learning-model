import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]

class FullBodyRespirationTransformer(nn.Module):
    def __init__(self, input_dim=15, d_model=256, nhead=8,
                num_layers=6, seq_length=200):
        super().__init__()

        # Input embedding layer
        self.input_embed = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layer_norm = nn.LayerNorm(d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model*4,  # Increased feedforward network for better expressiveness
            dropout=0.2,               # Increased dropout to prevent overfitting
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # Global feature extraction layer - uses self-attention to integrate full sequence information
        self.global_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=0.1,
            batch_first=True
        )

        # Sequence information aggregation - no longer uses only the last timestep
        self.sequence_pooling = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),    # Average pooling
            nn.Flatten(1)               # Flatten
        )

        # More complex output layer with residual connections
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d_model, d_model//2),
            nn.LayerNorm(d_model//2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model//2, input_dim)
        )

        # Separate prediction head for new feature
        self.new_feature_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, x):
        # Input shape: (batch, seq, features)
        batch_size = x.size(0)

        # Feature embedding and positional encoding
        x = self.input_embed(x)     # [batch, seq, d_model]
        x = self.pos_encoder(x)
        x = self.layer_norm(x)

        # Transformer encoder layer
        encoded = self.transformer(x)  # [batch, seq, d_model]

        # Use self-attention to further fuse sequence information
        # Create query vector - using learnable parameters
        query = torch.mean(encoded, dim=1, keepdim=True)  # [batch, 1, d_model]

        # Apply multi-head attention to query the entire sequence
        attn_output, _ = self.global_attention(query, encoded, encoded)  # [batch, 1, d_model]

        # Fuse global and local information
        sequence_repr = encoded.transpose(1, 2)  # [batch, d_model, seq]
        pooled_repr = self.sequence_pooling(sequence_repr)  # [batch, d_model]

        # Combine attention output and pooling output
        combined_repr = pooled_repr + attn_output.squeeze(1)  # [batch, d_model]

        # Base prediction
        base_output = self.output_layer(combined_repr)

        # Specialized prediction for new feature
        new_feature_output = self.new_feature_head(combined_repr)

        # Combine outputs
        # Replace the corresponding position in base output with new feature prediction
        final_output = base_output
        final_output[:, -1] = new_feature_output.squeeze(-1) # Replace last feature

        return final_output
