"""共享 ResNet18 空间特征的全局池化基线与逐步视觉注意力解码器。"""

from __future__ import annotations

import torch
from torch import nn

from captioning.data.captions import BOS, EOS


class ImageCaptioner(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 256, hidden_dim: int = 256,
                 dropout: float = 0.2, attention: bool = False):
        super().__init__()
        self.attention = attention
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.context_proj = nn.Linear(512, hidden_dim)
        self.hidden_init = nn.Linear(512, hidden_dim)
        self.gru = nn.GRU(embedding_dim + hidden_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, vocab_size)
        if attention:
            self.attn_encoder = nn.Linear(512, hidden_dim)
            self.attn_hidden = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.attn_score = nn.Linear(hidden_dim, 1, bias=False)

    def _initial_hidden(self, features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.hidden_init(features.mean(dim=1))).unsqueeze(0)

    def _attention_context(self, features: torch.Tensor, projected: torch.Tensor,
                           hidden: torch.Tensor) -> torch.Tensor:
        scores = self.attn_score(torch.tanh(projected + self.attn_hidden(hidden[-1]).unsqueeze(1)))
        weights = torch.softmax(scores.squeeze(-1), dim=1)
        attended = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        return self.context_proj(attended)

    def forward(self, features: torch.Tensor, input_tokens: torch.Tensor) -> torch.Tensor:
        """Teacher forcing；返回每个输入 token 之后的词表 logits。"""
        if features.ndim != 3 or features.shape[-1] != 512:
            raise ValueError(f"预期视觉特征形状为 [B, L, 512]，实际 {tuple(features.shape)}")
        hidden = self._initial_hidden(features)
        embedded = self.dropout(self.embedding(input_tokens))
        if not self.attention:
            context = self.context_proj(features.mean(dim=1))
            repeated = context.unsqueeze(1).expand(-1, input_tokens.shape[1], -1)
            output, _ = self.gru(torch.cat((embedded, repeated), dim=-1), hidden)
            return self.classifier(self.dropout(output))
        projected = self.attn_encoder(features)
        outputs = []
        for step in range(input_tokens.shape[1]):
            context = self._attention_context(features, projected, hidden)
            decoder_input = torch.cat((embedded[:, step], context), dim=-1).unsqueeze(1)
            output, hidden = self.gru(decoder_input, hidden)
            outputs.append(self.classifier(self.dropout(output)))
        return torch.cat(outputs, dim=1)

    @torch.inference_mode()
    def generate(self, features: torch.Tensor, max_tokens: int = 96,
                 no_repeat_ngram_size: int = 0) -> torch.Tensor:
        """贪心解码，返回不含 BOS 的 token 序列。"""
        hidden = self._initial_hidden(features)
        token = torch.full((len(features),), BOS, dtype=torch.long, device=features.device)
        ended = torch.zeros(len(features), dtype=torch.bool, device=features.device)
        projected = self.attn_encoder(features) if self.attention else None
        global_context = self.context_proj(features.mean(dim=1)) if not self.attention else None
        generated = []
        histories = [[] for _ in range(len(features))] if no_repeat_ngram_size >= 2 else None
        for _ in range(max_tokens):
            embedding = self.embedding(token)
            context = (self._attention_context(features, projected, hidden)
                       if self.attention else global_context)
            output, hidden = self.gru(torch.cat((embedding, context), dim=-1).unsqueeze(1), hidden)
            logits = self.classifier(output[:, 0])
            if histories is not None:
                order = no_repeat_ngram_size
                ended_flags = ended.tolist()
                for batch_index, history in enumerate(histories):
                    if ended_flags[batch_index] or len(history) < order - 1:
                        continue
                    prefix = tuple(history[-(order - 1):])
                    banned = {history[index + order - 1]
                              for index in range(len(history) - order + 1)
                              if tuple(history[index:index + order - 1]) == prefix}
                    if banned:
                        logits[batch_index, list(banned)] = -torch.inf
            token = logits.argmax(dim=-1)
            token = torch.where(ended, torch.full_like(token, EOS), token)
            generated.append(token)
            if histories is not None:
                for history, value in zip(histories, token.tolist()):
                    history.append(value)
            ended |= token.eq(EOS)
            if ended.all():
                break
        return torch.stack(generated, dim=1)
