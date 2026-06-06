"""
model.py
─────────────────────────────────────────────────────────────────────────────
Character-level LSTM Language Model.

Architecture
  Embedding  : vocab_size  -> embed_dim=128
  LSTM       : 3 stacked layers, hidden_dim=256, dropout=0.3
  Linear     : 256         -> vocab_size   (logit per character)

Forward pass returns raw logits of shape (batch, seq_len, vocab_size).
Cross-entropy loss is computed externally, ignoring the PAD index (0).
"""

import torch
import torch.nn as nn


class CharLSTM(nn.Module):
    """
    Stacked LSTM Language Model for character-level script generation.

    Parameters
    ----------
    vocab_size  : int   total vocabulary size (chars + special tokens)
    embed_dim   : int   character embedding dimension      (default 128)
    hidden_dim  : int   LSTM hidden state dimension        (default 256)
    num_layers  : int   number of stacked LSTM layers      (default 3)
    dropout     : float dropout probability between layers (default 0.3)
    pad_idx     : int   padding token index (excluded from embedding gradient)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim:  int   = 128,
        hidden_dim: int   = 256,
        num_layers: int   = 3,
        dropout:    float = 0.3,
        pad_idx:    int   = 0,
    ) -> None:
        super().__init__()

        self.vocab_size  = vocab_size
        self.embed_dim   = embed_dim
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers
        self.pad_idx     = pad_idx

        # ── Embedding ─────────────────────────────────────────────────────
        # padding_idx=pad_idx ensures the PAD embedding stays at zero and
        # receives no gradient update.
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx,
        )

        # ── LSTM backbone ─────────────────────────────────────────────────
        # dropout only applied between layers (not after the last layer)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        # ── Output dropout ────────────────────────────────────────────────
        self.drop_out = nn.Dropout(p=dropout)

        # ── Projection to vocabulary ──────────────────────────────────────
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # ── Weight tying ──────────────────────────────────────────────────
        # Tie embedding weights to FC output weights (reduces parameters,
        # improves language model perplexity, standard in LM literature).
        if self.embed_dim == self.hidden_dim:
            self.fc.weight = self.embedding.weight
        else:
            # Cannot tie weights directly if embedding and hidden dimensions differ.
            pass

        # ── Initialise ────────────────────────────────────────────────────
        self._init_weights()

    # ── forward ───────────────────────────────────────────────────────────
    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple | None = None,
    ) -> tuple[torch.Tensor, tuple]:
        """
        Parameters
        ----------
        x      : (batch, seq_len)  integer token indices
        hidden : (h_0, c_0) or None   carry-over hidden state for generation

        Returns
        -------
        logits : (batch, seq_len, vocab_size)
        hidden : updated (h_n, c_n)
        """
        emb  = self.embedding(x)                           # (B, T, E)
        out, hidden = self.lstm(emb, hidden)               # (B, T, H)
        out  = self.drop_out(out)
        logits = self.fc(out)                              # (B, T, V)
        return logits, hidden

    # ── hidden state init ─────────────────────────────────────────────────
    def init_hidden(self, batch_size: int, device: torch.device):
        """Return zeroed (h_0, c_0) suitable for this model."""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return h, c

    # ── generation ────────────────────────────────────────────────────────
    @torch.no_grad()
    def generate(
        self,
        seed_indices: list[int],
        max_new_tokens: int,
        temperature: float,
        device: torch.device,
        eos_idx: int = 2,
    ) -> list[int]:
        """
        Autoregressive character generation with temperature scaling.

        Temperature scaling:
          scaled_logits = logits / temperature
          probs = softmax(scaled_logits)
          next_token = multinomial(probs, 1)   <- weighted distribution sampling

        Parameters
        ----------
        seed_indices  : list of seed token indices (the prompt)
        max_new_tokens: maximum characters to generate
        temperature   : float in (0, 1]  (0.3=focused, 0.7=balanced, 1.0=creative)
        device        : torch device
        eos_idx       : EOS token index (stops generation if sampled)

        Returns
        -------
        generated : list of integer token indices
        """
        self.eval()

        # Encode seed
        x = torch.tensor([seed_indices], dtype=torch.long, device=device)  # (1, seed_len)

        # Warm up hidden state with seed
        hidden   = self.init_hidden(1, device)
        _, hidden = self.forward(x, hidden)

        # Start generating from last seed character
        current = torch.tensor([[seed_indices[-1]]], dtype=torch.long, device=device)

        generated = list(seed_indices)

        for _ in range(max_new_tokens):
            logits, hidden = self.forward(current, hidden)   # (1, 1, V)
            logits = logits[:, -1, :]                        # (1, V)

            # Temperature scaling
            scaled = logits / max(temperature, 1e-8)

            # Softmax -> probability distribution
            probs = torch.softmax(scaled, dim=-1)             # (1, V)

            # Weighted distribution sampling (multinomial)
            next_tok = torch.multinomial(probs, num_samples=1)  # (1, 1)

            tok_id = next_tok.item()
            if tok_id == eos_idx:
                break

            generated.append(tok_id)
            current = next_tok

        return generated

    # ── weight init ───────────────────────────────────────────────────────
    def _init_weights(self) -> None:
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        if self.pad_idx is not None:
            self.embedding.weight.data[self.pad_idx].fill_(0)

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)   # forget gate bias = 1

        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    # ── convenience ───────────────────────────────────────────────────────
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"CharLSTM("
            f"vocab={self.vocab_size}, embed={self.embed_dim}, "
            f"hidden={self.hidden_dim}, layers={self.num_layers}, "
            f"params={self.count_parameters():,})"
        )


# ─────────────────────────── quick sanity check ───────────────────────────────
if __name__ == "__main__":
    VOCAB, BATCH, SEQ = 82, 4, 100

    model = CharLSTM(vocab_size=VOCAB)
    print(model)

    x = torch.randint(3, VOCAB, (BATCH, SEQ))   # avoid special token indices
    logits, hidden = model(x)
    print(f"Input   shape: {x.shape}")
    print(f"Logits  shape: {logits.shape}")      # expected (4, 100, 82)
    print(f"h_n     shape: {hidden[0].shape}")   # expected (3, 4, 256)

    assert logits.shape == (BATCH, SEQ, VOCAB), "Logits shape mismatch!"
    print("Shape assertion passed.")
