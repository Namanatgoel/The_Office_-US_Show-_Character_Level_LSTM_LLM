"""
tokenizer.py
─────────────────────────────────────────────────────────────────────────────
Character-level tokenizer for Office Script LM.

Special tokens
  <PAD> = 0   padding / sequence alignment
  <UNK> = 1   unknown character (chars not seen during vocabulary build)
  <EOS> = 2   end-of-sequence marker

Windowing
  Corpus is segmented into fixed sequences of SEQ_LEN=100 characters.
  Input  : corpus[i : i+SEQ_LEN]         (100 chars)
  Target : corpus[i+1 : i+SEQ_LEN+1]     (100 chars, shifted by 1)
"""

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────── constants ────────────────────────────────────────
SEQ_LEN    = 100
BATCH_SIZE = 64
VAL_FRAC   = 0.10   # 10 % of sequences for validation

PAD_TOKEN  = "<PAD>"
UNK_TOKEN  = "<UNK>"
EOS_TOKEN  = "<EOS>"
SPECIAL    = [PAD_TOKEN, UNK_TOKEN, EOS_TOKEN]

PAD_IDX = 0
UNK_IDX = 1
EOS_IDX = 2


# ─────────────────────────── Tokenizer class ──────────────────────────────────
class CharTokenizer:
    """
    Bidirectional mapping between characters and integer indices.

    Attributes
    ----------
    char2idx : dict  char  -> int
    idx2char : dict  int   -> char
    vocab_size: int  total vocabulary size (special tokens + unique chars)
    """

    def __init__(self) -> None:
        self.char2idx: dict[str, int] = {}
        self.idx2char: dict[int, str] = {}
        self.vocab_size: int = 0

    def build_from_text(self, text: str) -> None:
        """Build vocabulary from raw corpus string."""
        # Special tokens first (guaranteed positions 0, 1, 2)
        all_tokens = SPECIAL + sorted(set(text))
        self.char2idx = {tok: idx for idx, tok in enumerate(all_tokens)}
        self.idx2char = {idx: tok for tok, idx in self.char2idx.items()}
        self.vocab_size = len(all_tokens)
        logger.info(
            "Vocabulary built: %d unique chars + %d specials = %d total tokens",
            len(set(text)), len(SPECIAL), self.vocab_size,
        )

    def encode(self, text: str) -> list[int]:
        """Convert a string to a list of integer indices."""
        return [self.char2idx.get(ch, UNK_IDX) for ch in text]

    def decode(self, indices) -> str:
        """Convert a list of integer indices back to a string."""
        chars = []
        for idx in indices:
            tok = self.idx2char.get(int(idx), UNK_TOKEN)
            if tok == EOS_TOKEN:
                break
            if tok not in SPECIAL:
                chars.append(tok)
        return "".join(chars)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        logger.info("Tokenizer saved -> %s", path)

    @staticmethod
    def load(path: str | Path) -> "CharTokenizer":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        logger.info("Tokenizer loaded <- %s  (vocab_size=%d)", path, obj.vocab_size)
        return obj

    def vocab_to_json(self, path: str | Path) -> None:
        """Export vocabulary as JSON for external inspection."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "vocab_size": self.vocab_size,
                    "char2idx":   self.char2idx,
                    "specials":   {tok: self.char2idx[tok] for tok in SPECIAL},
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        logger.info("Vocabulary JSON saved -> %s", path)


# ─────────────────────────── Dataset ──────────────────────────────────────────
class ScriptDataset(Dataset):
    """
    Fixed-length character-sequence dataset with one-step-ahead target.

    X[i] : int tensor (SEQ_LEN,)   input characters
    y[i] : int tensor (SEQ_LEN,)   target characters (shifted +1)
    """

    def __init__(self, encoded: list[int], seq_len: int = SEQ_LEN) -> None:
        self.seq_len  = seq_len
        self.data     = np.array(encoded, dtype=np.int32)

    def __len__(self) -> int:
        # Number of complete (input, target) pairs
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx: int):
        x = torch.tensor(self.data[idx     : idx + self.seq_len],     dtype=torch.long)
        y = torch.tensor(self.data[idx + 1 : idx + self.seq_len + 1], dtype=torch.long)
        return x, y


# ─────────────────────────── pipeline ─────────────────────────────────────────
def build_dataloaders(
    txt_path: str | Path,
    seq_len:    int = SEQ_LEN,
    batch_size: int = BATCH_SIZE,
    val_frac:   float = VAL_FRAC,
    artifacts_dir: str | Path = "artifacts",
) -> tuple[DataLoader, DataLoader, CharTokenizer]:
    """
    End-to-end pipeline: read corpus -> build vocabulary -> split -> DataLoaders.

    Returns
    -------
    train_loader, val_loader : DataLoader
    tokenizer                : fitted CharTokenizer
    """
    txt_path      = Path(txt_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load corpus ─────────────────────────────────────────────────────
    logger.info("Loading corpus: %s", txt_path)
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    logger.info("Corpus length: %d characters", len(text))

    # ── 2. Tokenizer ───────────────────────────────────────────────────────
    tokenizer = CharTokenizer()
    tokenizer.build_from_text(text)
    tokenizer.save(artifacts_dir / "tokenizer.pkl")
    tokenizer.vocab_to_json(artifacts_dir / "vocabulary.json")

    # ── 3. Encode full corpus ──────────────────────────────────────────────
    encoded = tokenizer.encode(text)
    logger.info("Encoded corpus length: %d tokens", len(encoded))

    # ── 4. Chronological train / val split ────────────────────────────────
    n_total   = len(encoded) - seq_len  # total possible start positions
    n_val     = max(1, int(n_total * val_frac))
    n_train   = n_total - n_val

    train_enc = encoded[: n_train + seq_len]
    val_enc   = encoded[n_train :]         # includes overlap for context

    train_ds = ScriptDataset(train_enc, seq_len)
    val_ds   = ScriptDataset(val_enc,   seq_len)

    logger.info(
        "Dataset split -> train: %d seq | val: %d seq",
        len(train_ds), len(val_ds),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=0,
    )

    return train_loader, val_loader, tokenizer


# ─────────────────────────── CLI entry point ──────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build character-level tokenizer")
    parser.add_argument("--txt",           default="data/office_script_clean.txt")
    parser.add_argument("--seq-len",       type=int,   default=SEQ_LEN)
    parser.add_argument("--batch-size",    type=int,   default=BATCH_SIZE)
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()

    train_l, val_l, tok = build_dataloaders(
        txt_path=args.txt,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        artifacts_dir=args.artifacts_dir,
    )

    print(f"\n=== Tokenizer Summary ===")
    print(f"  Vocab size       : {tok.vocab_size}")
    print(f"  PAD index        : {PAD_IDX}")
    print(f"  UNK index        : {UNK_IDX}")
    print(f"  EOS index        : {EOS_IDX}")
    print(f"  Train batches    : {len(train_l)}")
    print(f"  Val   batches    : {len(val_l)}")
    print(f"  Sample decode    : {tok.decode(train_l.dataset[0][0][:30].tolist())!r}")
