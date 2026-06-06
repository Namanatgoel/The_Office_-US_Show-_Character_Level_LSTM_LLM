"""
train.py
─────────────────────────────────────────────────────────────────────────────
Training, evaluation, and text-generation pipeline for Office-Script-LLM.

Key behaviours
  • Cross-Entropy loss with PAD index ignored
  • Validation Perplexity = exp(CrossEntropyLoss) computed after every epoch
  • Early stopping when val perplexity stabilises in [2.5, 3.5]
  • Temperature-scaled generation at T in {0.3, 0.7, 1.0} after training
  • Outputs: artifacts/best_model.pt  and  web/generations.json
"""

import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from tokenizer import build_dataloaders, CharTokenizer, PAD_IDX, EOS_IDX
from model import CharLSTM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────── hyper-parameters ─────────────────────────────────
TXT_PATH      = "data/office_script_clean.txt"
ARTIFACTS_DIR = Path("artifacts")
WEB_DIR       = Path("web")

SEQ_LEN    = 100
BATCH_SIZE = 64
EMBED_DIM  = 128
HIDDEN_DIM = 256
NUM_LAYERS = 3
DROPOUT    = 0.3
LR         = 0.001
EPOCHS     = 80
PATIENCE   = 12

# Target perplexity window
PPL_LO     = 2.5
PPL_HI     = 3.5

# Generation parameters
TEMPERATURES    = [0.3, 0.7, 1.0]
GEN_SEED        = "Michael:"
GEN_MAX_TOKENS  = 800

# How many consecutive epochs perplexity must stay in [PPL_LO, PPL_HI]
STABILITY_COUNT = 3


# ─────────────────────────── helpers ──────────────────────────────────────────
def detach_hidden(hidden):
    """Detach hidden state from computation graph (truncated BPTT)."""
    if hidden is None:
        return None
    h, c = hidden
    return h.detach(), c.detach()


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    """
    Single pass through train or validation data.

    Returns
    -------
    avg_loss : float  mean cross-entropy loss over all tokens
    """
    model.train(train)
    total_loss   = 0.0
    total_tokens = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits, _ = model(X_batch)          # (B, T, V)

            # Flatten for cross-entropy: (B*T, V) vs (B*T,)
            B, T, V = logits.shape
            loss = criterion(
                logits.reshape(B * T, V),
                y_batch.reshape(B * T),
            )

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            # Count non-pad tokens for proper averaging
            non_pad = (y_batch != PAD_IDX).sum().item()
            total_loss   += loss.item() * non_pad
            total_tokens += non_pad

    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss


# ─────────────────────────── text generation ──────────────────────────────────
def generate_text(
    model: CharLSTM,
    tokenizer: CharTokenizer,
    seed: str,
    temperature: float,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    """Generate a script excerpt using temperature-scaled multinomial sampling."""
    seed_indices = tokenizer.encode(seed)
    if not seed_indices:
        seed_indices = [EOS_IDX]

    generated_ids = model.generate(
        seed_indices=seed_indices,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
        eos_idx=EOS_IDX,
    )
    return tokenizer.decode(generated_ids)


# ─────────────────────────── main training routine ────────────────────────────
def train(
    txt_path=TXT_PATH,
    seq_len=SEQ_LEN,
    batch_size=BATCH_SIZE,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    lr=LR,
    epochs=EPOCHS,
    patience=PATIENCE,
    artifacts_dir=ARTIFACTS_DIR,
    web_dir=WEB_DIR,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    logger.info("Building dataloaders …")
    train_loader, val_loader, tokenizer = build_dataloaders(
        txt_path=txt_path,
        seq_len=seq_len,
        batch_size=batch_size,
        artifacts_dir=str(artifacts_dir),
    )
    vocab_size = tokenizer.vocab_size
    logger.info("Vocab size: %d", vocab_size)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = CharLSTM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pad_idx=PAD_IDX,
    ).to(device)
    logger.info("%s", model)

    # Cross-entropy ignoring PAD index
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    # ── Training loop ──────────────────────────────────────────────────────────
    best_val_loss     = float("inf")
    best_epoch        = 0
    patience_count    = 0
    stability_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_perplexity": []}

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss   = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step(val_loss)

        # Perplexity = exp(cross-entropy loss)
        val_ppl = math.exp(min(val_loss, 50))   # cap to avoid overflow

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_perplexity"].append(val_ppl)

        improved = val_loss < best_val_loss
        marker   = " <-- best" if improved else ""

        logger.info(
            "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  val_ppl=%.4f%s",
            epoch, epochs, train_loss, val_loss, val_ppl, marker,
        )

        # Save best checkpoint
        if improved:
            best_val_loss  = val_loss
            best_epoch     = epoch
            patience_count = 0
            ckpt_path      = artifacts_dir / "best_model.pt"
            torch.save(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optimizer":   optimizer.state_dict(),
                    "val_loss":    val_loss,
                    "val_ppl":     val_ppl,
                    "vocab_size":  vocab_size,
                    "embed_dim":   embed_dim,
                    "hidden_dim":  hidden_dim,
                    "num_layers":  num_layers,
                    "dropout":     dropout,
                },
                ckpt_path,
            )
        else:
            patience_count += 1

        # ── Perplexity stability check ─────────────────────────────────────
        if PPL_LO <= val_ppl <= PPL_HI:
            stability_counter += 1
            logger.info(
                "  Perplexity in target [%.1f, %.1f]  (stable for %d epoch(s))",
                PPL_LO, PPL_HI, stability_counter,
            )
            if stability_counter >= STABILITY_COUNT:
                logger.info(
                    "Target perplexity stabilised — stopping at epoch %d (ppl=%.4f)",
                    epoch, val_ppl,
                )
                break
        else:
            stability_counter = 0

        # ── Patience-based early stopping ──────────────────────────────────
        if patience_count >= patience:
            logger.info(
                "Early stopping at epoch %d (best epoch %d, val_loss=%.4f)",
                epoch, best_epoch, best_val_loss,
            )
            break

    # ── Load best model ────────────────────────────────────────────────────────
    logger.info("Loading best checkpoint (epoch %d) …", best_epoch)
    ckpt = torch.load(artifacts_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    best_ppl = ckpt["val_ppl"]
    logger.info("Best val perplexity: %.4f", best_ppl)

    # ── Generate samples at T = 0.3, 0.7, 1.0 ─────────────────────────────────
    print("\n" + "=" * 60)
    print("GENERATED SCRIPT SAMPLES")
    print("=" * 60)

    generations = {}
    for temp in TEMPERATURES:
        logger.info("Generating at temperature=%.1f …", temp)
        sample = generate_text(
            model=model,
            tokenizer=tokenizer,
            seed=GEN_SEED,
            temperature=temp,
            max_new_tokens=GEN_MAX_TOKENS,
            device=device,
        )
        generations[str(temp)] = sample
        print(f"\n--- Temperature {temp} ---")
        print(sample[:400])   # Preview first 400 chars in console
        print("...")

    # ── Dump to web/generations.json ──────────────────────────────────────────
    gen_payload = {
        "metadata": {
            "best_epoch":        best_epoch,
            "best_val_loss":     round(best_val_loss, 6),
            "best_val_ppl":      round(best_ppl, 4),
            "target_ppl_range":  [PPL_LO, PPL_HI],
            "vocab_size":        vocab_size,
            "seed_prompt":       GEN_SEED,
            "max_new_tokens":    GEN_MAX_TOKENS,
        },
        "temperatures": {
            "0.3": {
                "description": "Low temperature — focused, repetitive, high confidence",
                "text":        generations["0.3"],
            },
            "0.7": {
                "description": "Medium temperature — balanced creativity and coherence",
                "text":        generations["0.7"],
            },
            "1.0": {
                "description": "High temperature — diverse, creative, higher variance",
                "text":        generations["1.0"],
            },
        },
        "training_history": history,
    }

    gen_path = web_dir / "generations.json"
    with open(gen_path, "w", encoding="utf-8") as fh:
        json.dump(gen_payload, fh, indent=2, ensure_ascii=False)
    logger.info("Generations saved -> %s", gen_path)

    # ── Persist training history ───────────────────────────────────────────────
    hist_path = artifacts_dir / "training_history.json"
    with open(hist_path, "w") as fh:
        json.dump(history, fh, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Best epoch       : {best_epoch}")
    print(f"  Best val loss    : {best_val_loss:.6f}")
    print(f"  Best val PPL     : {best_ppl:.4f}")
    print(f"  Target PPL range : [{PPL_LO}, {PPL_HI}]")
    in_range = PPL_LO <= best_ppl <= PPL_HI
    print(f"  Target met       : {'YES' if in_range else 'NO (continue training)'}")
    print("=" * 60 + "\n")

    return {
        "best_epoch":    best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_ppl":  best_ppl,
        "vocab_size":    vocab_size,
    }


# ─────────────────────────── CLI entry point ──────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Office-Script-LLM")
    parser.add_argument("--txt",           default=TXT_PATH)
    parser.add_argument("--seq-len",       type=int,   default=SEQ_LEN)
    parser.add_argument("--batch-size",    type=int,   default=BATCH_SIZE)
    parser.add_argument("--embed-dim",     type=int,   default=EMBED_DIM)
    parser.add_argument("--hidden-dim",    type=int,   default=HIDDEN_DIM)
    parser.add_argument("--num-layers",    type=int,   default=NUM_LAYERS)
    parser.add_argument("--dropout",       type=float, default=DROPOUT)
    parser.add_argument("--lr",            type=float, default=LR)
    parser.add_argument("--epochs",        type=int,   default=EPOCHS)
    parser.add_argument("--patience",      type=int,   default=PATIENCE)
    parser.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    parser.add_argument("--web-dir",       default=str(WEB_DIR))
    args = parser.parse_args()

    results = train(
        txt_path=args.txt,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        artifacts_dir=Path(args.artifacts_dir),
        web_dir=Path(args.web_dir),
    )
    sys.exit(0)
