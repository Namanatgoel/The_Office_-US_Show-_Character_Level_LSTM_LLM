# Office-Script-LLM

> **Character-level Language Model that learns and generates dialogue scripts in the exact formatting style of *The Office (US)* using a 3-layer Stacked LSTM trained end-to-end on raw character sequences.**

---

## Output Demo
<video src="https://github.com/user-attachments/assets/40865721-b3b5-471e-90b0-1e301ea1a867" width="100%" controls>
  Your browser does not support the video tag.
</video>

<img width="1852" height="363" alt="verify_tokenizer" src="https://github.com/user-attachments/assets/632f467b-1846-4b3a-ad4c-2059f850696e" />

<img width="1847" height="1018" alt="train(1)" src="https://github.com/user-attachments/assets/bdaaf13d-1a94-49fa-99fb-6a21a0c67d30" />

<img width="1853" height="502" alt="train(2)" src="https://github.com/user-attachments/assets/da43c95f-a782-4508-8367-042a805023a0" />

## Table of Contents

1. [Executive Summary & Mathematical Setup](#1-executive-summary--mathematical-setup)
2. [Complete Directory Tree](#2-complete-directory-tree)
3. [Detailed Pipeline Flow](#3-detailed-pipeline-flow)
4. [Performance Metrics](#4-performance-metrics)
5. [Reproduction Instructions (Linux)](#5-reproduction-instructions-linux)

---

## 1. Executive Summary & Mathematical Setup

### Problem Statement

Given the raw text of `office_script_clean.txt`, train a **character-level autoregressive language model** that learns the statistical structure of the script format — including the `[Person]: [Dialogue]` line conventions, punctuation patterns, and character voice — and generates novel, plausible script continuations at three controlled creativity levels.

The model operates entirely at the **character level**: every unique byte in the corpus is a first-class token. No word tokenisation, BPE, or sub-word segmentation is applied.

---

### Mathematical Formulation

#### Character-Level Vocabulary

Let $\mathcal{V}$ be the set of all unique characters appearing in the corpus, augmented with three special tokens:

$$\mathcal{V} = \{\texttt{<PAD>}, \texttt{<UNK>}, \texttt{<EOS>}\} \cup \text{unique\_chars}(\text{corpus})$$

$$|\mathcal{V}| = 3 + |\text{unique\_chars}|$$

The integer mapping is deterministic:

$$\text{char2idx}: \mathcal{V} \rightarrow \{0, 1, \ldots, |\mathcal{V}|-1\}$$

with reserved positions: `<PAD>`→0, `<UNK>`→1, `<EOS>`→2.

---

#### Sliding Window Segmentation

For a corpus of $C$ characters, encoded as integer sequence $[c_0, c_1, \ldots, c_{C-1}]$, each training sample at offset $i$ is:

$$\mathbf{x}^{(i)} = [c_i,\ c_{i+1},\ \ldots,\ c_{i+99}] \in \mathbb{Z}^{100}$$

$$\mathbf{y}^{(i)} = [c_{i+1},\ c_{i+2},\ \ldots,\ c_{i+100}] \in \mathbb{Z}^{100}$$

The target is the input sequence shifted by exactly one position — the model must predict the next character at every timestep.

Total samples: $N = C - L = C - 100$

---

#### Model Architecture

The forward computation for a batch of shape $(B, L)$ proceeds as:

**Step 1 — Embedding:**
$$\mathbf{E} = \text{Embedding}(\mathbf{x}) \in \mathbb{R}^{B \times L \times 128}$$

The embedding matrix is weight-tied to the output projection (reduces parameters, regularises representations).

**Step 2 — Stacked LSTM:**
For each layer $\ell \in \{1, 2, 3\}$:

$$\mathbf{h}_t^\ell,\ \mathbf{c}_t^\ell = \text{LSTM}^\ell\!\left(\mathbf{h}_{t-1}^\ell,\ \mathbf{c}_{t-1}^\ell,\ \mathbf{h}_t^{\ell-1}\right)$$

where $\mathbf{h}_t^\ell \in \mathbb{R}^{256}$. Dropout ($p=0.3$) is applied between layers.

**Step 3 — Projection:**
$$\text{logits} = \mathbf{W}_{\text{out}}\,\mathbf{h}^\ell + \mathbf{b} \in \mathbb{R}^{B \times L \times |\mathcal{V}|}$$

Weight tying: $\mathbf{W}_{\text{out}} = \mathbf{W}_{\text{embed}}^\top$.

---

#### Training Objective

Cross-Entropy loss with PAD index ignored:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{|\mathcal{T}|} \sum_{(i,t) \in \mathcal{T}} \log p_\theta\!\left(c_{i,t+1} \mid c_{i,1:t}\right)$$

where $\mathcal{T}$ is the set of all non-padding token positions.

---

#### Validation Perplexity

After each epoch, perplexity is computed directly from the validation cross-entropy loss:

$$\text{PPL} = \exp\!\left(\mathcal{L}_{\text{CE}}^{\text{val}}\right)$$

This measures the **average branching factor** of the model's predictive distribution. A perplexity of 3.0 means the model is, on average, choosing among ~3 equally likely candidates at each character step — appropriate for a constrained script format with strong structural patterns.

**Target:** Training stops when PPL stabilises in $[2.5,\ 3.5]$ for 3 consecutive epochs.

---

#### Temperature-Scaled Generation

Given the logit vector $\mathbf{z} \in \mathbb{R}^{|\mathcal{V}|}$ produced at each step, the next character is sampled from a temperature-scaled softmax:

$$\tilde{\mathbf{z}} = \frac{\mathbf{z}}{T}, \quad T \in \{0.3, 0.7, 1.0\}$$

$$p_i = \frac{\exp(\tilde{z}_i)}{\sum_j \exp(\tilde{z}_j)} = \text{softmax}\!\left(\frac{\mathbf{z}}{T}\right)_i$$

$$\hat{c} \sim \text{Multinomial}(\mathbf{p}, 1)$$

| Temperature | Effect |
|---|---|
| $T = 0.3$ | Distribution sharpened → high-confidence, repetitive, structured |
| $T = 0.7$ | Balanced creativity and coherence |
| $T = 1.0$ | Unmodified distribution → maximum diversity, higher variance |

---

## 2. Complete Directory Tree

```
Office-Script-LLM/
├── data/
│   └── office_script_clean.txt          ← raw script corpus (user-supplied)
│
├── src/
│   ├── tokenizer.py                     ← char vocabulary · dataset · DataLoaders
│   ├── model.py                         ← CharLSTM PyTorch module (weight-tied)
│   └── train.py                         ← training loop · PPL · generation · JSON
│
├── web/
│   ├── index.html                       ← dark-mode terminal emulator UI
│   ├── app.js                           ← slider → JSON → typewriter terminal
│   ├── style.css                        ← full terminal CSS (traffic lights, etc.)
│   └── generations.json                 ← generated by train.py (3 temperatures)
│
├── artifacts/
│   ├── best_model.pt                    ← best checkpoint       (generated)
│   ├── tokenizer.pkl                    ← serialised CharTokenizer (generated)
│   ├── vocabulary.json                  ← char2idx map           (generated)
│   └── training_history.json           ← per-epoch loss + PPL   (generated)
│
├── requirements.txt
└── README.md
```

---

## 3. Detailed Pipeline Flow

```
┌──────────────────────────────────────────────────────────────────────────┐
│  DATA INGESTION                                                           │
│                                                                           │
│  office_script_clean.txt                                                  │
│  └─ Path.read_text(encoding="utf-8")                                     │
│     └─ raw string of C characters                                         │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  VOCABULARY CONSTRUCTION                                                   │
│                                                                           │
│  Reserved  : <PAD>=0  <UNK>=1  <EOS>=2                                   │
│  Corpus    : sorted(set(text))  →  assign idx 3, 4, 5, …                │
│  Final     : |V| = 3 + |unique_chars|                                    │
│                                                                           │
│  Persist → artifacts/tokenizer.pkl                                       │
│           → artifacts/vocabulary.json                                    │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  ENCODING & CHRONOLOGICAL SPLIT                                           │
│                                                                           │
│  encoded = [char2idx[c] for c in text]   length C                        │
│  n_train = int((C - 100) * 0.90)                                          │
│                                                                           │
│  train_enc = encoded[ : n_train + 100]                                   │
│  val_enc   = encoded[n_train : ]         (overlapping context window)    │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  SLIDING WINDOW DATASET                                                   │
│                                                                           │
│  ScriptDataset.__getitem__(i):                                            │
│    X = encoded[i   : i+100]   → torch.long  (100,)                      │
│    y = encoded[i+1 : i+101]   → torch.long  (100,)   target             │
│                                                                           │
│  → DataLoader(train, batch=64, shuffle=True)                             │
│  → DataLoader(val,   batch=64, shuffle=False)                            │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  MODEL FORWARD PASS                                                       │
│                                                                           │
│  Input  (B, 100) [integer tokens]                                        │
│    │                                                                      │
│    ▼                                                                      │
│  Embedding(|V|, 128, padding_idx=0)    → (B, 100, 128)                  │
│    │                                                                      │
│    ▼                                                                      │
│  LSTM Layer 1  input=128  hidden=256                                     │
│    │  Dropout(0.3)                                                        │
│    ▼                                                                      │
│  LSTM Layer 2  input=256  hidden=256                                     │
│    │  Dropout(0.3)                                                        │
│    ▼                                                                      │
│  LSTM Layer 3  input=256  hidden=256                                     │
│    │                                                                      │
│    ▼                                                                      │
│  Dropout(0.3)                                                             │
│    │                                                                      │
│    ▼                                                                      │
│  Linear(256 → |V|)  [weight-tied to Embedding]  → (B, 100, |V|)        │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  TRAINING LOOP                                                            │
│                                                                           │
│  for epoch in 1..80:                                                     │
│    ┌─ TRAIN ──────────────────────────────────────────────────────────┐  │
│    │  loss = CrossEntropyLoss(logits.reshape(B*T, V),                 │  │
│    │                          targets.reshape(B*T),                   │  │
│    │                          ignore_index=PAD_IDX=0)                 │  │
│    │  Adam(lr=0.001) + grad_clip(max_norm=5.0)                        │  │
│    └──────────────────────────────────────────────────────────────────┘  │
│    ┌─ VALIDATE ────────────────────────────────────────────────────────┐  │
│    │  val_loss computed with no_grad                                   │  │
│    │  PPL = exp(val_loss)                                              │  │
│    └──────────────────────────────────────────────────────────────────┘  │
│    ReduceLROnPlateau(factor=0.5, patience=4)                             │
│    Save best_model.pt when val_loss improves                             │
│    STOP if PPL ∈ [2.5, 3.5] for 3 consecutive epochs                    │
│    STOP if patience >= 12 epochs without improvement                     │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  AUTOREGRESSIVE GENERATION  (temperature-scaled multinomial sampling)    │
│                                                                           │
│  For T in {0.3, 0.7, 1.0}:                                              │
│    seed = "Michael:" → encode → warm-up hidden state                    │
│    for step in 1..800:                                                   │
│      logits, hidden = model(current_token, hidden)                       │
│      scaled = logits / T                                                  │
│      probs  = softmax(scaled)                                             │
│      next   = multinomial(probs, 1)    ← weighted distribution sampling  │
│      if next == EOS: break                                               │
│      append next to generated sequence                                   │
│    decode → UTF-8 string                                                 │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  EXTRACTION → web/generations.json                                        │
│                                                                           │
│  {                                                                        │
│    "metadata": { best_epoch, best_val_ppl, vocab_size, seed, ... },     │
│    "temperatures": {                                                      │
│      "0.3": { "description": "...", "text": "Michael: ..." },           │
│      "0.7": { "description": "...", "text": "Michael: ..." },           │
│      "1.0": { "description": "...", "text": "Michael: ..." }            │
│    },                                                                     │
│    "training_history": { train_loss[], val_loss[], val_perplexity[] }   │
│  }                                                                        │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Performance Metrics

### Training Target

| Metric | Constraint | Notes |
|---|---|---|
| Validation Perplexity | Stabilise in **[2.5, 3.5]** | Must hold for ≥ 3 consecutive epochs |
| Stop condition | PPL in range OR patience=12 | Whichever occurs first |

### Architecture Parameters

| Hyperparameter | Value |
|---|---|
| Sequence length | 100 characters |
| Embedding dimension | 128 |
| LSTM hidden dimension | 256 |
| LSTM layers | 3 (stacked) |
| Dropout | 0.3 (inter-layer) |
| Weight tying | Embedding ↔ FC output |
| Batch size | 64 |
| Optimiser | Adam, lr = 0.001 |
| Loss | CrossEntropyLoss (ignore PAD=0) |
| Grad clip | max_norm = 5.0 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=4) |
| Max epochs | 80 |
| Early stopping patience | 12 |
| PPL stability window | 3 consecutive epochs |

### Generation Parameters

| Temperature | Sampling Mode | Expected Output Style |
|---|---|---|
| **0.3** | Sharp / focused | Repetitive structure, high-confidence characters, little variance |
| **0.7** | Balanced | Natural dialogue flow, coherent character voices |
| **1.0** | Unmodified distribution | Creative, higher diversity, occasional unexpected turns |

### Perplexity Interpretation

| PPL Range | Interpretation |
|---|---|
| > 10.0 | Model under-trained, random-like |
| 4.0 – 10.0 | Learning structure, poor generation |
| **2.5 – 3.5** | **Target: Strong script formatting learned** |
| < 2.5 | Over-fitted, low diversity |

> The target range [2.5, 3.5] is calibrated for character-level models on structured screenplay corpora. The constrained `[Person]: [Dialogue]` format has lower entropy than free-form prose, enabling tighter perplexity bounds.

---

## 5. Reproduction Instructions (Linux)

### Prerequisites

- Ubuntu 20.04 / 22.04 / 24.04
- Python 3.10 or 3.11
- Git
- ~2 GB RAM (CPU run); 4 GB VRAM (GPU run)

### Step 1 — Clone repository

```bash
git clone https://github.com/<your-org>/Office-Script-LLM.git
cd Office-Script-LLM
```

### Step 2 — Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

**CPU-only:**
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**GPU (CUDA 12.1):**
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Step 4 — Place corpus file

```bash
mkdir -p data
cp /path/to/office_script_clean.txt data/
```

The text file must use UTF-8 encoding. Each script line should follow the format:
```
Michael: That's what she said.
Dwight: False.
```

### Step 5 — Verify tokenizer (optional)

```bash
cd src
python tokenizer.py --txt ../data/office_script_clean.txt
```

Expected output:
```
2025-xx-xx [INFO] Corpus length: XXXXXXX characters
2025-xx-xx [INFO] Vocabulary built: XX unique chars + 3 specials = XX total tokens
2025-xx-xx [INFO] Dataset split -> train: XXXXX seq | val: XXXX seq
=== Tokenizer Summary ===
  Vocab size       : XX
  PAD index        : 0
  UNK index        : 1
  EOS index        : 2
  Train batches    : XXXX
  Val   batches    : XXX
```

### Step 6 — Train the model

```bash
python train.py \
  --txt ../data/office_script_clean.txt \
  --epochs 80 \
  --patience 12 \
  --artifacts-dir ../artifacts \
  --web-dir ../web
```

Training progress (each line is one epoch):
```
2025-xx-xx [INFO] Epoch   1/80  train_loss=3.9214  val_loss=3.8102  val_ppl=45.2341
2025-xx-xx [INFO] Epoch   2/80  train_loss=3.4021  val_loss=3.3187  val_ppl=27.6501
...
2025-xx-xx [INFO] Epoch  XX/80  train_loss=1.1832  val_loss=1.1204  val_ppl=3.0653 <-- best
2025-xx-xx [INFO]   Perplexity in target [2.5, 3.5]  (stable for 3 epoch(s))
2025-xx-xx [INFO] Target perplexity stabilised — stopping at epoch XX (ppl=3.0653)
```

After training completes, a generation preview is printed:
```
============================================================
GENERATED SCRIPT SAMPLES
============================================================

--- Temperature 0.3 ---
Michael: I am the best boss in the world. I am the best boss...

--- Temperature 0.7 ---
Michael: Okay everyone, listen up. Today we are going to...

--- Temperature 1.0 ---
Dwight: As Assistant Regional Manager, I hereby declare...
```

### Step 7 — Verify output files

```bash
# Check that generations.json was created
ls -lh ../web/generations.json

# Check that best model was saved
ls -lh ../artifacts/best_model.pt
ls -lh ../artifacts/tokenizer.pkl
```

Inspect generated text:
```bash
python3 -c "
import json
with open('../web/generations.json') as f:
    g = json.load(f)
print('Best PPL:', g['metadata']['best_val_ppl'])
print('Vocab size:', g['metadata']['vocab_size'])
print('T=0.7 sample:')
print(g['temperatures']['0.7']['text'][:300])
"
```

### Step 8 — Open the terminal UI

```bash
cd ../web
python3 -m http.server 8080
```

Open your browser at **http://localhost:8080/index.html**

The UI provides:
- **Metric pills** (top bar): Best Epoch, Validation PPL, Vocab Size, Target [2.5–3.5]
- **Temperature slider**: 3 precise stops — `0.3`, `0.7`, `1.0`
- **Dark terminal window** with typewriter animation
- Speaker lines (`Michael:`, `Dwight:`, etc.) highlighted in cyan
- Real-time switching between temperature levels by moving the slider

### Step 9 — Adjust generation parameters (optional)

To regenerate with different seeds or longer outputs, edit `train.py` constants and re-run:

```python
GEN_SEED       = "Dwight:"    # change seed prompt
GEN_MAX_TOKENS = 1200         # increase output length
```

Or pass flags:
```bash
python train.py \
  --txt ../data/office_script_clean.txt \
  --epochs 80 \
  --hidden-dim 512 \
  --num-layers 3
```

### Step 10 — GPU acceleration (optional)

The training script auto-detects CUDA via `torch.cuda.is_available()`. No code changes needed — simply install the CUDA-enabled PyTorch wheel in Step 3. Training time estimates:

| Hardware | Corpus 3M chars | Est. Time / Epoch |
|---|---|---|
| CPU (8 cores) | 3,000,000 chars | ~8–12 min |
| RTX 3060 12GB | 3,000,000 chars | ~45 sec |
| RTX 4090 | 3,000,000 chars | ~20 sec |

---

### Complete One-Liner

```bash
git clone https://github.com/<org>/Office-Script-LLM.git && \
cd Office-Script-LLM && \
python3 -m venv .venv && source .venv/bin/activate && \
pip install -q torch --index-url https://download.pytorch.org/whl/cpu && \
pip install -q -r requirements.txt && \
cp /path/to/office_script_clean.txt data/ && \
cd src && \
python train.py --txt ../data/office_script_clean.txt && \
cd ../web && python3 -m http.server 8080
```

---

### Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| `ValueError: Target column not found` | CSV column name mismatch | Verify exact column header strings |
| `FileNotFoundError: generations.json` | `train.py` not yet run | Run `python src/train.py` first |
| PPL never reaches [2.5, 3.5] | Corpus too small or LR too high | Try `--lr 0.0005 --epochs 120` |
| `CUDA out of memory` | Batch size too large for GPU | Add `--batch-size 32` flag |
| Garbled terminal output | Non-UTF-8 chars in corpus | Re-encode: `iconv -f latin1 -t utf8 input.txt > data/office_script_clean.txt` |

---

## License

MIT — see `LICENSE` file.
