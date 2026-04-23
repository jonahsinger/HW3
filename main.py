import os
import math
import copy
import time
import json
import csv
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# =========================================================
# Config
# =========================================================
SEED = 42
DATA_PATH = "data.txt"
OUTPUT_DIR = "outputs"

# tokenizer / data
MAX_VOCAB_SIZE = 500
TRAIN_SPLIT = 0.8
BATCH_SIZE = 32

# main model
MAIN_SEQ_LEN = 50
MAIN_D_MODEL = 128
MAIN_NUM_HEADS = 4
MAIN_NUM_LAYERS = 2
MAIN_DROPOUT = 0.1
MAIN_LR = 3e-4
MAIN_WEIGHT_DECAY = 1e-2
MAIN_EPOCHS = 5
GRAD_CLIP = 1.0

# generation
GEN_PROMPT = "ROMEO:"
GEN_TOKENS = 120

# extra experiments for reflection
RUN_POSITIONAL_ABLATION = True
RUN_HPARAM_SWEEPS = True
SWEEP_EPOCHS = 3

LR_SWEEP = [1e-4, 3e-4, 1e-3]
SEQ_LEN_SWEEP = [32, 50, 64]
D_MODEL_SWEEP = [64, 128]

# =========================================================
# Reproducibility
# =========================================================
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# Helpers
# =========================================================
def save_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def estimate_model_size_mb(model):
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    return total_bytes / (1024 ** 2)

def get_peak_memory_mb():
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return None

def pretty_token(tok):
    if tok is None:
        return "<??>"
    tok = tok.replace("\n", "\\n")
    tok = tok.replace("\t", "\\t")
    if tok == " ":
        tok = "<space>"
    return tok

# =========================================================
# 1. Load raw text
# =========================================================
with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

print(f"Total characters: {len(text)}")

# =========================================================
# 2. Split raw text FIRST (prevents leakage)
# =========================================================
split_idx = int(TRAIN_SPLIT * len(text))
train_text = text[:split_idx]
val_text = text[split_idx:]

print(f"Train characters: {len(train_text)}")
print(f"Val characters:   {len(val_text)}")

# =========================================================
# 3. External BPE tokenizer trained only on train_text
# =========================================================
tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=MAX_VOCAB_SIZE,
    special_tokens=["<PAD>", "<UNK>"],
)

tokenizer.train_from_iterator([train_text], trainer=trainer)

train_ids = tokenizer.encode(train_text).ids
val_ids = tokenizer.encode(val_text).ids
VOCAB_SIZE = tokenizer.get_vocab_size()

print(f"Vocabulary size: {VOCAB_SIZE}")
print(f"Train tokens: {len(train_ids)}")
print(f"Val tokens:   {len(val_ids)}")

# =========================================================
# 4. Dataset
# =========================================================
class NextTokenDataset(Dataset):
    def __init__(self, token_ids, seq_len):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.seq_len + 1]
        x = chunk[:-1]  # first N tokens
        y = chunk[1:]   # same sequence shifted by one
        return x, y

def build_loaders(train_token_ids, val_token_ids, seq_len, batch_size):
    train_dataset = NextTokenDataset(train_token_ids, seq_len)
    val_dataset = NextTokenDataset(val_token_ids, seq_len)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader

# =========================================================
# 5. Embeddings + positional encoding
# =========================================================
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        T = x.size(1)
        return x + self.pe[:, :T, :]

class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=512, use_positional_encoding=True):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.use_positional_encoding = use_positional_encoding

    def forward(self, token_ids):
        x = self.token_embedding(token_ids)
        if self.use_positional_encoding:
            x = self.pos_encoding(x)
        return x

# =========================================================
# 6. RMSNorm
# =========================================================
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return self.scale * (x / rms)

# =========================================================
# 7. Self-attention with causal mask
# =========================================================
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len=512, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(max_len, max_len)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x, return_attention=False):
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        mask = self.causal_mask[:, :, :T, :T]
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        out = self.resid_dropout(out)

        if return_attention:
            return out, attn_weights
        return out

# =========================================================
# 8. Feed-forward network
# =========================================================
class FeedForward(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

# =========================================================
# 9. Transformer block
# =========================================================
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, max_len=512, dropout=0.1):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_len=max_len, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = FeedForward(d_model, dropout=dropout)

    def forward(self, x, return_attention=False):
        if return_attention:
            attn_out, attn_weights = self.attn(self.norm1(x), return_attention=True)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, attn_weights
        else:
            x = x + self.attn(self.norm1(x))
            x = x + self.ffn(self.norm2(x))
            return x

# =========================================================
# 10. Tiny Transformer LM
# =========================================================
class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        max_len=512,
        dropout=0.1,
        use_positional_encoding=True,
    ):
        super().__init__()
        self.embed = InputEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
            use_positional_encoding=use_positional_encoding,
        )
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, max_len=max_len, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids, return_attention=False):
        x = self.embed(token_ids)

        attention_maps = []
        for block in self.blocks:
            if return_attention:
                x, attn = block(x, return_attention=True)
                attention_maps.append(attn)
            else:
                x = block(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        if return_attention:
            return logits, attention_maps
        return logits

# =========================================================
# 11. Training / evaluation helpers
# =========================================================
criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return avg_loss, ppl

@torch.no_grad()
def get_attention_maps(model, x):
    model.eval()
    logits, attention_maps = model(x, return_attention=True)
    return logits, attention_maps

@torch.no_grad()
def generate(model, prompt, seq_len, max_new_tokens=100):
    model.eval()

    context_ids = tokenizer.encode(prompt).ids
    if len(context_ids) == 0:
        unk_id = tokenizer.token_to_id("<UNK>")
        context_ids = [unk_id]

    x = torch.tensor([context_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -seq_len:]
        logits = model(x_cond)
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        x = torch.cat([x, next_token], dim=1)

    return tokenizer.decode(x[0].tolist(), skip_special_tokens=True)

def save_attention_heatmap(attn_2d, token_labels, path, title):
    plt.figure(figsize=(8, 6))
    plt.imshow(attn_2d, aspect="auto")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Key Tokens")
    plt.ylabel("Query Tokens")
    plt.xticks(range(len(token_labels)), token_labels, rotation=90, fontsize=8)
    plt.yticks(range(len(token_labels)), token_labels, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def compute_attention_stats(attn_2d):
    T = attn_2d.size(0)
    diag_mass = torch.diag(attn_2d).mean().item()

    local_window = 2
    local_vals = []
    distances = torch.arange(T, dtype=torch.float32, device=attn_2d.device)
    mean_distance = 0.0

    for i in range(T):
        lo = max(0, i - local_window)
        hi = min(T, i + local_window + 1)
        local_vals.append(attn_2d[i, lo:hi].sum().item())

        dist = torch.abs(distances - i)
        mean_distance += torch.sum(attn_2d[i] * dist).item()

    local_mass = sum(local_vals) / T
    mean_distance = mean_distance / T

    return {
        "diag_mass": diag_mass,
        "local_mass_pm2": local_mass,
        "mean_attend_distance": mean_distance,
    }

def run_experiment(
    run_name,
    seq_len,
    d_model,
    num_heads,
    num_layers,
    dropout,
    learning_rate,
    weight_decay,
    num_epochs,
    use_positional_encoding=True,
):
    run_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    train_loader, val_loader = build_loaders(train_ids, val_ids, seq_len, BATCH_SIZE)

    sample_x, _ = next(iter(val_loader))
    sample_x = sample_x[:1].to(device)

    model = TinyTransformerLM(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        max_len=seq_len,
        dropout=dropout,
        use_positional_encoding=use_positional_encoding,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    train_losses = []
    val_losses = []
    val_ppls = []
    epoch_times = []
    peak_memories_mb = []
    attention_stats_over_epochs = []

    best_val_loss = float("inf")
    best_epoch = -1
    best_state_dict = None

    num_tokens_to_plot = min(20, sample_x.size(1))
    token_labels = []
    for tok in sample_x[0, :num_tokens_to_plot].detach().cpu().tolist():
        token_labels.append(pretty_token(tokenizer.id_to_token(int(tok))))

    total_start = time.time()

    print(f"\n=== Running: {run_name} ===")
    print(
        f"seq_len={seq_len}, d_model={d_model}, heads={num_heads}, "
        f"layers={num_layers}, lr={learning_rate}, wd={weight_decay}, "
        f"use_pos={use_positional_encoding}"
    )

    for epoch in range(num_epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

        train_loss = total_loss / total_tokens
        val_loss, val_ppl = evaluate(model, val_loader)

        epoch_time = time.time() - epoch_start
        peak_mem_mb = get_peak_memory_mb()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ppls.append(val_ppl)
        epoch_times.append(epoch_time)
        peak_memories_mb.append(peak_mem_mb if peak_mem_mb is not None else 0.0)

        # attention snapshot every epoch for "how does attention evolve"
        _, attention_maps = get_attention_maps(model, sample_x)
        head_map = attention_maps[0][0, 0, :num_tokens_to_plot, :num_tokens_to_plot].detach().cpu()
        stats = compute_attention_stats(head_map)
        attention_stats_over_epochs.append(stats)

        save_attention_heatmap(
            head_map.numpy(),
            token_labels,
            os.path.join(run_dir, f"attention_epoch_{epoch+1}.png"),
            f"{run_name}: Block 1 Head 1, Epoch {epoch+1}",
        )

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val PPL: {val_ppl:.2f} | "
            f"Time: {epoch_time:.2f}s | "
            f"Peak Mem: {peak_mem_mb:.2f} MB" if peak_mem_mb is not None else
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val PPL: {val_ppl:.2f} | "
            f"Time: {epoch_time:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy(model.state_dict())

    total_time = time.time() - total_start

    model.load_state_dict(best_state_dict)
    final_val_loss, final_val_ppl = evaluate(model, val_loader)

    # best-model attention maps for both blocks
    _, best_attention_maps = get_attention_maps(model, sample_x)
    for block_idx, attn in enumerate(best_attention_maps):
        heatmap = attn[0, 0, :num_tokens_to_plot, :num_tokens_to_plot].detach().cpu().numpy()
        save_attention_heatmap(
            heatmap,
            token_labels,
            os.path.join(run_dir, f"best_attention_block_{block_idx+1}_head_1.png"),
            f"{run_name}: Best Model, Block {block_idx+1} Head 1",
        )

    # plots
    epochs = list(range(1, num_epochs + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, val_losses, marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{run_name} Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "loss_curves.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_ppls, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Perplexity")
    plt.title(f"{run_name} Validation Perplexity")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "val_ppl.png"), dpi=200)
    plt.close()

    diag_vals = [x["diag_mass"] for x in attention_stats_over_epochs]
    local_vals = [x["local_mass_pm2"] for x in attention_stats_over_epochs]
    dist_vals = [x["mean_attend_distance"] for x in attention_stats_over_epochs]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, diag_vals, marker="o", label="Diagonal Mass")
    plt.plot(epochs, local_vals, marker="o", label="Local Mass (±2)")
    plt.xlabel("Epoch")
    plt.ylabel("Attention Mass")
    plt.title(f"{run_name} Attention Locality")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "attention_locality.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, dist_vals, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Attend Distance")
    plt.title(f"{run_name} Mean Attention Distance")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "attention_distance.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, epoch_times, marker="o", label="Epoch Time (s)")
    if device.type == "cuda":
        plt.plot(epochs, peak_memories_mb, marker="o", label="Peak GPU Memory (MB)")
    plt.xlabel("Epoch")
    plt.title(f"{run_name} Runtime / Memory")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "runtime_memory.png"), dpi=200)
    plt.close()

    # generation
    generated_text = generate(model, GEN_PROMPT, seq_len, max_new_tokens=GEN_TOKENS)
    save_text(os.path.join(run_dir, "sample_generation.txt"), generated_text)

    # summary metrics
    param_count = count_parameters(model)
    model_size_mb = estimate_model_size_mb(model)
    overfit_gap = val_losses[-1] - train_losses[-1]

    results = {
        "run_name": run_name,
        "seq_len": seq_len,
        "d_model": d_model,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "num_epochs": num_epochs,
        "use_positional_encoding": use_positional_encoding,
        "best_epoch": best_epoch,
        "best_val_loss": final_val_loss,
        "best_val_ppl": final_val_ppl,
        "final_train_loss": train_losses[-1],
        "final_val_loss_last_epoch": val_losses[-1],
        "final_val_ppl_last_epoch": val_ppls[-1],
        "generalization_gap_last_epoch": overfit_gap,
        "total_training_time_sec": total_time,
        "avg_epoch_time_sec": sum(epoch_times) / len(epoch_times),
        "max_peak_gpu_mem_mb": max(peak_memories_mb) if device.type == "cuda" else None,
        "trainable_parameters": param_count,
        "estimated_model_size_mb": model_size_mb,
        "attention_diag_mass_min": min(diag_vals),
        "attention_diag_mass_max": max(diag_vals),
        "attention_local_mass_min": min(local_vals),
        "attention_local_mass_max": max(local_vals),
        "attention_mean_distance_min": min(dist_vals),
        "attention_mean_distance_max": max(dist_vals),
    }

    save_json(os.path.join(run_dir, "metrics.json"), results)

    metrics_txt = []
    metrics_txt.append(f"Run: {run_name}")
    for k, v in results.items():
        metrics_txt.append(f"{k}: {v}")
    save_text(os.path.join(run_dir, "metrics.txt"), "\n".join(metrics_txt))

    # reflection notes for this run
    notes = []
    notes.append(f"Reflection notes for {run_name}")
    notes.append("=================================")
    notes.append(f"Best epoch: {best_epoch}")
    notes.append(f"Best validation perplexity: {final_val_ppl:.4f}")
    notes.append(f"Generalization gap at last epoch (val - train): {overfit_gap:.4f}")
    notes.append(
        f"Attention diagonal mass ranged from {min(diag_vals):.4f} to {max(diag_vals):.4f}."
    )
    notes.append(
        f"Local attention mass (±2 positions) ranged from {min(local_vals):.4f} to {max(local_vals):.4f}."
    )
    notes.append(
        f"Mean attention distance ranged from {min(dist_vals):.4f} to {max(dist_vals):.4f}."
    )
    notes.append(
        f"Total training time: {total_time:.2f} seconds. Average epoch time: {sum(epoch_times)/len(epoch_times):.2f} seconds."
    )
    if device.type == "cuda":
        notes.append(
            f"Peak GPU memory: {max(peak_memories_mb):.2f} MB."
        )
    notes.append(
        "Main computational bottlenecks are the attention score tensor of shape [batch, heads, seq_len, seq_len] and the 4*d_model expansion in the feed-forward network."
    )
    save_text(os.path.join(run_dir, "reflection_notes.txt"), "\n".join(notes))

    torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))

    return results

# =========================================================
# 12. Run main experiment
# =========================================================
all_results = []

main_results = run_experiment(
    run_name="main",
    seq_len=MAIN_SEQ_LEN,
    d_model=MAIN_D_MODEL,
    num_heads=MAIN_NUM_HEADS,
    num_layers=MAIN_NUM_LAYERS,
    dropout=MAIN_DROPOUT,
    learning_rate=MAIN_LR,
    weight_decay=MAIN_WEIGHT_DECAY,
    num_epochs=MAIN_EPOCHS,
    use_positional_encoding=True,
)
all_results.append(main_results)

# =========================================================
# 13. Positional encoding ablation
# =========================================================
if RUN_POSITIONAL_ABLATION:
    pos_ablation_results = run_experiment(
        run_name="no_positional_encoding",
        seq_len=MAIN_SEQ_LEN,
        d_model=MAIN_D_MODEL,
        num_heads=MAIN_NUM_HEADS,
        num_layers=MAIN_NUM_LAYERS,
        dropout=MAIN_DROPOUT,
        learning_rate=MAIN_LR,
        weight_decay=MAIN_WEIGHT_DECAY,
        num_epochs=SWEEP_EPOCHS,
        use_positional_encoding=False,
    )
    all_results.append(pos_ablation_results)

# =========================================================
# 14. Hyperparameter sweeps
# =========================================================
if RUN_HPARAM_SWEEPS:
    for lr in LR_SWEEP:
        run_name = f"sweep_lr_{lr}".replace(".", "p")
        res = run_experiment(
            run_name=run_name,
            seq_len=MAIN_SEQ_LEN,
            d_model=MAIN_D_MODEL,
            num_heads=MAIN_NUM_HEADS,
            num_layers=MAIN_NUM_LAYERS,
            dropout=MAIN_DROPOUT,
            learning_rate=lr,
            weight_decay=MAIN_WEIGHT_DECAY,
            num_epochs=SWEEP_EPOCHS,
            use_positional_encoding=True,
        )
        all_results.append(res)

    for seq_len in SEQ_LEN_SWEEP:
        run_name = f"sweep_seq_{seq_len}"
        res = run_experiment(
            run_name=run_name,
            seq_len=seq_len,
            d_model=MAIN_D_MODEL,
            num_heads=MAIN_NUM_HEADS,
            num_layers=MAIN_NUM_LAYERS,
            dropout=MAIN_DROPOUT,
            learning_rate=MAIN_LR,
            weight_decay=MAIN_WEIGHT_DECAY,
            num_epochs=SWEEP_EPOCHS,
            use_positional_encoding=True,
        )
        all_results.append(res)

    for d_model in D_MODEL_SWEEP:
        run_name = f"sweep_dmodel_{d_model}"
        res = run_experiment(
            run_name=run_name,
            seq_len=MAIN_SEQ_LEN,
            d_model=d_model,
            num_heads=MAIN_NUM_HEADS,
            num_layers=MAIN_NUM_LAYERS,
            dropout=MAIN_DROPOUT,
            learning_rate=MAIN_LR,
            weight_decay=MAIN_WEIGHT_DECAY,
            num_epochs=SWEEP_EPOCHS,
            use_positional_encoding=True,
        )
        all_results.append(res)

# =========================================================
# 15. Summary outputs across all experiments
# =========================================================
summary_dir = os.path.join(OUTPUT_DIR, "summary")
os.makedirs(summary_dir, exist_ok=True)

# save csv
csv_path = os.path.join(summary_dir, "experiment_summary.csv")
fieldnames = list(all_results[0].keys())
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_results)

# bar plot: best val ppl
names = [r["run_name"] for r in all_results]
best_ppls = [r["best_val_ppl"] for r in all_results]

plt.figure(figsize=(12, 6))
plt.bar(range(len(names)), best_ppls)
plt.xticks(range(len(names)), names, rotation=45, ha="right")
plt.ylabel("Best Validation PPL")
plt.title("Best Validation Perplexity Across Experiments")
plt.tight_layout()
plt.savefig(os.path.join(summary_dir, "best_val_ppl_comparison.png"), dpi=200)
plt.close()

# bar plot: average epoch time
avg_times = [r["avg_epoch_time_sec"] for r in all_results]
plt.figure(figsize=(12, 6))
plt.bar(range(len(names)), avg_times)
plt.xticks(range(len(names)), names, rotation=45, ha="right")
plt.ylabel("Average Epoch Time (s)")
plt.title("Runtime Across Experiments")
plt.tight_layout()
plt.savefig(os.path.join(summary_dir, "runtime_comparison.png"), dpi=200)
plt.close()

# text summary to help answer reflection questions
summary_lines = []
summary_lines.append("Discussion & Reflection Summary")
summary_lines.append("================================")
summary_lines.append("")

main_res = next(r for r in all_results if r["run_name"] == "main")
summary_lines.append(f"Main run best validation perplexity: {main_res['best_val_ppl']:.4f}")
summary_lines.append(f"Main run best epoch: {main_res['best_epoch']}")
summary_lines.append("")

# positional encoding comparison
if RUN_POSITIONAL_ABLATION:
    no_pos_res = next(r for r in all_results if r["run_name"] == "no_positional_encoding")
    summary_lines.append("Role of positional encodings:")
    summary_lines.append(
        f"- Main run PPL: {main_res['best_val_ppl']:.4f}"
    )
    summary_lines.append(
        f"- No positional encoding PPL: {no_pos_res['best_val_ppl']:.4f}"
    )
    if no_pos_res["best_val_ppl"] > main_res["best_val_ppl"]:
        summary_lines.append(
            "- Removing positional encodings hurt performance, suggesting token order information matters."
        )
    else:
        summary_lines.append(
            "- In this limited ablation, removing positional encodings did not hurt performance."
        )
    summary_lines.append("")

# attention evolution
summary_lines.append("Attention evolution:")
summary_lines.append(
    "- Compare the saved attention_epoch_*.png files in the main run folder to see whether attention becomes sharper or more local over training."
)
summary_lines.append(
    f"- In the main run, diagonal attention mass ranged from {main_res['attention_diag_mass_min']:.4f} to {main_res['attention_diag_mass_max']:.4f}."
)
summary_lines.append(
    f"- In the main run, local attention mass (±2) ranged from {main_res['attention_local_mass_min']:.4f} to {main_res['attention_local_mass_max']:.4f}."
)
summary_lines.append(
    f"- In the main run, mean attention distance ranged from {main_res['attention_mean_distance_min']:.4f} to {main_res['attention_mean_distance_max']:.4f}."
)
summary_lines.append("")

# hyperparameter sweeps
if RUN_HPARAM_SWEEPS:
    summary_lines.append("Hyperparameter stability comparison:")
    lr_runs = [r for r in all_results if r["run_name"].startswith("sweep_lr_")]
    seq_runs = [r for r in all_results if r["run_name"].startswith("sweep_seq_")]
    dmodel_runs = [r for r in all_results if r["run_name"].startswith("sweep_dmodel_")]

    best_lr = min(lr_runs, key=lambda r: r["best_val_ppl"])
    best_seq = min(seq_runs, key=lambda r: r["best_val_ppl"])
    best_dmodel = min(dmodel_runs, key=lambda r: r["best_val_ppl"])

    summary_lines.append(
        f"- Best learning rate among tested values: {best_lr['learning_rate']} "
        f"(PPL {best_lr['best_val_ppl']:.4f})"
    )
    summary_lines.append(
        f"- Best context length among tested values: {best_seq['seq_len']} "
        f"(PPL {best_seq['best_val_ppl']:.4f})"
    )
    summary_lines.append(
        f"- Best model size among tested values: d_model={best_dmodel['d_model']} "
        f"(PPL {best_dmodel['best_val_ppl']:.4f})"
    )
    summary_lines.append(
        "- Use experiment_summary.csv and best_val_ppl_comparison.png to discuss which hyperparameters had the strongest effect on stability and validation performance."
    )
    summary_lines.append("")

summary_lines.append("Runtime and memory:")
summary_lines.append(
    f"- Main run total training time: {main_res['total_training_time_sec']:.2f} seconds."
)
summary_lines.append(
    f"- Main run average epoch time: {main_res['avg_epoch_time_sec']:.2f} seconds."
)
if main_res["max_peak_gpu_mem_mb"] is not None:
    summary_lines.append(
        f"- Main run peak GPU memory: {main_res['max_peak_gpu_mem_mb']:.2f} MB."
    )
summary_lines.append(
    "- The main bottlenecks are the O(seq_len^2) attention score matrices and the feed-forward expansion to 4*d_model."
)

save_text(os.path.join(summary_dir, "discussion_summary.txt"), "\n".join(summary_lines))

print("\nFinished. Key outputs:")
print(f"- Main run folder: {os.path.join(OUTPUT_DIR, 'main')}")
if RUN_POSITIONAL_ABLATION:
    print(f"- Positional ablation folder: {os.path.join(OUTPUT_DIR, 'no_positional_encoding')}")
print(f"- Summary CSV: {csv_path}")
print(f"- Discussion summary: {os.path.join(summary_dir, 'discussion_summary.txt')}")