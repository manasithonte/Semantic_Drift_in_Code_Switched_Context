#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: notebook.ipynb
Conversion Date: 2025-12-08T01:30:23.253Z
"""

# ---------------------------
# Install Dependencies
# ---------------------------
!pip install transformers==4.41.2
!pip install sentencepiece
!pip install protobuf==3.20.*


# Block 1 — Install dependencies
!pip install transformers==4.41.2

# Block 2 — Imports and setup
import re, pickle, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForTokenClassification

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTDIR = Path("/kaggle/working"); OUTDIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

MODEL_NAME = "bert-base-multilingual-cased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 3e-5
MIN_COUNT = 3
PAD = "<PAD>"

# Block 3 — Paths
TRAIN_CSV = Path("/kaggle/input/spaeng-data/ner_spaeng_train.csv")
TEST_CSV  = Path("/kaggle/input/spaeng-data/ner_spaeng_validation.csv")
print("TRAIN:", TRAIN_CSV)
print("TEST :", TEST_CSV)

# Block 4 — Optional directory check
import os
for root, dirs, files in os.walk("/kaggle/input"):
    print(root, files)

# Block 5 — Load CSVs
def parse_list_column(cell):
    if isinstance(cell, list): return cell
    if not isinstance(cell, str): return []
    return re.findall(r"'(.*?)'", cell)

def build_sentences_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    required = {'idx','words','lid','ner'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    sents = []
    for _, row in df.iterrows():
        try: idx = int(row['idx'])
        except: continue
        tokens = parse_list_column(row['words'])
        langs  = parse_list_column(row['lid'])
        tags   = parse_list_column(row['ner'])
        L = min(len(tokens), len(langs), len(tags))
        if L == 0: continue
        sents.append({
            "idx": idx,
            "tokens": tokens[:L],
            "langs":  langs[:L],
            "tags":   tags[:L]
        })
    return sents

def sentence_is_codeswitched(langs):
    main = [l for l in langs if l in ("lang1","lang2")]
    return len(set(main)) >= 2

def normalize_token(tok): 
    return (tok or "").lower()

train_sents = build_sentences_from_csv(TRAIN_CSV)
test_sents  = build_sentences_from_csv(TEST_CSV)
train_sents, dev_sents = train_test_split(train_sents, test_size=0.1, random_state=SEED)
print(f"train={len(train_sents)} dev={len(dev_sents)} test={len(test_sents)}")

# Block 6 — Tag vocab
class TagVocab:
    def __init__(self, tags, specials=None):
        counter = Counter(tags)
        self.itos = list(specials) if specials else []
        for w,_ in counter.most_common():
            if w not in self.itos:
                self.itos.append(w)
        self.stoi = {w:i for i,w in enumerate(self.itos)}
    def __len__(self): return len(self.itos)
    def idx(self, w): return self.stoi.get(w, 0)

all_tags = [t for s in train_sents for t in s["tags"]]
tag_vocab = TagVocab(all_tags, specials=[PAD])

with open(OUTDIR / "tag_vocab.pkl", "wb") as f:
    pickle.dump({"itos": tag_vocab.itos, "stoi": tag_vocab.stoi}, f)

# Block 7 — Dataset + Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

class NERDataset(Dataset):
    def __init__(self, sents, tag_vocab):
        self.samples = sents
        self.tag_vocab = tag_vocab

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        word_tokens = [(t or "").lower() for t in s["tokens"]]
        tag_ids = torch.tensor([self.tag_vocab.idx(t) for t in s["tags"]], dtype=torch.long)
        return word_tokens, tag_ids, s["langs"], s["tokens"], s["tags"]

def make_collate_fn(tokenizer):
    def collate_batch(batch):
        word_tokens_list, tag_ids_list, langs_list, raw_tokens_list, raw_tags_list = zip(*batch)
        enc = tokenizer(list(word_tokens_list), is_split_into_words=True, padding=True, return_tensors="pt")
        input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
        B, T = input_ids.shape

        labels = torch.full((B, T), -100, dtype=torch.long)
        label_mask = torch.zeros((B, T), dtype=torch.bool)
        word_ids_per_ex = []

        for b in range(B):
            word_ids = enc.word_ids(batch_index=b)
            word_ids_per_ex.append(word_ids)
            gold = tag_ids_list[b]
            for t_sub, wid in enumerate(word_ids):
                if wid is not None and wid < len(gold):
                    labels[b, t_sub] = gold[wid].item()
                    label_mask[b, t_sub] = True

        return input_ids, attention_mask, labels, label_mask, langs_list, raw_tokens_list, raw_tags_list, word_ids_per_ex
    return collate_batch

def build_loader(sents, shuffle):
    return DataLoader(
        NERDataset(sents, tag_vocab),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=make_collate_fn(tokenizer)
    )

train_loader = build_loader(train_sents, True)
dev_loader   = build_loader(dev_sents, False)
test_loader  = build_loader(test_sents, False)

# Block 8 — Model + training
from transformers import AutoModel
from torch.optim import AdamW

class NerModel(nn.Module):
    def __init__(self, tag_size):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, tag_size)

    def forward(self, input_ids, attention_mask):
        out = self.transformer(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        seq_output = self.dropout(out.last_hidden_state)
        logits = self.fc(seq_output)
        return logits, seq_output

model = NerModel(len(tag_vocab)).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=-100)

def train_epoch(model, loader):
    model.train()
    total = 0
    for input_ids, attn, labels, _, _, _, _, _ in loader:
        input_ids, attn, labels = input_ids.to(DEVICE), attn.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(input_ids, attn)
        loss = criterion(logits.view(-1, logits.shape[-1]), labels.view(-1))
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    gold_all, pred_all, hidden_all, meta_all = [], [], [], []

    for input_ids, attn, labels, label_mask, langs, raw_tokens, raw_tags, word_ids_per_ex in loader:
        input_ids, attn = input_ids.to(DEVICE), attn.to(DEVICE)
        logits, hidden = model(input_ids, attn)
        preds = logits.argmax(-1).cpu()
        B, T = preds.shape

        for b in range(B):
            word_ids = word_ids_per_ex[b]
            for t_tok, w_idx in enumerate(word_ids):
                if w_idx is None or w_idx >= len(raw_tokens[b]): continue
                gold_id = tag_vocab.idx(raw_tags[b][w_idx])
                pred_id = preds[b, t_tok].item()
                gold_all.append(gold_id)
                pred_all.append(pred_id)
                hidden_all.append(hidden[b, t_tok].detach().cpu().numpy())
                meta_all.append((langs[b][w_idx], raw_tokens[b][w_idx]))

    return np.array(gold_all), np.array(pred_all), np.stack(hidden_all), meta_all

print("Training...")
for ep in range(1, EPOCHS+1):
    tr = train_epoch(model, train_loader)
    GOLD, PRED, HIDDEN, META = evaluate(model, dev_loader)
    acc = (GOLD == PRED).mean()
    print(f"Epoch {ep} | Loss={tr:.4f} | Dev Acc={acc:.4f}")

print("Testing...")
GOLD, PRED, HIDDEN, META = evaluate(model, test_loader)
print("Test accuracy:", (GOLD == PRED).mean())

# Block 9 — Drift and error analysis
from sklearn.metrics.pairwise import cosine_similarity

df = pd.DataFrame(META, columns=["lang", "token"])
df["gold_id"] = GOLD
df["pred_id"] = PRED
df["gold_tag"] = [tag_vocab.itos[g] for g in GOLD]
df["pred_tag"] = [tag_vocab.itos[p] for p in PRED]
df["correct"]  = (df["gold_tag"] == df["pred_tag"]).astype(int)

H = np.stack(HIDDEN)
emb_dict = (
    df.assign(vec=list(H))
      .groupby(["token","lang"])["vec"]
      .apply(lambda v: np.mean(np.stack(v), axis=0))
)

print("Computing drift...")
rows = []
for token in sorted(df["token"].unique()):
    if token not in emb_dict.index: continue
    langs = emb_dict.loc[token].index
    if len(langs) < 2: continue
    vecs = [emb_dict.loc[token,l] for l in langs]
    drift = 1 - cosine_similarity([vecs[0]], [vecs[1]])[0,0]
    rows.append({"token": token, "drift": drift})

drift_df = pd.DataFrame(rows).sort_values("drift", ascending=False)
drift_df.to_csv(OUTDIR / "drift_scores.csv", index=False)

err_df = (
    df.groupby("token")["correct"]
      .apply(lambda x: 1 - x.mean())
      .reset_index(name="error_rate")
)
err_df.to_csv(OUTDIR / "token_error_rates.csv", index=False)

merged = pd.merge(drift_df, err_df, on="token", how="inner")
merged["drift_z"] = (merged["drift"] - merged["drift"].mean()) / merged["drift"].std()
merged["error_z"] = (merged["error_rate"] - merged["error_rate"].mean()) / merged["error_rate"].std()
merged.to_csv(OUTDIR / "drift_vs_error.csv", index=False)

corr = merged["drift"].corr(merged["error_rate"])
plt.scatter(merged["drift"], merged["error_rate"], alpha=0.6)
plt.xlabel("Drift")
plt.ylabel("Error")
plt.title(f"Drift vs Error (corr={corr:.3f})")
plt.grid(True)
plt.show()

print("Correlation:", corr)

# Block 10 — Save predictions
pred_df = pd.DataFrame({
    "token": [t for (_, t) in META],
    "gold_tag": [tag_vocab.itos[g] for g in GOLD],
    "pred_tag": [tag_vocab.itos[p] for p in PRED],
})
pred_df["is_correct"] = (pred_df["gold_tag"] == pred_df["pred_tag"]).astype(int)
pred_df.to_csv(OUTDIR / "predicted_ner.csv", index=False)

print("Prediction accuracy:", pred_df["is_correct"].mean())
display(pred_df.head(10))
display(pred_df)

# Block 12 — Zip outputs
!zip -r /kaggle/working/output_files.zip /kaggle/working/*

# Block 13 — Download link
from IPython.display import FileLink
FileLink('/kaggle/working/output_files.zip')


# **HINDI-ENG Dataset**


# Block 1 — Install dependencies
!pip install transformers==4.41.2

# Block 2 — Setup and imports
import re, pickle, warnings
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForTokenClassification

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTDIR = Path("/kaggle/working/hineng"); OUTDIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED); 
torch.manual_seed(SEED)

MODEL_NAME = "bert-base-multilingual-cased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 3e-5
MIN_COUNT = 3
PAD = "<PAD>"

# Block 3 — Dataset paths
TRAIN_CSV = Path("/kaggle/input/hin-eng-data/ner_hineng_train.csv")
TEST_CSV  = Path("/kaggle/input/hin-eng-data/ner_hineng_validation.csv")

print("TRAIN:", TRAIN_CSV)
print("TEST :", TEST_CSV)

# Block 4 — Optional: list input files
import os
for root, dirs, files in os.walk("/kaggle/input"):
    print(root, files)

# Block 5 — Load CSVs and format sentences
def parse_list_column(cell):
    if isinstance(cell, list): 
        return cell
    if not isinstance(cell, str): 
        return []
    return re.findall(r"'(.*?)'", cell)

def build_sentences_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    required = {'idx','words','lid','ner'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    sents = []
    for _, row in df.iterrows():
        try:
            idx = int(row['idx'])
        except:
            continue
        tokens = parse_list_column(row['words'])
        langs  = parse_list_column(row['lid'])
        tags   = parse_list_column(row['ner'])
        L = min(len(tokens), len(langs), len(tags))
        if L == 0:
            continue
        sents.append({
            "idx": idx,
            "tokens": tokens[:L],
            "langs": langs[:L],
            "tags": tags[:L]
        })
    return sents

def normalize_token(tok):
    return (tok or "").lower()

train_sents = build_sentences_from_csv(TRAIN_CSV)
test_sents  = build_sentences_from_csv(TEST_CSV)
train_sents, dev_sents = train_test_split(train_sents, test_size=0.1, random_state=SEED)

print(f"train={len(train_sents)}  dev={len(dev_sents)}  test={len(test_sents)}")

# Block 6 — Tag vocabulary
class TagVocab:
    def __init__(self, tags, specials=None):
        counter = Counter(tags)
        self.itos = list(specials) if specials else []
        for w,_ in counter.most_common():
            if w not in self.itos:
                self.itos.append(w)
        self.stoi = {w:i for i,w in enumerate(self.itos)}

    def __len__(self): return len(self.itos)
    def idx(self, w): return self.stoi.get(w, 0)

all_tags = [t for s in train_sents for t in s["tags"]]
tag_vocab = TagVocab(all_tags, specials=[PAD])

with open(OUTDIR / "tag_vocab.pkl", "wb") as f:
    pickle.dump({"itos": tag_vocab.itos, "stoi": tag_vocab.stoi}, f)

print("Tag vocab size:", len(tag_vocab))

# Block 7 — Tokenizer, dataset, collate
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

class NERDataset(Dataset):
    def __init__(self, sentences, tag_vocab):
        self.samples = sentences
        self.tag_vocab = tag_vocab

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        word_tokens = [(t or "").lower() for t in s["tokens"]]
        tag_ids = torch.tensor([self.tag_vocab.idx(t) for t in s["tags"]], dtype=torch.long)
        return word_tokens, tag_ids, s["langs"], s["tokens"], s["tags"]

def make_collate_fn(tokenizer):
    def collate_batch(batch):
        word_tokens_list, tag_ids_list, langs_list, raw_tokens_list, raw_tags_list = zip(*batch)

        enc = tokenizer(
            list(word_tokens_list),
            is_split_into_words=True,
            padding=True,
            return_tensors="pt"
        )

        input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
        B, T_sub = input_ids.shape

        labels = torch.full((B, T_sub), -100, dtype=torch.long)
        label_mask = torch.zeros((B, T_sub), dtype=torch.bool)
        word_ids_per_ex = []

        for b in range(B):
            word_ids = enc.word_ids(batch_index=b)
            word_ids_per_ex.append(word_ids)
            gold = tag_ids_list[b]
            for t_sub, wid in enumerate(word_ids):
                if wid is not None and wid < len(gold):
                    labels[b, t_sub] = gold[wid].item()
                    label_mask[b, t_sub] = True

        return input_ids, attention_mask, labels, label_mask, langs_list, raw_tokens_list, raw_tags_list, word_ids_per_ex
    return collate_batch

def build_loader(sents, shuffle):
    return DataLoader(
        NERDataset(sents, tag_vocab),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=make_collate_fn(tokenizer)
    )

train_loader = build_loader(train_sents, True)
dev_loader   = build_loader(dev_sents, False)
test_loader  = build_loader(test_sents, False)

print("Data loaders ready.")

# Block 8 — Model + training
from transformers import AutoModel
from torch.optim import AdamW

class NerModel(nn.Module):
    def __init__(self, tag_size):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, tag_size)

    def forward(self, input_ids, attention_mask):
        out = self.transformer(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        seq_output = self.dropout(out.last_hidden_state)
        logits = self.fc(seq_output)
        return logits, seq_output

model = NerModel(len(tag_vocab)).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=-100)

def train_epoch(model, loader):
    model.train()
    total_loss = 0
    for input_ids, attn, labels, _, _, _, _, _ in loader:
        input_ids, attn, labels = input_ids.to(DEVICE), attn.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(input_ids, attn)
        loss = criterion(logits.view(-1, logits.shape[-1]), labels.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    gold_all, pred_all, hidden_all, meta_all = [], [], [], []

    for input_ids, attn, labels, label_mask, langs, raw_tokens, raw_tags, word_ids_per_ex in loader:
        input_ids, attn = input_ids.to(DEVICE), attn.to(DEVICE)
        logits, hidden = model(input_ids, attn)
        preds = logits.argmax(-1).cpu()
        B, T = preds.shape

        for b in range(B):
            word_ids = word_ids_per_ex[b]
            for t_tok, w_idx in enumerate(word_ids):
                if w_idx is None or w_idx >= len(raw_tokens[b]):
                    continue
                gold_id = tag_vocab.idx(raw_tags[b][w_idx])
                pred_id = preds[b, t_tok].item()
                gold_all.append(gold_id)
                pred_all.append(pred_id)
                hidden_all.append(hidden[b, t_tok].detach().cpu().numpy())
                meta_all.append((langs[b][w_idx], raw_tokens[b][w_idx]))

    return np.array(gold_all), np.array(pred_all), np.stack(hidden_all), meta_all

print("Training...")
for ep in range(1, EPOCHS+1):
    tr = train_epoch(model, train_loader)
    GOLD, PRED, HIDDEN, META = evaluate(model, dev_loader)
    acc = (GOLD == PRED).mean()
    print(f"Epoch {ep} | Loss={tr:.4f} | Dev Acc={acc:.4f}")

print("Testing...")
GOLD, PRED, HIDDEN, META = evaluate(model, test_loader)
print("Test accuracy:", (GOLD == PRED).mean())

# Block 9 — Drift and error analysis
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

df = pd.DataFrame(META, columns=["lang", "token"])
df["gold_id"] = GOLD
df["pred_id"] = PRED
df["gold_tag"] = [tag_vocab.itos[g] for g in GOLD]
df["pred_tag"] = [tag_vocab.itos[p] for p in PRED]
df["correct"]  = (df["gold_tag"] == df["pred_tag"]).astype(int)

H = np.stack(HIDDEN)
emb_dict = (
    df.assign(vec=list(H))
      .groupby(["token","lang"])["vec"]
      .apply(lambda v: np.mean(np.stack(v), axis=0))
)

print("Computing drift...")
rows = []
for token in tqdm(sorted(df["token"].unique())):
    if token not in emb_dict.index:
        continue
    langs = emb_dict.loc[token].index
    if len(langs) < 2:
        continue
    vecs = [emb_dict.loc[token, l] for l in langs]
    drift = 1 - cosine_similarity([vecs[0]], [vecs[1]])[0,0]
    rows.append({"token": token, "drift": drift})

drift_df = pd.DataFrame(rows)
drift_df.to_csv(OUTDIR / "drift_scores.csv", index=False)

err_df = (
    df.groupby("token")["correct"]
      .apply(lambda x: 1 - x.mean())
      .reset_index(name="error_rate")
)
err_df.to_csv(OUTDIR / "token_error_rates.csv", index=False)

merged = pd.merge(drift_df, err_df, on="token")
merged["drift_z"] = (merged["drift"] - merged["drift"].mean()) / merged["drift"].std()
merged["error_z"] = (merged["error_rate"] - merged["error_rate"].mean()) / merged["error_rate"].std()
merged.to_csv(OUTDIR / "drift_vs_error.csv", index=False)

corr = merged["drift"].corr(merged["error_rate"])
plt.scatter(merged["drift"], merged["error_rate"], alpha=0.6)
plt.xlabel("Drift")
plt.ylabel("Error rate")
plt.title(f"Drift vs Error (corr={corr:.3f})")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTDIR / "drift_vs_error_scatter.png", dpi=200)
plt.show()

print("Correlation:", corr)
print("Saved drift and error CSVs.")

# Block 10 — Save predictions
pred_df = pd.DataFrame({
    "token": [t for (_, t) in META],
    "gold_tag": [tag_vocab.itos[g] for g in GOLD],
    "pred_tag": [tag_vocab.itos[p] for p in PRED],
})
pred_df["is_correct"] = (pred_df["gold_tag"] == pred_df["pred_tag"]).astype(int)
pred_df.to_csv(OUTDIR / "predicted_ner.csv", index=False)
print("Prediction accuracy:", pred_df["is_correct"].mean())

from IPython.display import display
display(pred_df.head(10))
display(pred_df)

# Block 12 — Zip outputs
!zip -r /kaggle/working/hineng_output_files.zip /kaggle/working/hineng

# Block 13 — Download link
from IPython.display import FileLink
FileLink('/kaggle/working/hineng_output_files.zip')