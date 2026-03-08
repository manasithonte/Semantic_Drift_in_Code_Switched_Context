# %% [code]
!pip uninstall -y transformers tokenizers huggingface_hub
!pip install transformers==4.41.2
!pip install tokenizers==0.19.1
!pip install huggingface-hub==0.23.0

# %% [code] {"execution":{"iopub.status.busy":"2025-11-19T07:05:21.450170Z","iopub.execute_input":"2025-11-19T07:05:21.450426Z","iopub.status.idle":"2025-11-19T07:05:24.127329Z","shell.execute_reply.started":"2025-11-19T07:05:21.450405Z","shell.execute_reply":"2025-11-19T07:05:24.126734Z"}}
from transformers import BertTokenizerFast
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
print("Tokenizer loaded!")


# %% [code] {"execution":{"iopub.status.busy":"2025-11-19T07:11:41.224963Z","iopub.execute_input":"2025-11-19T07:11:41.225513Z","iopub.status.idle":"2025-11-19T07:11:47.486626Z","shell.execute_reply.started":"2025-11-19T07:11:41.225486Z","shell.execute_reply":"2025-11-19T07:11:47.486023Z"}}
# ============================================================
#   Clean & Optimized NER with BiLSTM (Subword IDs)
# ============================================================

import re
import pickle
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTDIR = Path("/kaggle/working")
OUTDIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Limit pandas printing (prevent massive output)
pd.set_option("display.max_rows", 20)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)
pd.set_option("display.max_colwidth", 50)

# ============================================================
# 1. Tokenizer
# ============================================================

from transformers import BertTokenizerFast
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

BATCH_SIZE = 16
EPOCHS = 3
LR = 1e-3
PAD = "<PAD>"


# ============================================================
# 2. Load Data
# ============================================================

# TRAIN_CSV = Path("/kaggle/input/unlock-universal-language-with-the-lince-dataset/ner_spaeng_train.csv")
# TEST_CSV  = Path("/kaggle/input/unlock-universal-language-with-the-lince-dataset/ner_spaeng_validation.csv")

TRAIN_CSV = Path("/kaggle/input/unlock-universal-language-with-the-lince-dataset/ner_hineng_train.csv")
TEST_CSV  = Path("/kaggle/input/unlock-universal-language-with-the-lince-dataset/ner_hineng_validation.csv")

def parse_list_column(cell):
    if isinstance(cell, list):
        return cell
    if not isinstance(cell, str):
        return []
    return re.findall(r"'(.*?)'", cell)

def build_sentences_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    out = []
    for _, row in df.iterrows():
        tokens = parse_list_column(row["words"])
        langs  = parse_list_column(row["lid"])
        tags   = parse_list_column(row["ner"])
        L = min(len(tokens), len(langs), len(tags))
        if L == 0:
            continue
        out.append({
            "tokens": tokens[:L],
            "langs": langs[:L],
            "tags": tags[:L]
        })
    return out

train_sents = build_sentences_from_csv(TRAIN_CSV)
test_sents  = build_sentences_from_csv(TEST_CSV)
train_sents, dev_sents = train_test_split(train_sents, test_size=0.1, random_state=SEED)

print("Loaded sentences → train:", len(train_sents), "dev:", len(dev_sents), "test:", len(test_sents))


# ============================================================
# 3. Tag Vocabulary
# ============================================================

class TagVocab:
    def __init__(self, tags, specials=[PAD]):
        counter = Counter(tags)
        self.itos = specials[:] + [t for t, _ in counter.most_common() if t not in specials]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def idx(self, w):
        return self.stoi.get(w, 0)

    def __len__(self):
        return len(self.itos)

all_tags = [t for s in train_sents for t in s["tags"]]
tag_vocab = TagVocab(all_tags)

with open(OUTDIR/"tag_vocab.pkl", "wb") as f:
    pickle.dump({"itos": tag_vocab.itos, "stoi": tag_vocab.stoi}, f)

print("Tag vocab size:", len(tag_vocab))


# ============================================================
# 4. Dataset + Collate
# ============================================================

class NERDataset(Dataset):
    def __init__(self, samples, tag_vocab):
        self.samples = samples
        self.tag_vocab = tag_vocab

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        words = [w.lower() for w in s["tokens"]]
        tags = torch.tensor([self.tag_vocab.idx(t) for t in s["tags"]], dtype=torch.long)
        return words, tags, s["langs"], s["tokens"], s["tags"]

def make_collate_fn(tokenizer):
    def collate(batch):
        words_list, tag_ids_list, langs_list, raw_tokens_list, raw_tags_list = zip(*batch)

        enc = tokenizer(
            list(words_list),
            is_split_into_words=True,
            padding=True,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        B, Tsub = input_ids.shape

        labels = torch.full((B, Tsub), -100, dtype=torch.long)
        word_ids_per_ex = []

        for b in range(B):
            word_ids = enc.word_ids(batch_index=b)
            word_ids_per_ex.append(word_ids)
            gold = tag_ids_list[b]
            for t_sub, wid in enumerate(word_ids):
                if wid is not None and wid < len(gold):
                    labels[b, t_sub] = gold[wid].item()

        return input_ids, attn, labels, word_ids_per_ex, langs_list, raw_tokens_list, raw_tags_list

    return collate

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


# ============================================================
# 5. BiLSTM Model
# ============================================================

class BiLSTM_NER(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, tag_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(
            emb_dim, hidden_dim,
            bidirectional=True,
            batch_first=True
        )
        self.dropout = nn.Dropout(0.25)
        self.fc = nn.Linear(hidden_dim * 2, tag_size)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        h, _ = self.lstm(x)
        h = self.dropout(h)
        logits = self.fc(h)
        return logits, h

VOCAB_SIZE = tokenizer.vocab_size
model = BiLSTM_NER(VOCAB_SIZE, 256, 256, len(tag_vocab)).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=-100)


# ============================================================
# 6. Training + Eval
# ============================================================

def train_epoch():
    model.train()
    tot = 0
    for input_ids, attn, labels, _, _, _, _ in train_loader:
        input_ids = input_ids.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits, _ = model(input_ids)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        loss.backward()
        optimizer.step()
        tot += loss.item()
    return tot / len(train_loader)

@torch.no_grad()
def evaluate(loader):
    model.eval()
    gold_all = []
    pred_all = []
    hidden_all = []
    meta_all = []

    for input_ids, attn, labels, word_ids_per_ex, langs_list, raw_tokens_list, raw_tags_list in loader:
        input_ids = input_ids.to(DEVICE)

        logits, h = model(input_ids)
        preds = logits.argmax(-1).cpu()

        B, T = preds.shape
        for b in range(B):
            wids = word_ids_per_ex[b]
            for t_sub, w_idx in enumerate(wids):
                if w_idx is None:
                    continue
                if w_idx >= len(raw_tokens_list[b]):
                    continue

                gold_id = tag_vocab.idx(raw_tags_list[b][w_idx])
                pred_id = preds[b, t_sub].item()

                gold_all.append(gold_id)
                pred_all.append(pred_id)
                hidden_all.append(h[b, t_sub].cpu().numpy())
                meta_all.append((langs_list[b][w_idx], raw_tokens_list[b][w_idx]))

    return np.array(gold_all), np.array(pred_all), np.stack(hidden_all), meta_all


# ============================================================
# 7. Train
# ============================================================

for ep in range(1, EPOCHS+1):
    tr = train_epoch()
    GOLD, PRED, HIDDEN, META = evaluate(dev_loader)
    acc = (GOLD == PRED).mean()
    print(f"Epoch {ep} | Loss={tr:.4f} | Dev Acc={acc:.4f}")

GOLD, PRED, HIDDEN, META = evaluate(test_loader)
print("Test Accuracy:", (GOLD == PRED).mean())


# ============================================================
# 8. Drift (optimized)
# ============================================================

df = pd.DataFrame(META, columns=["lang","token"])
df["gold_id"] = GOLD
df["pred_id"] = PRED
df["correct"] = (df["gold_id"] == df["pred_id"]).astype(int)

# mean embedding per token × lang
emb_dict = (
    df.assign(vec=list(HIDDEN))
      .groupby(["token", "lang"])["vec"]
      .apply(lambda v: np.mean(np.stack(v), axis=0))
)

rows = []
for tok in df["token"].unique():
    if tok not in emb_dict.index:
        continue
    langs = emb_dict.loc[tok].index
    if len(langs) < 2:
        continue

    v = np.stack([emb_dict.loc[tok, l] for l in langs])
    dot = np.dot(v[0], v[1])
    n1 = np.linalg.norm(v[0])
    n2 = np.linalg.norm(v[1])
    drift = 1 - dot/(n1*n2 + 1e-10)

    rows.append({"token": tok, "drift": drift})

drift_df = pd.DataFrame(rows)
drift_df.to_csv(OUTDIR/"drift_scores.csv", index=False)

err_df = (
    df.groupby("token")["correct"]
      .apply(lambda x: 1-x.mean())
      .reset_index(name="error_rate")
)
err_df.to_csv(OUTDIR/"token_error_rates.csv", index=False)

merged = pd.merge(drift_df, err_df, on="token", how="inner")
merged.to_csv(OUTDIR/"drift_vs_error.csv", index=False)


# ============================================================
# 9. Save predictions
# ============================================================

pred_df = pd.DataFrame({
    "token":[t for (_, t) in META],
    "gold":[tag_vocab.itos[g] for g in GOLD],
    "pred":[tag_vocab.itos[p] for p in PRED],
})
pred_df["correct"] = (pred_df["gold"] == pred_df["pred"]).astype(int)
pred_df.to_csv(OUTDIR/"predicted_ner.csv", index=False)


# ============================================================
# 10. Zip ONLY the small files (safe)
# ============================================================

import zipfile

files = [
    "predicted_ner.csv",
    "drift_scores.csv",
    "token_error_rates.csv",
    "drift_vs_error.csv",
    "tag_vocab.pkl"
]

with zipfile.ZipFile("/kaggle/working/output_files.zip", "w") as z:
    for f in files:
        p = OUTDIR/f
        if p.exists():
            z.write(p, arcname=f)

print("DONE.")


# %% [code]


# %% [code]
