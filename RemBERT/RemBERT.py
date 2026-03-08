# %% [code]
!pip uninstall -y transformers tokenizers huggingface_hub
!pip install transformers==4.41.2
!pip install tokenizers==0.19.1
!pip install huggingface-hub==0.23.0


# %% [code] {"execution":{"iopub.status.busy":"2025-11-19T09:23:48.399471Z","iopub.execute_input":"2025-11-19T09:23:48.399748Z","iopub.status.idle":"2025-11-19T09:28:21.088327Z","shell.execute_reply.started":"2025-11-19T09:23:48.399725Z","shell.execute_reply":"2025-11-19T09:28:21.087409Z"}}
# ============================================================
#   RemBERT NER Pipeline (Start)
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

# limit pandas output to avoid freezing
pd.set_option("display.max_rows", 30)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 120)

# ============================================================
# 1. TOKENIZER — REMBERT
# ============================================================

from transformers import AutoTokenizer

MODEL_NAME = "google/rembert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

BATCH_SIZE = 8
EPOCHS = 3
LR = 3e-5
PAD = "<PAD>"

# ============================================================
# 2. LOAD DATA
# ============================================================

TRAIN_CSV = Path("/kaggle/input/unlock-universal-language-with-the-lince-dataset/ner_hineng_train.csv")
TEST_CSV  = Path("/kaggle/input/unlock-universal-language-with-the-lince-dataset/ner_hineng_validation.csv")

def parse(cell):
    if isinstance(cell, list):
        return cell
    if not isinstance(cell, str):
        return []
    return re.findall(r"'(.*?)'", cell)

def load_sentences(csv_path):
    df = pd.read_csv(csv_path)
    sents = []
    for _, row in df.iterrows():
        tokens = parse(row["words"])
        langs  = parse(row["lid"])
        tags   = parse(row["ner"])
        L = min(len(tokens), len(langs), len(tags))
        if L == 0:
            continue
        sents.append({
            "tokens": tokens[:L],
            "langs": langs[:L],
            "tags": tags[:L]
        })
    return sents

train_sents = load_sentences(TRAIN_CSV)
test_sents  = load_sentences(TEST_CSV)

train_sents, dev_sents = train_test_split(train_sents, test_size=0.1, random_state=SEED)

print("train:", len(train_sents), "dev:", len(dev_sents), "test:", len(test_sents))

# ============================================================
# 3. TAG VOCAB
# ============================================================

class TagVocab:
    def __init__(self, tags, specials=[PAD]):
        counter = Counter(tags)
        self.itos = specials[:] + [t for t,_ in counter.most_common() if t not in specials]
        self.stoi = {w:i for i,w in enumerate(self.itos)}

    def idx(self, w): return self.stoi.get(w, 0)
    def __len__(self): return len(self.itos)

all_tags = [t for s in train_sents for t in s["tags"]]
tag_vocab = TagVocab(all_tags)

with open(OUTDIR/"tag_vocab.pkl","wb") as f:
    pickle.dump({"itos":tag_vocab.itos,"stoi":tag_vocab.stoi}, f)

print("Tag vocab size:", len(tag_vocab))

# ============================================================
# 4. DATASET + COLLATE FN
# ============================================================

class NERDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        words = [w.lower() for w in s["tokens"]]
        tag_ids = torch.tensor([tag_vocab.idx(t) for t in s["tags"]], dtype=torch.long)
        return words, tag_ids, s["langs"], s["tokens"], s["tags"]

def make_collate(tokenizer):
    def fn(batch):
        words_list, tag_ids_list, langs_list, raw_tok_list, raw_tag_list = zip(*batch)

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
        word_ids_all = []

        for b in range(B):
            word_ids = enc.word_ids(batch_index=b)
            word_ids_all.append(word_ids)
            gold = tag_ids_list[b]

            for ts, wid in enumerate(word_ids):
                if wid is not None and wid < len(gold):
                    labels[b, ts] = gold[wid].item()

        return input_ids, attn, labels, word_ids_all, langs_list, raw_tok_list, raw_tag_list

    return fn

def build_loader(sents, shuffle):
    return DataLoader(
        NERDataset(sents),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=make_collate(tokenizer)
    )

train_loader = build_loader(train_sents, True)
dev_loader   = build_loader(dev_sents, False)
test_loader  = build_loader(test_sents, False)

# ============================================================
# 5. REMBERT MODEL
# ============================================================

from transformers import AutoModel, AdamW

class RemBERT_NER(nn.Module):
    def __init__(self, tag_size):
        super().__init__()
        self.rembert = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.rembert.config.hidden_size   # 1152 dimension
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(hidden, tag_size)

    def forward(self, input_ids, attention_mask):
        out = self.rembert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        seq = out.last_hidden_state
        seq = self.dropout(seq)
        logits = self.fc(seq)
        return logits, seq       # seq used for drift

model = RemBERT_NER(len(tag_vocab)).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=-100)

# ============================================================
# 6. TRAIN + EVAL
# ============================================================

def train_epoch():
    model.train()
    tot = 0
    for ids, attn, labels, _, _, _, _ in train_loader:
        ids = ids.to(DEVICE)
        attn = attn.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits, _ = model(ids, attn)
        loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss.backward()
        optimizer.step()
        tot += loss.item()
    return tot / len(train_loader)

@torch.no_grad()
def evaluate(loader):
    model.eval()
    GOLD = []
    PRED = []
    HID = []
    META = []

    for ids, attn, labels, word_ids_all, langs_list, raw_tok_list, raw_tag_list in loader:
        ids = ids.to(DEVICE)
        attn = attn.to(DEVICE)

        logits, hidden = model(ids, attn)
        preds = logits.argmax(-1).cpu()

        B, T = preds.shape

        for b in range(B):
            wids = word_ids_all[b]
            for ts, wid in enumerate(wids):
                if wid is None:
                    continue
                if wid >= len(raw_tok_list[b]):
                    continue

                gold = tag_vocab.idx(raw_tag_list[b][wid])
                pred = preds[b, ts].item()

                GOLD.append(gold)
                PRED.append(pred)
                HID.append(hidden[b, ts].cpu().numpy())
                META.append((langs_list[b][wid], raw_tok_list[b][wid]))

    return np.array(GOLD), np.array(PRED), np.stack(HID), META


# ============================================================
# 7. RUN TRAINING
# ============================================================

for ep in range(1, EPOCHS+1):
    loss = train_epoch()
    GOLD, PRED, HID, META = evaluate(dev_loader)
    acc = (GOLD == PRED).mean()
    print(f"Epoch {ep}: loss={loss:.4f}, dev acc={acc:.4f}")

GOLD, PRED, HID, META = evaluate(test_loader)
print("TEST ACC:", (GOLD == PRED).mean())

# ============================================================
# 8. DRIFT + ERROR ANALYSIS
# ============================================================

df = pd.DataFrame(META, columns=["lang","token"])
df["gold_id"] = GOLD
df["pred_id"] = PRED
df["correct"] = (df["gold_id"] == df["pred_id"]).astype(int)

emb_dict = (
    df.assign(vec=list(HID))
      .groupby(["token","lang"])["vec"]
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
    drift = 1 - dot / (np.linalg.norm(v[0])*np.linalg.norm(v[1]) + 1e-10)
    rows.append({"token":tok,"drift":drift})

drift_df = pd.DataFrame(rows)
drift_df.to_csv(OUTDIR/"drift_scores.csv", index=False)

err_df = (
    df.groupby("token")["correct"]
      .apply(lambda x:1-x.mean())
      .reset_index(name="error_rate")
)
err_df.to_csv(OUTDIR/"token_error_rates.csv", index=False)

merged = pd.merge(drift_df, err_df, on="token", how="inner")
merged.to_csv(OUTDIR/"drift_vs_error.csv", index=False)

# ============================================================
# 9. SAVE PREDICTIONS
# ============================================================

pred_df = pd.DataFrame({
    "token":[t for (_,t) in META],
    "gold":[tag_vocab.itos[g] for g in GOLD],
    "pred":[tag_vocab.itos[p] for p in PRED]
})
pred_df["correct"] = (pred_df["gold"] == pred_df["pred"]).astype(int)
pred_df.to_csv(OUTDIR/"predicted_ner.csv", index=False)

# ============================================================
# 10. ZIP SAFE FILES ONLY
# ============================================================

import zipfile

files = [
    "predicted_ner.csv",
    "drift_scores.csv",
    "token_error_rates.csv",
    "drift_vs_error.csv",
    "tag_vocab.pkl"
]

with zipfile.ZipFile("/kaggle/working/output_files.zip","w") as z:
    for f in files:
        p = OUTDIR/f
        if p.exists():
            z.write(p, arcname=f)

print("DONE.")


# %% [code]
