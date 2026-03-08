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
from pathlib import Path
import os
from transformers import AutoTokenizer
from transformers import AutoModel, AdamW
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTDIR = Path("./outputs_hineng"); OUTDIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

MODEL_NAME = "xlm-roberta-base"   
BATCH_SIZE = 8                            
EPOCHS = 3
LR = 3e-5                                 
MIN_COUNT = 3
PAD = "<PAD>"


BASE_DIR = Path("/Users/ankita/Documents/USC 4th Semester/Project/project")

TRAIN_CSV = BASE_DIR / "ner_hineng_train.csv"
TEST_CSV  = BASE_DIR / "ner_hineng_validation.csv" 

print("Paths set successfully.")
print("TRAIN:", TRAIN_CSV)
print("TEST :", TEST_CSV)


for root, dirs, files in os.walk("/kaggle/input"):
    print(root, files)



def parse_list_column(cell):
    if isinstance(cell, list):
        return cell
    if not isinstance(cell, str):
        return []
    return re.findall(r"'(.*?)'", cell)

def build_sentences_from_csv(csv_path: Path):
    df = pd.read_csv(csv_path)
    required = {'idx','words','lid','ner'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    sents = []
    for _, row in df.iterrows():
        try:
            idx = int(row['idx'])
        except Exception:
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

print(f"Loaded sentences → train={len(train_sents)}  dev={len(dev_sents)}  test={len(test_sents)}")




class TagVocab:
    def __init__(self, tags, specials=None):
        counter = Counter(tags)
        self.itos = []
        if specials:
            self.itos.extend(list(specials))
        for w, _ in counter.most_common():
            if w not in self.itos:
                self.itos.append(w)
        self.stoi = {w:i for i,w in enumerate(self.itos)}
    def __len__(self): return len(self.itos)
    def idx(self, w):  return self.stoi.get(w, 0)

all_tags = [t for s in train_sents for t in s["tags"]]
tag_vocab = TagVocab(all_tags, specials=[PAD])

with open(OUTDIR / "tag_vocab.pkl", "wb") as f:
    pickle.dump({"itos": tag_vocab.itos, "stoi": tag_vocab.stoi}, f)

print("Tag vocab size:", len(tag_vocab))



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
        tag_ids = torch.tensor(
            [self.tag_vocab.idx(t) for t in s["tags"]], dtype=torch.long
        )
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

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        B, T_sub = input_ids.shape

        labels = torch.full((B, T_sub), fill_value=-100, dtype=torch.long)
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

print(" Block 5 ready — tokenizer + dataloaders.")



class XLMRNER(nn.Module):
    def __init__(self, tag_size):
        super().__init__()
        self.backbone= AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, tag_size)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids,
                           attention_mask=attention_mask,
                           output_hidden_states=True)
        seq_output = out.last_hidden_state        
        seq_output = self.dropout(seq_output)
        logits = self.fc(seq_output)                
        return logits, seq_output


model = XLMRNER(len(tag_vocab)).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=-100)


def train_epoch(model, loader):
    model.train()
    total_loss = 0
    for input_ids, attn, labels, _, _, _, _, _ in loader:
        input_ids = input_ids.to(DEVICE)
        attn = attn.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits, _ = model(input_ids, attn)
        loss = criterion(logits.view(-1, logits.shape[-1]), labels.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def compute_token_metrics(gold_ids: np.ndarray, pred_ids: np.ndarray, tag_vocab: TagVocab, split_name: str):
   
    pad_idx = tag_vocab.idx(PAD)


    mask = gold_ids != pad_idx
    gold_valid = gold_ids[mask]
    pred_valid = pred_ids[mask]

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold_valid,
        pred_valid,
        average="macro",
        zero_division=0,
    )

    acc = (gold_valid == pred_valid).mean()

    print(f"\n🔎 {split_name} metrics (token-level, macro):")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1       : {f1:.4f}")

    return precision, recall, f1, acc



@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    gold_all, pred_all, hidden_all, meta_all = [], [], [], []

    for input_ids, attn, labels, label_mask, langs, raw_tokens, raw_tags, word_ids_per_ex in loader:
        input_ids = input_ids.to(DEVICE)
        attn      = attn.to(DEVICE)

        logits, hidden = model(input_ids, attn)
        preds = logits.argmax(-1).cpu()

        B, T = preds.shape
        for b in range(B):
            word_ids = word_ids_per_ex[b]            
            for t_tok, w_idx in enumerate(word_ids):
                if w_idx is None:
                    continue
                if w_idx >= len(raw_tokens[b]):     
                    continue

                gold_id = tag_vocab.idx(raw_tags[b][w_idx])
                pred_id = preds[b, t_tok].item()

                gold_all.append(gold_id)
                pred_all.append(pred_id)
                hidden_all.append(hidden[b, t_tok].detach().cpu().numpy())
                meta_all.append((langs[b][w_idx], raw_tokens[b][w_idx]))

    return (
        np.array(gold_all),
        np.array(pred_all),
        np.stack(hidden_all),
        meta_all
    )



for ep in range(1, EPOCHS+1):
    tr = train_epoch(model, train_loader)
    GOLD, PRED, HIDDEN, META = evaluate(model, dev_loader)
    acc = (GOLD == PRED).mean()
    print(f"Epoch {ep} | Train Loss={tr:.4f} | Dev Acc={acc:.4f}")
    compute_token_metrics(GOLD, PRED, tag_vocab, split_name=f"Dev (epoch {ep})")


GOLD, PRED, HIDDEN, META = evaluate(model, test_loader)
print("\n TEST DONE | Token Acc =", (GOLD == PRED).mean())
compute_token_metrics(GOLD, PRED, tag_vocab, split_name="Test")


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


rows = []
for token in tqdm(sorted(df["token"].unique())):
    langs = emb_dict.loc[token].index if token in emb_dict.index else []
    if len(langs) < 2: 
        continue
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


pearson_corr  = merged["drift"].corr(merged["error_rate"], method="pearson")
spearman_corr = merged["drift"].corr(merged["error_rate"], method="spearman")

plt.figure(figsize=(6,5))
plt.scatter(merged["drift"], merged["error_rate"], alpha=0.6)
plt.xlabel("Semantic Drift")
plt.ylabel("Token-Level Error Rate")
plt.title(f"Drift vs Error (Pearson ρ = {pearson_corr:.3f})")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTDIR / "drift_vs_error_scatter.png", dpi=200)
plt.show()

print(f"\n Drift-Error correlation (Pearson)  = {pearson_corr:.4f}")
print(f"Drift-Error correlation (Spearman) = {spearman_corr:.4f}")
print(f" Saved CSVs in {OUTDIR} → drift_scores.csv, token_error_rates.csv, drift_vs_error.csv")

pred_df = pd.DataFrame({
    "token": [t for (_, t) in META],
    "gold_tag": [tag_vocab.itos[g] for g in GOLD],
    "pred_tag": [tag_vocab.itos[p] for p in PRED],
})


pred_df["is_correct"] = (pred_df["gold_tag"] == pred_df["pred_tag"]).astype(int)


pred_df.to_csv(OUTDIR / "predicted_ner.csv", index=False)
print(f" Saved predicted_ner.csv with {len(pred_df)} rows to {OUTDIR}")


acc = pred_df["is_correct"].mean()
print(f"Overall token-level accuracy: {acc:.4f}")


display(pred_df.head(10))