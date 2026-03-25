import os
import sys
import json
import random
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score
)

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

# ==========================================================
# 1. KONFIGURASI
# ==========================================================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_MODEL = "indobenchmark/indobert-large-p1"
DATASET_PATH = "dataset/dataset_4class_strict.xlsx"

dataset_name = os.path.splitext(os.path.basename(DATASET_PATH))[0]
dataset_type = dataset_name.split("_")[-1]
if dataset_type not in ["strict", "natural"]:
    raise ValueError(f"Dataset type tidak dikenali: {dataset_type}")

MODEL_NAME = f"indobert_4class_{dataset_type}_kfold_fullft"

RUN_DIR = f"outputs/{MODEL_NAME}_{timestamp}"
os.makedirs(RUN_DIR, exist_ok=True)

LOG_FILE = os.path.join(RUN_DIR, f"log_{MODEL_NAME}_{dataset_name}.txt")

EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
MAX_LEN = 512
SEED = 42
N_SPLITS = 5
WEIGHT_DECAY = 0.01

LABELS = ["faithful", "FACT-H", "FAITH-H", "LOG-H"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================================
# 2. LOGGER
# ==========================================================
class Logger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger(LOG_FILE)
sys.stderr = Logger(LOG_FILE)

print(f"Logging ke file: {LOG_FILE}")
if torch.cuda.is_available():
    print(f"CUDA aktif: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA tidak tersedia, memakai CPU")

# ==========================================================
# 3. SIMPAN CONFIG
# ==========================================================
with open(os.path.join(RUN_DIR, "config.json"), "w") as f:
    json.dump({
        "base_model": BASE_MODEL,
        "dataset": DATASET_PATH,
        "model_name": MODEL_NAME,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_len": MAX_LEN,
        "seed": SEED,
        "n_splits": N_SPLITS,
        "weight_decay": WEIGHT_DECAY
    }, f, indent=4)

# ==========================================================
# 4. DATASET
# ==========================================================
print(f"Membaca dataset: {DATASET_PATH}")
df = pd.read_excel(DATASET_PATH)
df = df.dropna(subset=["context", "question", "model_answer", "label"])
df = df[df["label"].isin(LABELS)].reset_index(drop=True)
print(f"Total data: {len(df)}")
print("Distribusi label:")
print(df["label"].value_counts())

class HaluDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = f"[CONTEXT] {row['context']} [QUESTION] {row['question']} [ANSWER] {row['model_answer']}"
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(LABEL2ID[row["label"]], dtype=torch.long)
        }

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# ==========================================================
# 5. METRIC UNTUK TRAINER
# ==========================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "balanced_acc": balanced_accuracy_score(labels, preds),
        "mcc": matthews_corrcoef(labels, preds),
        "kappa": cohen_kappa_score(labels, preds)
    }

# ==========================================================
# 6. K FOLD TRAINING
# ==========================================================
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
fold_metrics = []

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"]), start=1):
    print("\n" + "=" * 60)
    print(f"Fold {fold}/{N_SPLITS}")
    print("=" * 60)

    fold_dir = os.path.join(RUN_DIR, f"fold_{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)

    print(f"Train size: {len(df_train)} | Val size: {len(df_val)}")

    train_ds = HaluDataset(df_train, tokenizer, MAX_LEN)
    val_ds = HaluDataset(df_val, tokenizer, MAX_LEN)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    ).to(device)

    args = TrainingArguments(
        output_dir=fold_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=20,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to="none",
        seed=SEED
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    trainer.train()

    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids

    report = classification_report(
        y_true,
        y_pred,
        target_names=LABELS,
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "Fold": fold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1_macro": f1_score(y_true, y_pred, average="macro"),
        "BalancedAcc": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "CohenKappa": cohen_kappa_score(y_true, y_pred)
    }
    fold_metrics.append(metrics)

    print("\nMetric fold:")
    for k, v in metrics.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    pd.DataFrame(report).T.to_excel(
        os.path.join(fold_dir, f"report_fold{fold}.xlsx")
    )

    cm_df = pd.DataFrame(cm, index=LABELS, columns=LABELS)
    cm_df.to_excel(os.path.join(fold_dir, f"confusion_matrix_fold{fold}.xlsx"))

# ==========================================================
# 7. RINGKASAN
# ==========================================================
df_summary = pd.DataFrame(fold_metrics)

avg_row = df_summary.mean(numeric_only=True)
avg_row["Fold"] = "Average"

df_summary_export = pd.concat(
    [df_summary, pd.DataFrame([avg_row])],
    ignore_index=True
)

summary_path = os.path.join(RUN_DIR, "summary_all_folds.xlsx")
df_summary_export.to_excel(summary_path, index=False)

print(f"\nRingkasan disimpan di: {summary_path}")

df_plot = df_summary.copy()

plt.figure(figsize=(8, 5))
plt.plot(df_plot["Fold"], df_plot["Accuracy"], "o--", label="Accuracy")
plt.plot(df_plot["Fold"], df_plot["F1_macro"], "s--", label="F1 macro")
plt.plot(df_plot["Fold"], df_plot["BalancedAcc"], "d--", label="Balanced Acc")
plt.ylim(0, 1)
plt.xlabel("Fold")
plt.ylabel("Score")
plt.title(f"K Fold Metrics {MODEL_NAME}")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "metrics_across_folds.png"), dpi=300)
plt.close()

print(f"\nSemua artefak tersimpan di folder:\n{RUN_DIR}")