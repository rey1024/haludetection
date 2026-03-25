# ==========================================================
# K-Fold Fine-Tuning IndoBERT-Large-P2 (LoRA + 4-bit)
# Fokus: Deteksi Halusinasi 4-Kelas
# GPU target: 10 GB (efisien, aman, auto mixed precision)
# ==========================================================

import os, random, json
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score
)

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
torch.cuda.empty_cache()

# ==========================================================
# 1️⃣ KONFIGURASI
# ==========================================================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
BASE_MODEL = "indobenchmark/indobert-large-p2"
DATASET_PATH = "dataset/dataset_4class_strict.xlsx"
MODEL_NAME = "indobert_4class_strict_kfold_lora"

RUN_DIR = f"outputs/{MODEL_NAME}_{timestamp}"
os.makedirs(RUN_DIR, exist_ok=True)
dataset_name = os.path.splitext(os.path.basename(DATASET_PATH))[0]
LOG_FILE = os.path.join(RUN_DIR, f"log_{MODEL_NAME}_{dataset_name}.txt")

import sys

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

EPOCHS = 5
BATCH_SIZE = 8         # aman di GPU 10 GB
LEARNING_RATE = 3e-5
MAX_LEN = 512
SEED = 42
N_SPLITS = 5

LABELS = ["faithful", "FACT-H", "FAITH-H", "LOG-H"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
# --------------------------------------
# Simpan config eksperimen
# --------------------------------------
dataset_name = os.path.splitext(os.path.basename(DATASET_PATH))[0]

with open(os.path.join(RUN_DIR, "config.json"), "w") as f:
    json.dump({
        "model": MODEL_NAME,
        "dataset": dataset_name,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LEARNING_RATE,
        "max_len": MAX_LEN,
        "n_splits": N_SPLITS,
        "seed": SEED
    }, f, indent=4)

device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print(f"🟢 CUDA aktif: {torch.cuda.get_device_name(0)} | VRAM ~ {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("⚠️ CUDA tidak tersedia, fallback ke CPU")

# ==========================================================
# 2️⃣ DATASET
# ==========================================================
print(f"📘 Membaca dataset: {DATASET_PATH}")
df = pd.read_excel(DATASET_PATH)
df = df.dropna(subset=["context", "question", "model_answer", "label"])
df = df[df["label"].isin(LABELS)].reset_index(drop=True)
print(f"Total data: {len(df)} | Label unik: {df['label'].unique()}")

# ==========================================================
# 3️⃣ DATASET CLASS
# ==========================================================
class HaluDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        text = f"[CONTEXT] {r['context']} [QUESTION] {r['question']} [ANSWER] {r['model_answer']}"
        enc = self.tok(text, truncation=True, padding="max_length",
                       max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(LABEL2ID[r["label"]], dtype=torch.long)
        }





# ==========================================================
# 4️⃣ TOKENIZER
# ==========================================================
tok = AutoTokenizer.from_pretrained(BASE_MODEL)

# ==========================================================
# 5️⃣ K-FOLD TRAINING
# ==========================================================
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
fold_metrics = []

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"]), start=1):
    print(f"\n========== Fold {fold}/{N_SPLITS} ==========")
    fold_dir = os.path.join(RUN_DIR, f"fold_{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    df_train, df_val = df.iloc[train_idx], df.iloc[val_idx]
    train_ds = HaluDataset(df_train, tok, MAX_LEN)
    val_ds = HaluDataset(df_val, tok, MAX_LEN)

    # ------------------------------------------------------
    # 5a. Model dengan LoRA + 4-bit Quantization
    # ------------------------------------------------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        quantization_config=bnb_config,
        torch_dtype=torch.float16 
    ).to("cuda")  # <— gunakan ini

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["query", "value"],
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS"
    )

    model = get_peft_model(model, lora_cfg)




    model.print_trainable_parameters()

    # ------------------------------------------------------
    # 5b. TrainingArguments
    # ------------------------------------------------------
    args = TrainingArguments(
        output_dir=fold_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        warmup_ratio=0.1,
        fp16=False,
        bf16=False,
        logging_steps=20,
        report_to="none",
        seed=SEED
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tok,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    trainer.train()

    # ------------------------------------------------------
    # 5c. Evaluasi Per Fold
    # ------------------------------------------------------
    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids

    report = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    metrics = {
        "Fold": fold,
        "Accuracy": report["accuracy"],
        "F1_macro": f1_score(y_true, y_pred, average="macro"),
        "BalancedAcc": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "CohenKappa": cohen_kappa_score(y_true, y_pred)
    }
    fold_metrics.append(metrics)

    # Confusion matrix plot
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f", xticklabels=LABELS, yticklabels=LABELS)
    plt.title(f"Fold {fold} Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, f"confusion_matrix_fold{fold}.png"), dpi=300)
    plt.close()

    pd.DataFrame(report).T.to_excel(os.path.join(fold_dir, f"report_fold{fold}.xlsx"))
    print(f"\n📊 Fold {fold} Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

# ==========================================================
# 6️⃣ RINGKASAN
# ==========================================================
# df_summary = pd.DataFrame(fold_metrics)
# df_summary.loc["Average"] = df_summary.mean(numeric_only=True)
# df_summary.to_excel(os.path.join(RUN_DIR, "summary_all_folds.xlsx"), index=False)
df_summary = pd.DataFrame(fold_metrics)
avg_row = df_summary.mean(numeric_only=True)
avg_row["Fold"] = "Average"
df_summary = pd.concat([df_summary, pd.DataFrame([avg_row])], ignore_index=True)
df_summary.to_excel(os.path.join(RUN_DIR, "summary_all_folds.xlsx"), index=False)

print("\n📗 Ringkasan disimpan di:", os.path.join(RUN_DIR, "summary_all_folds.xlsx"))

# Visualisasi agregat
plt.figure(figsize=(8,5))
plt.plot(df_summary["Fold"], df_summary["Accuracy"], "o--", label="Accuracy")
plt.plot(df_summary["Fold"], df_summary["F1_macro"], "s--", label="F1-macro")
plt.plot(df_summary["Fold"], df_summary["BalancedAcc"], "d--", label="Balanced Acc.")
plt.ylim(0,1)
plt.xlabel("Fold"); plt.ylabel("Score")
plt.title("K-Fold Evaluation Metrics — IndoBERT 4-Class (LoRA 4-bit)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "metrics_across_folds.png"), dpi=300)
plt.close()

print(f"\n✅ Semua artefak tersimpan di folder:\n{RUN_DIR}")
