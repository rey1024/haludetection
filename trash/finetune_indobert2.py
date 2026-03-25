# ==========================================================
# Fine-tuning IndoBERT-Large-P1 — Deteksi Halusinasi (4 Kelas)
# Fokus: Faithful vs. 3 jenis halusinasi (FACT-H, FAITH-H, LOG-H)
# ==========================================================

import os, random
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback
)

# ------------------------------
# 1️⃣ Konfigurasi Umum
# ------------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_MODEL = "indobenchmark/indobert-large-p1"
DATASET_PATH = "dataset/dataset_4class_strict.xlsx"
MODEL_NAME = "indobert2_largep1_halu_4class"
RUN_DIR = f"outputs/{MODEL_NAME}_{timestamp}"
RESULTS_DIR = os.path.join(RUN_DIR, "results")
MODELS_DIR = os.path.join(RUN_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

EPOCHS, BATCH_SIZE, LR = 5, 8, 3e-5
VAL_SIZE, TEST_SIZE, MAX_LEN, SEED = 0.15, 0.15, 512, 42

LABELS = ["FACT-H", "FAITH-H", "LOG-H", "faithful"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    dev = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"🟢 CUDA aktif: {dev} | VRAM ~ {vram:.1f} GB")
else:
    print("⚠️ CUDA tidak tersedia — fallback ke CPU")

# ------------------------------
# 2️⃣ Muat Dataset
# ------------------------------
print(f"📘 Membaca dataset: {DATASET_PATH}")
df = pd.read_excel(DATASET_PATH)
df = df.dropna(subset=["context","question","model_answer","label"])
df = df[df["label"].isin(LABELS)].reset_index(drop=True)
print(f"Total contoh: {len(df)}")

df_tmp, df_test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)
val_ratio = VAL_SIZE/(1.0-TEST_SIZE)
df_train, df_val = train_test_split(df_tmp, test_size=val_ratio, stratify=df_tmp["label"], random_state=SEED)
print(f"Train={len(df_train)} | Val={len(df_val)} | Test={len(df_test)}")

# ------------------------------
# 3️⃣ Dataset Class
# ------------------------------
class HaluDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df, self.tok, self.max_len = df.reset_index(drop=True), tokenizer, max_len
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        text = f"[CONTEXT] {r['context']} [QUESTION] {r['question']} [ANSWER] {r['model_answer']}"
        enc = self.tok(text, truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(LABEL2ID[r["label"]], dtype=torch.long)
        }

# ------------------------------
# 4️⃣ Tokenizer & Model
# ------------------------------
print(f"🔧 Memuat model & tokenizer: {BASE_MODEL}")
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID
).to(device)

# ------------------------------
# 5️⃣ Dataset Loader
# ------------------------------
train_ds, val_ds, test_ds = (
    HaluDataset(df_train, tok, MAX_LEN),
    HaluDataset(df_val, tok, MAX_LEN),
    HaluDataset(df_test, tok, MAX_LEN)
)

# ------------------------------
# 6️⃣ TrainingArguments
# ------------------------------
args = TrainingArguments(
    output_dir=MODELS_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,
    warmup_ratio=0.1,
    fp16=True,  # efisien untuk 10 GB GPU
    seed=SEED,
    logging_steps=20,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tok,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# ------------------------------
# 7️⃣ Fine-tuning
# ------------------------------
print("\n🚀 Mulai fine-tuning IndoBERT-Large-P1 ...")
trainer.train()
trainer.save_model(MODELS_DIR)
print(f"✅ Model terbaik tersimpan di: {MODELS_DIR}")

# ------------------------------
# 8️⃣ Evaluasi
# ------------------------------
def evaluate_split(name, dataset, df_ref):
    preds = trainer.predict(dataset)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids
    df_detail = df_ref.copy()
    df_detail["predicted_label"] = [ID2LABEL[i] for i in y_pred]
    df_detail["correct"] = (df_detail["label"] == df_detail["predicted_label"]).astype(int)

    report = classification_report(y_true, y_pred, target_names=LABELS, zero_division=0, output_dict=True)
    acc = report["accuracy"]

    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)), normalize="true")
    plt.figure(figsize=(7,6))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f", xticklabels=LABELS, yticklabels=LABELS)
    plt.title(f"Confusion Matrix ({name})")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{name}_confusion_matrix.png"), dpi=300)
    plt.close()

    return report, acc, df_detail

train_report, train_acc, df_train_pred = evaluate_split("train", train_ds, df_train)
val_report, val_acc, df_val_pred = evaluate_split("val", val_ds, df_val)
test_report, test_acc, df_test_pred = evaluate_split("test", test_ds, df_test)

summary = {"train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc}
print("\n✅ Akurasi:", summary)

# ------------------------------
# 9️⃣ Simpan hasil
# ------------------------------
excel_path = os.path.join(RESULTS_DIR, f"evaluation_summary_{timestamp}.xlsx")
with pd.ExcelWriter(excel_path) as writer:
    pd.DataFrame(train_report).T.to_excel(writer, sheet_name="Train_Report")
    pd.DataFrame(val_report).T.to_excel(writer, sheet_name="Val_Report")
    pd.DataFrame(test_report).T.to_excel(writer, sheet_name="Test_Report")
    df_train_pred.to_excel(writer, sheet_name="Train_Detail", index=False)
    df_val_pred.to_excel(writer, sheet_name="Val_Detail", index=False)
    df_test_pred.to_excel(writer, sheet_name="Test_Detail", index=False)
print(f"📗 Hasil lengkap disimpan di: {excel_path}")

# ------------------------------
# 🔟 Visualisasi
# ------------------------------
val_df = pd.DataFrame(val_report).T.drop(["accuracy"], errors="ignore")
plt.figure(figsize=(8,4))
plt.bar(val_df.index, val_df["f1-score"])
plt.xticks(rotation=30)
plt.ylim(0,1)
plt.title("F1-score per label (Validation)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "val_f1_bar.png"), dpi=300)
plt.close()

print(f"\n📂 Semua artefak tersimpan di:\n{RUN_DIR}")
