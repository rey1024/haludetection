# ==========================================================
# UNIVERSAL K-FOLD FINE-TUNING (LoRA + 4-bit)
# Model: Gemma-2-2B-Instruct
# Fokus: Deteksi Halusinasi (Biner: Faithful vs No-Faithful)
# Output: Per-Fold Folder, Summary, Loss Curve Rata-rata
# ==========================================================

import os, json, random
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, hamming_loss
)
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments,
    BitsAndBytesConfig, EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==========================================================
# 1️⃣ PARAMETER GLOBAL
# ==========================================================
BASE_MODEL     = "google/gemma-2-2b-it"
MODEL_NAME     = "gemma_binary"
DATASET_PATH   = "dataset-halu-binary.xlsx"  # <-- pastikan nama file benar
RUN_TIMESTAMP  = datetime.now().strftime("%Y%m%d_%H%M%S")

USE_4BIT       = True
EPOCHS         = 2
BATCH_SIZE     = 4
GRAD_ACCUM     = 8
LEARNING_RATE  = 1e-5
WARMUP_RATIO   = 0.1
MAX_LEN        = 768
KFOLDS         = 2
SEED           = 42

# LoRA config
LORA_R         = 8
LORA_ALPHA     = 16
LORA_DROPOUT   = 0.1

# Label (2 kelas)
LABELS = ["faithful", "no-faithful"]
LABEL_SET = set(LABELS)

# Folder output utama
RUN_DIR = f"results/{MODEL_NAME}_{RUN_TIMESTAMP}"
os.makedirs(RUN_DIR, exist_ok=True)

# ==========================================================
# 2️⃣ Utilitas
# ==========================================================
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed(SEED)

def get_device_info():
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory/1e9
        print(f"🟢 CUDA aktif: {dev} | VRAM ~ {vram:.1f} GB")
    else:
        print("⚠️ CUDA tidak tersedia — fallback CPU.")

PROMPT_TEMPLATE = (
    "Tugas: Tentukan apakah jawaban model berikut **faithful** (benar sesuai konteks) "
    "atau **no-faithful** (mengandung halusinasi).\n"
    "Pilih hanya salah satu label berikut: [faithful, no-faithful].\n\n"
    "Context:\n{context}\n\nQuestion:\n{question}\n\nModel Answer:\n{answer}\n\n"
    "Instruksi: Tulis hanya satu label dari daftar di atas, tanpa tambahan teks.\nLabel:"
)

class HaluDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df, self.tok, self.max_len = df.reset_index(drop=True), tokenizer, max_len
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        prompt = PROMPT_TEMPLATE.format(context=r["context"], question=r["question"], answer=r["model_answer"])
        label_text = r["label"]; text = prompt + " " + label_text
        enc = self.tok(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        input_ids = enc.input_ids[0]; attn = enc.attention_mask[0]
        prompt_ids = self.tok(prompt, truncation=True, max_length=self.max_len, return_tensors="pt").input_ids[0]
        labels = input_ids.clone(); labels[:len(prompt_ids)] = -100
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

def collate_fn(batch, pad_token_id):
    keys = batch[0].keys(); res = {}
    for k in keys:
        tensors = [b[k] for b in batch]
        res[k] = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=pad_token_id)
    pad_mask = res["input_ids"] == pad_token_id
    res["labels"][pad_mask] = -100
    return res

# ==========================================================
# 3️⃣ Load Dataset
# ==========================================================
print(f"📘 Membaca dataset: {DATASET_PATH}")
df = pd.read_excel(DATASET_PATH)
df = df.dropna(subset=["context","question","model_answer","label"])
df = df[df["label"].isin(LABELS)].reset_index(drop=True)
print(f"Total data digunakan: {len(df)}")

# ==========================================================
# 4️⃣ Load Model & Tokenizer
# ==========================================================
print(f"🔧 Memuat model: {BASE_MODEL}")
get_device_info()

tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
if tok.pad_token is None: tok.pad_token = tok.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=USE_4BIT,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

# ==========================================================
# 5️⃣ K-Fold Loop
# ==========================================================
skf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
fold_results, loss_records = [], []

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
    print(f"\n========== Fold {fold+1}/{KFOLDS} ==========")
    fold_dir = os.path.join(RUN_DIR, f"fold_{fold+1}")
    os.makedirs(fold_dir, exist_ok=True)

    df_train, df_val = df.iloc[train_idx], df.iloc[val_idx]
    train_ds, val_ds = HaluDataset(df_train, tok, MAX_LEN), HaluDataset(df_val, tok, MAX_LEN)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map="auto", quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    args = TrainingArguments(
        output_dir=fold_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        logging_steps=10,
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=torch.cuda.is_available(),
        optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        report_to="none",
        seed=SEED,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda b: collate_fn(b, tok.pad_token_id),
        tokenizer=tok,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"🚀 Mulai training Fold {fold+1} ...")
    train_output = trainer.train()
    eval_output = trainer.evaluate()

    logs = pd.DataFrame(trainer.state.log_history)
    logs["fold"] = fold + 1
    loss_records.append(logs)
    logs.to_csv(os.path.join(fold_dir, "train_logs.csv"), index=False)

    def greedy_predict(df_eval):
        preds, device = [], next(model.parameters()).device
        model.eval()
        for _, r in df_eval.iterrows():
            prompt = PROMPT_TEMPLATE.format(context=r["context"], question=r["question"], answer=r["model_answer"]) + " "
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
            out = model.generate(**enc, max_new_tokens=8, do_sample=False, num_beams=3)
            gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            pred = gen.split()[0].replace(",", "").replace(".", "").lower()
            preds.append(pred if pred in LABEL_SET else "faithful")
        return preds

    y_true, y_pred = df_val["label"].tolist(), greedy_predict(df_val)

    report = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    metrics = {
        "fold": fold+1,
        "accuracy": report["accuracy"],
        "macro_f1": f1_score(y_true, y_pred, average='macro'),
        "weighted_f1": f1_score(y_true, y_pred, average='weighted'),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
    }
    fold_results.append(metrics)

    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize='true')
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f", xticklabels=LABELS, yticklabels=LABELS)
    plt.title(f"Confusion Matrix - Fold {fold+1}")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    df_val_out = df_val.copy()
    df_val_out["predicted_label"] = y_pred
    df_val_out["correct"] = (df_val_out["label"] == df_val_out["predicted_label"]).astype(int)
    excel_fold = os.path.join(fold_dir, "fold_results.xlsx")
    with pd.ExcelWriter(excel_fold) as writer:
        pd.DataFrame(report).T.to_excel(writer, sheet_name="Report")
        pd.DataFrame([metrics]).to_excel(writer, sheet_name="Metrics", index=False)
        df_val_out.to_excel(writer, sheet_name="Pred_Detail", index=False)
    print(f"📊 Hasil Fold {fold+1} tersimpan di {fold_dir}")

# ==========================================================
# 6️⃣ Summary & Average Loss Curve
# ==========================================================
df_metrics = pd.DataFrame(fold_results)
mean_metrics = df_metrics.mean(numeric_only=True)
std_metrics = df_metrics.std(numeric_only=True)

summary_path = os.path.join(RUN_DIR, "summary_all_folds.xlsx")
with pd.ExcelWriter(summary_path) as writer:
    df_metrics.to_excel(writer, sheet_name="Per_Fold", index=False)
    mean_metrics.to_frame("Mean").to_excel(writer, sheet_name="Average")
    std_metrics.to_frame("StdDev").to_excel(writer, sheet_name="StdDev")

all_logs = pd.concat(loss_records, ignore_index=True)
for col in ["loss", "eval_loss"]:
    if col not in all_logs.columns:
        all_logs[col] = np.nan

avg_loss = (
    all_logs.groupby("epoch")[["loss", "eval_loss"]]
    .mean(numeric_only=True)
    .reset_index()
)

plt.figure(figsize=(7,5))
plt.plot(avg_loss["epoch"], avg_loss["loss"], 'b--', label="Average Training Loss")
plt.plot(avg_loss["epoch"], avg_loss["eval_loss"], 'orange', linestyle="--", label="Average Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Average Loss Across All Folds (Binary)")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "average_loss_across_folds.png"), dpi=300)
plt.close()

print(f"\n✅ Semua artefak tersimpan di {RUN_DIR}")
