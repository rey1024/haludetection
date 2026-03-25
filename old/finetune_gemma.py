# ==========================================================
# UNIVERSAL K FOLD FINETUNING (LoRA + 4 bit, OPTIMIZED FOR 10 GB VRAM)
# Model : Gemma 2 2B Instruct
# Fokus : Deteksi Halusinasi Multi Kelas
# Aman untuk GPU 10 GB (RTX 3080, RTX 4070, dst)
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
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==========================================================
# 0) Guardrails memory PyTorch (kurangi fragmentasi)
# ==========================================================
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:64"
)

# ==========================================================
# 1) Parameter global
# ==========================================================
BASE_MODEL     = "google/gemma-2-2b-it"
MODEL_NAME     = "gemma2b_halu_safe10gb"
DATASET_PATH   = "merged_halu_dataset_20251026_135129.xlsx"
RUN_TIMESTAMP  = datetime.now().strftime("%Y%m%d_%H%M%S")

USE_4BIT       = True
EPOCHS         = 2
BATCH_SIZE     = 1
GRAD_ACCUM     = 16
LEARNING_RATE  = 5e-5
WARMUP_RATIO   = 0.1
MAX_LEN        = 512
KFOLDS         = 2
SEED           = 42

# LoRA
LORA_R         = 8
LORA_ALPHA     = 16
LORA_DROPOUT   = 0.1

# Label taksonomi
LABELS = ["faithful", "FAC-H", "REL-H", "ATT-H", "CTX-H", "INS-H", "LOG-H"]
LABEL_SET = set(LABELS)

# Output
RUN_DIR     = f"results/{MODEL_NAME}_{RUN_TIMESTAMP}"
RESULTS_DIR = os.path.join(RUN_DIR, "results")
MODELS_DIR  = os.path.join(RUN_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ==========================================================
# 2) Utilitas
# ==========================================================
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed(SEED)

def get_device_info():
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory/1e9
        print(f"CUDA aktif: {dev} | VRAM ~ {vram:.1f} GB")
    else:
        print("CUDA tidak tersedia — fallback CPU.")

PROMPT_TEMPLATE = (
    "Tugas: Klasifikasikan apakah jawaban model berikut faithful atau mengandung jenis halusinasi tertentu.\n"
    "Pilihan label: [faithful, FAC-H, REL-H, ATT-H, CTX-H, INS-H, LOG-H].\n\n"
    "Context:\n{context}\n\nQuestion:\n{question}\n\nModel Answer:\n{answer}\n\n"
    "Instruksi: Output-kan hanya satu label persis dari daftar di atas.\nLabel:"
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
# 3) Load dataset
# ==========================================================
print(f"Membaca dataset: {DATASET_PATH}")
df = pd.read_excel(DATASET_PATH)
df = df.dropna(subset=["context","question","model_answer","label"])
df = df[df["label"].isin(LABELS)].reset_index(drop=True)
print(f"Total data digunakan: {len(df)}")

# ==========================================================
# 4) Tokenizer dan config quant
# ==========================================================
print(f"Memuat tokenizer dan model: {BASE_MODEL}")
get_device_info()

tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=USE_4BIT,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

# ==========================================================
# 5) K Fold training
# ==========================================================
skf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
fold_results, loss_records = [], []

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
    print(f"\n========== Fold {fold+1}/{KFOLDS} ==========")
    df_train, df_val = df.iloc[train_idx], df.iloc[val_idx]
    train_ds, val_ds = HaluDataset(df_train, tok, MAX_LEN), HaluDataset(df_val, tok, MAX_LEN)

    # Load model hemat VRAM
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    args = TrainingArguments(
        output_dir=os.path.join(MODELS_DIR, f"fold_{fold+1}"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        logging_steps=10,
        evaluation_strategy="no",   # hindari eval tengah epoch
        save_strategy="steps",
        save_steps=50,
        load_best_model_at_end=False,
        bf16=False,
        fp16=True,
        optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        report_to="none",
        seed=SEED,
        save_total_limit=2,
        eval_accumulation_steps=1,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,  # tetap dipakai untuk evaluasi manual
        data_collator=lambda b: collate_fn(b, tok.pad_token_id),
        tokenizer=tok,
    )

    print(f"Training Fold {fold+1} dimulai...")
    train_output = trainer.train()

    # simpan log training loss
    logs = pd.DataFrame(trainer.state.log_history)
    logs["fold"] = fold + 1
    loss_records.append(logs)

    # Evaluasi manual setelah training (hemat VRAM)
    def greedy_predict(df_eval, model, tok, max_len=512):
        preds, device = [], next(model.parameters()).device
        model.eval()
        model = model.to(torch.float16)
        torch.cuda.empty_cache()

        for _, r in df_eval.iterrows():
            prompt = PROMPT_TEMPLATE.format(
                context=r["context"], question=r["question"], answer=r["model_answer"]
            ) + " "
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=max_len)
            enc = {k: v.to(device=device, dtype=torch.float16) for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=8,
                    do_sample=False,
                    num_beams=3
                )
            gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            pred = gen.split()[0].replace(",", "").replace(".", "")
            preds.append(pred if pred in LABEL_SET else "faithful")
        return preds

    y_true = df_val["label"].tolist()
    y_pred = greedy_predict(df_val, model, tok, MAX_LEN)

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

    # Confusion matrix per fold
    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize='true')
    plt.figure(figsize=(7,5))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f", xticklabels=LABELS, yticklabels=LABELS)
    plt.title(f"Confusion Matrix - Fold {fold+1}")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"fold{fold+1}_confusion_matrix.png"), dpi=300)
    plt.close()

    # Simpan hasil per fold ke Excel
    df_val_out = df_val.copy()
    df_val_out["predicted_label"] = y_pred
    df_val_out["correct"] = (df_val_out["label"] == df_val_out["predicted_label"]).astype(int)
    excel_fold = os.path.join(RESULTS_DIR, f"fold{fold+1}_results.xlsx")
    with pd.ExcelWriter(excel_fold) as writer:
        pd.DataFrame(report).T.to_excel(writer, sheet_name="Report")
        pd.DataFrame([metrics]).to_excel(writer, sheet_name="Metrics", index=False)
        df_val_out.to_excel(writer, sheet_name="Pred_Detail", index=False)
    print(f"Hasil Fold {fold+1} disimpan ke {excel_fold}")

# ==========================================================
# 6) Ringkasan hasil dan grafik loss
# ==========================================================
df_metrics = pd.DataFrame(fold_results)
mean_metrics = df_metrics.mean(numeric_only=True)
std_metrics  = df_metrics.std(numeric_only=True)

summary_path = os.path.join(RESULTS_DIR, "summary_all_folds.xlsx")
with pd.ExcelWriter(summary_path) as writer:
    df_metrics.to_excel(writer, sheet_name="Per_Fold", index=False)
    mean_metrics.to_frame("Mean").to_excel(writer, sheet_name="Average")
    std_metrics.to_frame("StdDev").to_excel(writer, sheet_name="StdDev")

# Plot training loss rata rata per epoch jika ada
if len(loss_records) > 0:
    all_logs = pd.concat(loss_records, ignore_index=True)
    if "loss" in all_logs.columns and "epoch" in all_logs.columns:
        avg_loss = all_logs.dropna(subset=["epoch","loss"]).groupby("epoch")["loss"].mean().reset_index()
        plt.figure(figsize=(7,5))
        plt.plot(avg_loss["epoch"], avg_loss["loss"], linestyle="--", label="Average Training Loss")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Average Training Loss Across Folds")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "average_training_loss.png"), dpi=300)
        plt.close()

print(f"\nSummary semua fold disimpan ke {summary_path}")
print(f"Artefak:\n- Models:  {MODELS_DIR}\n- Results: {RESULTS_DIR}")
