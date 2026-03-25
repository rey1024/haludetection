# ==========================================================
# UNIVERSAL FINE-TUNING (Encoder/Decoder + Stratified K-Fold)
# Versi: No-Checkpoint (Stabil & Efisien untuk GPU Server)
# ==========================================================
import os, random, json, argparse, re
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    matthews_corrcoef, balanced_accuracy_score
)
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM,
    Trainer, TrainingArguments, EarlyStoppingCallback, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import peft

# Hindari pembuatan model card
peft.peft_model.PeftModel.create_or_update_model_card = lambda *a, **k: None

# ==========================================================
# 1️⃣ Argumen & Konfigurasi
# ==========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--base_model", type=str, required=True)
parser.add_argument("--model_name", type=str, required=True)
parser.add_argument("--dataset_path", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--use_4bit", type=str, default="False")
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--grad_accum", type=int, default=1)
parser.add_argument("--max_len", type=int, default=512)
parser.add_argument("--learning_rate", type=float, default=5e-5)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--kfolds", type=int, default=3)
args = parser.parse_args()

BASE_MODEL = args.base_model
MODEL_NAME = args.model_name
DATASET_PATH = args.dataset_path
OUTPUT_DIR = args.output_dir
USE_4BIT = args.use_4bit.lower() == "true"
BATCH_SIZE = args.batch_size
GRAD_ACCUM = args.grad_accum
MAX_LEN = args.max_len
LR = args.learning_rate
EPOCHS = args.epochs
KFOLDS = args.kfolds

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
LABELS = ["faithful", "FAC-H", "REL-H", "ATT-H", "CTX-H", "INS-H", "LOG-H"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🧠 Base model: {BASE_MODEL}")
if torch.cuda.is_available():
    print(f"🟢 CUDA aktif: {torch.cuda.get_device_name(0)} | VRAM ~ {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# ==========================================================
# 2️⃣ Dataset
# ==========================================================
df = pd.read_excel(DATASET_PATH)
df = df.dropna(subset=["context","question","model_answer","label"])
df = df[df["label"].isin(LABELS)].reset_index(drop=True)
print(f"📘 Total data: {len(df)} sampel")

# ==========================================================
# 3️⃣ Tokenizer & Dataset Class
# ==========================================================
tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token if hasattr(tok, "eos_token") else tok.cls_token

is_decoder = any(x in BASE_MODEL.lower() for x in ["gemma", "llama", "phi", "mistral", "qwen"])

def extract_label_from_text(text, labels):
    low = text.lower()
    low = re.sub(r"label\s*[:\-]?\s*", "", low)
    low = re.sub(r"[^a-z0-9\-]", " ", low)
    low = re.sub(r"\s+", " ", low).strip()
    for lab in labels:
        if re.search(rf"\b{lab.lower()}\b", low):
            return lab
    return "faithful"

if is_decoder:
    PROMPT_TEMPLATE = (
        "Tugas: Klasifikasikan apakah jawaban model berikut faithful atau mengandung jenis halusinasi tertentu.\n"
        "Pilihan label: [faithful, FAC-H, REL-H, ATT-H, CTX-H, INS-H, LOG-H]\n\n"
        "Context:\n{context}\n\nQuestion:\n{question}\n\nModel Answer:\n{answer}\n\n"
        "Instruksi: Output-kan HANYA satu label persis dari daftar di atas tanpa tambahan teks.\nLabel:"
    )

    from torch.nn.utils.rnn import pad_sequence
    def collate_fn_decoder(batch):
        input_ids = [b["input_ids"] for b in batch]
        attn = [b["attention_mask"] for b in batch]
        labels = [b["labels"] for b in batch]
        pad_id = tok.pad_token_id
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_id)
        attn = pad_sequence(attn, batch_first=True, padding_value=0)
        labels = pad_sequence(labels, batch_first=True, padding_value=-100)
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

    class HaluDataset(torch.utils.data.Dataset):
        def __init__(self, df, tokenizer, max_len):
            self.df, self.tok, self.max_len = df, tokenizer, max_len
        def __len__(self): return len(self.df)
        def __getitem__(self, idx):
            r = self.df.iloc[idx]
            prompt = PROMPT_TEMPLATE.format(context=r["context"], question=r["question"], answer=r["model_answer"])
            label_text = r["label"]
            text = prompt + " " + label_text
            enc = self.tok(text, truncation=True, max_length=self.max_len, return_tensors="pt")
            input_ids, attn = enc.input_ids[0], enc.attention_mask[0]
            prompt_ids = self.tok(prompt, truncation=True, max_length=self.max_len, return_tensors="pt").input_ids[0]
            labels = input_ids.clone()
            labels[:len(prompt_ids)] = -100
            return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
else:
    class HaluDataset(torch.utils.data.Dataset):
        def __init__(self, df, tokenizer, max_len):
            self.df, self.tok, self.max_len = df, tokenizer, max_len
        def __len__(self): return len(self.df)
        def __getitem__(self, idx):
            r = self.df.iloc[idx]
            text = f"[CONTEXT] {r['context']} [QUESTION] {r['question']} [ANSWER] {r['model_answer']}"
            label_id = LABEL2ID[r["label"]]
            enc = self.tok(text, truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt")
            return {
                "input_ids": enc["input_ids"].squeeze(),
                "attention_mask": enc["attention_mask"].squeeze(),
                "labels": torch.tensor(label_id, dtype=torch.long)
            }

# ==========================================================
# 4️⃣ K-Fold Training (tanpa checkpoint)
# ==========================================================
skf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
fold_metrics, conf_matrices, all_train_loss, all_val_loss = [], [], [], []

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
    print(f"\n========== Fold {fold+1}/{KFOLDS} ==========")
    df_train, df_val = df.iloc[train_idx], df.iloc[val_idx]
    train_ds, val_ds = HaluDataset(df_train, tok, MAX_LEN), HaluDataset(df_val, tok, MAX_LEN)

    if is_decoder:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=USE_4BIT,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ) if USE_4BIT else None

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, device_map="auto", quantization_config=bnb_config,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.1,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
        ).to(device)

    args_train = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, f"fold_{fold+1}"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",       # ✅ tambahkan ini
        greater_is_better=False,                 # ✅ karena kita ingin loss sekecil mungkin
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )


    trainer = Trainer(
        model=model,
        args=args_train,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tok,
        data_collator=collate_fn_decoder if is_decoder else None,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )


    print(f"🚀 Training Fold {fold+1} dimulai...")
    train_output = trainer.train()
    eval_output = trainer.evaluate()
    all_train_loss.append(train_output.training_loss)
    all_val_loss.append(eval_output["eval_loss"])

    # ===== Evaluasi (pakai model di memori) =====
    if is_decoder:
        model.eval()
        y_true_labels, y_pred_labels = df_val["label"].tolist(), []
        for _, row in df_val.iterrows():
            prompt = PROMPT_TEMPLATE.format(context=row["context"], question=row["question"], answer=row["model_answer"])
            inputs = tok(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=6, do_sample=False, temperature=0.0)
            pred = extract_label_from_text(tok.decode(out[0], skip_special_tokens=True), LABELS)
            y_pred_labels.append(pred)
        y_true = [LABEL2ID[l] for l in y_true_labels]
        y_pred = [LABEL2ID.get(l, 0) for l in y_pred_labels]
    else:
        preds = trainer.predict(val_ds)
        y_true = preds.label_ids
        y_pred = np.argmax(preds.predictions, axis=1)
        y_true_labels = [ID2LABEL[i] for i in y_true]
        y_pred_labels = [ID2LABEL[i] for i in y_pred]

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    conf_matrices.append(cm)
    report = classification_report(y_true, y_pred, target_names=LABELS, zero_division=0, output_dict=True)

    fold_metrics.append({
        "fold": fold+1,
        "accuracy": report["accuracy"],
        "macro_f1": np.mean([report[l]["f1-score"] for l in LABELS]),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred)
    })

# ==========================================================
# 5️⃣ Ringkasan & Simpan Hasil
# ==========================================================
df_metrics = pd.DataFrame(fold_metrics)
mean_metrics = df_metrics.mean(numeric_only=True)
std_metrics = df_metrics.std(numeric_only=True)

summary = {
    "model": MODEL_NAME,
    "base_model": BASE_MODEL,
    "avg_metrics": mean_metrics.to_dict(),
    "std_metrics": std_metrics.to_dict(),
    "avg_train_loss": float(np.mean(all_train_loss)),
    "avg_val_loss": float(np.mean(all_val_loss)),
    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S")
}

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n✅ Fine-tuning selesai (No Checkpoint).")
print(f"📊 Accuracy rata-rata: {mean_metrics['accuracy']:.4f}, Macro-F1: {mean_metrics['macro_f1']:.4f}")
print(f"📁 Hasil disimpan di: {RESULTS_DIR}")
