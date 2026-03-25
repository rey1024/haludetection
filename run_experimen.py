# ==========================================================
# RUN_EKSPERIMEN.PY (Final Stable)
# Runner Otomatis Multi-Model — Encoder & Decoder (LoRA/QLoRA)
# ==========================================================
import os, yaml, time, subprocess, torch, json
from datetime import datetime
import pandas as pd

CONFIG_PATH = "config_experimen.yaml"

# ==========================================================
# 1️⃣ Membaca Konfigurasi YAML
# ==========================================================
with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

dataset_path = cfg["dataset"]["path"]
output_base = cfg["output"]["base_dir"]

encoders = cfg.get("encoders", [])
decoders = cfg.get("decoders", [])
models_to_run = encoders + decoders

session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
session_dir = os.path.join(output_base, session_timestamp)
os.makedirs(session_dir, exist_ok=True)

print("=" * 80)
print(f"📘 Menjalankan eksperimen multi-model: {len(models_to_run)} model")
print(f"🕒 Sesi: {session_timestamp}")
print("=" * 80)

# ==========================================================
# 2️⃣ Fungsi Menjalankan Tiap Model
# ==========================================================
def run_model(model_cfg):
    model_name = model_cfg["name"]
    base_model = model_cfg["base_model"]
    model_type = model_cfg["type"]
    use_4bit = model_cfg.get("use_4bit", False)
    batch_size = model_cfg.get("batch_size", 8)
    grad_accum = model_cfg.get("grad_accum", 1)
    max_len = model_cfg.get("max_len", 512)
    note = model_cfg.get("note", "")
    kfolds = cfg["evaluation"]["cross_validation"]["folds"]
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["learning_rate"]

    run_dir = os.path.join(session_dir, model_name)
    os.makedirs(run_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"🧩 Model: {model_name}  ({model_type.upper()})")
    print("=" * 80)
    print(f"📍 Catatan: {note}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🟢 GPU aktif: {gpu_name} | VRAM ~ {vram_gb:.1f} GB")
    else:
        print("⚠️ GPU tidak terdeteksi — akan menggunakan CPU (lambat).")

    # === Command Eksekusi Fine-Tuning ===
    cmd = [
        "python", "finetune_universal.py",
        "--base_model", base_model,
        "--model_name", model_name,
        "--dataset_path", dataset_path,
        "--output_dir", run_dir,
        "--batch_size", str(batch_size),
        "--grad_accum", str(grad_accum),
        "--max_len", str(max_len),
        "--use_4bit", str(use_4bit).lower(),
        "--epochs", str(epochs),
        "--learning_rate", str(lr),
        "--kfolds", str(kfolds)
    ]

    print(f"🔧 Command: {' '.join(cmd)}")

    # Logging ke file agar setiap model punya log sendiri
    log_path = os.path.join(run_dir, f"log_{model_name}.txt")
    with open(log_path, "w") as log_file:
        try:
            subprocess.run(cmd, check=True)

            print(f"✅ {model_name} selesai dan tersimpan di {run_dir}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Error menjalankan {model_name}: {e}")
        finally:
            torch.cuda.empty_cache()
            time.sleep(5)

# ==========================================================
# 3️⃣ Loop Menjalankan Semua Model
# ==========================================================
start_time = time.time()

for model_cfg in models_to_run:
    run_model(model_cfg)

end_time = time.time()
dur_hours = (end_time - start_time) / 3600

print(f"\n🧾 Semua eksperimen selesai dalam {dur_hours:.2f} jam.")
print(f"📁 Hasil disimpan di: {session_dir}")

# ==========================================================
# 4️⃣ Rekapitulasi Global (Summary)
# ==========================================================
summary_records = []
for model_cfg in models_to_run:
    model_name = model_cfg["name"]
    summary_path = os.path.join(session_dir, model_name, "results", "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            s = json.load(f)
        summary_records.append({
            "model": s["model"],
            "base_model": s["base_model"],
            "accuracy": round(s["avg_metrics"].get("accuracy", 0), 4),
            "macro_f1": round(s["avg_metrics"].get("macro_f1", 0), 4),
            "balanced_acc": round(s["avg_metrics"].get("balanced_acc", 0), 4),
            "mcc": round(s["avg_metrics"].get("mcc", 0), 4),
            "avg_val_loss": round(s.get("avg_val_loss", 0), 4)
        })

if summary_records:
    df_summary = pd.DataFrame(summary_records)
    df_summary.sort_values(by="macro_f1", ascending=False, inplace=True)
    summary_file = os.path.join(session_dir, "summary_all_models.xlsx")
    df_summary.to_excel(summary_file, index=False)

    print("\n📊 Ringkasan Semua Model:")
    print(df_summary)
    print(f"\n✅ Disimpan di: {summary_file}")
else:
    print("⚠️ Tidak ditemukan summary.json dari model mana pun. Periksa folder output masing-masing.")
