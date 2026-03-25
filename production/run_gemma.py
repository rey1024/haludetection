# ==========================================================
# INTERACTIVE INFERENCE SCRIPT – GEMMA HALLUCINATION DETECTOR
# ==========================================================
# Folder model: haludet/production/checkpoint-120
# Tujuan: Masukkan context, question, dan answer
# Output: Faithful / No-Faithful (berdasarkan fine-tuned classifier)
# ==========================================================

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

# ------------------------------------------
# 1️⃣ Konfigurasi Path & Device
# ------------------------------------------
MODEL_DIR = "checkpoint-120"
device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------
# 2️⃣ Load Tokenizer dan Model (LoRA + 4-bit)
# ------------------------------------------
print(f"🔧 Memuat model dari {MODEL_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()

# ------------------------------------------
# 3️⃣ Fungsi Prediksi Faithfulness
# ------------------------------------------
def predict_faithfulness(context, question, answer):
    """
    Mengambil context, question, dan answer
    Mengembalikan label: 'faithful' atau 'no-faithful'
    """
    # Format prompt sesuai saat fine-tuning
    prompt = f"""
### Context:
{context}

### Question:
{question}

### Answer:
{answer}

### Classification:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            temperature=0.0,
            do_sample=False
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Ambil bagian akhir output (biasanya model menghasilkan 'faithful' atau 'no-faithful')
    if "faithful" in decoded.lower() and "no-faithful" not in decoded.lower():
        return "faithful"
    elif "no-faithful" in decoded.lower():
        return "no-faithful"
    else:
        # fallback bila tidak jelas
        return decoded.strip().split("\n")[-1]

# ------------------------------------------
# 4️⃣ Interactive Loop
# ------------------------------------------
print("\n🚀 Model siap digunakan! Masukkan input untuk mengevaluasi faithfulness.\n")
print("Ketik 'exit' untuk keluar.\n")

while True:
    context = input("🟩 Context: ")
    if context.lower() == "exit":
        break

    question = input("🟦 Question: ")
    if question.lower() == "exit":
        break

    answer = input("🟨 Answer: ")
    if answer.lower() == "exit":
        break

    label = predict_faithfulness(context, question, answer)
    print(f"🧩 Prediksi: {label.upper()}\n")
