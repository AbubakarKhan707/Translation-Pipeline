import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -------------------------
# Load model + tokenizer
# -------------------------
# model_name = "abdulwaheed1/english-to-urdu-translation-mbart"
model_name="HaiderSultanArc/t5-small-english-to-urdu"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

# -------------------------
# Helper: Translate text
# -------------------------
def translate_text(text, max_length=256):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    outputs = model.generate(**inputs, max_length=max_length)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -------------------------
# Translate QA JSON file
# -------------------------
def translate_qa_file(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    for i, qa in enumerate(qa_data, 1):
        print(f"🔄 Translating QA pair {i}/{len(qa_data)}...")

        # Translate question and answer separately
        qa["urdu_question"] = translate_text(qa["question"])
        qa["urdu_answer"] = translate_text(qa["answer"])

    # Save back to JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(qa_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved Urdu translations to {output_file}")


# -------------------------
# Run it
# -------------------------
if __name__ == "__main__":
    translate_qa_file("qa_pairs_3.json", "qa_translated_t5.json")
