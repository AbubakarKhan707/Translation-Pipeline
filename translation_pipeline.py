import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import PyPDF2
import torch

# -------------------------
# Load model + tokenizer
# -------------------------
model_name = "abdulwaheed1/english-to-urdu-translation-mbart"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

# -------------------------
# Helper: Translate text
# -------------------------
def translate_text(text, max_length=256):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_length=max_length)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -------------------------
# Helper: Extract text from PDF
# -------------------------
def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

# -------------------------
# Main pipeline
# -------------------------
def translate_directory(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        file_path = os.path.join(input_dir, filename)

        if filename.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

        elif filename.lower().endswith(".pdf"):
            text = extract_text_from_pdf(file_path)

        else:
            print(f"Skipping unsupported file: {filename}")
            continue

        # Break into chunks (avoid model input length issues)
        chunk_size = 400  # adjust based on model’s max length
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

        print(chunks)

        translations = []
        for i, chunk in enumerate(chunks):
            print(f"Translating chunk {i+1}/{len(chunks)} from {filename}...")
            urdu = translate_text(chunk)
            translations.append(urdu)

        # Save translation
        out_file = os.path.splitext(filename)[0] + "_urdu.txt"
        out_path = os.path.join(output_dir, out_file)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(translations))

        print(f"✅ Saved Urdu translation: {out_path}")


# -------------------------
# Run it
# -------------------------
if __name__ == "__main__":
    input_directory = "books"    # folder with .pdf and .txt files
    output_directory = "books_translated"
    translate_directory(input_directory, output_directory)
