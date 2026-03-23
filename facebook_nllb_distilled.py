# Load model directly
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

text = "Autoelectricians deal with a lot of things like motors, switches, and many practical expericments."
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

with open("nllb_distilled_output.txt", "w", encoding="utf-8") as f:
    f.write(tokenizer.decode(outputs[0], skip_special_tokens=True))