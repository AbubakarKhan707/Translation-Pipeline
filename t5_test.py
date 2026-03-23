import os
from huggingface_hub import InferenceClient
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load model + tokenizer
tokenizer = AutoTokenizer.from_pretrained("HaiderSultanArc/t5-small-english-to-urdu")
model = AutoModelForSeq2SeqLM.from_pretrained("HaiderSultanArc/t5-small-english-to-urdu")

# Input text
text = "Autoelectricians deal with a lot of things like motors, switches, and many practical expericments."

# Tokenize input
inputs = tokenizer(text, return_tensors="pt")

# Generate translation
outputs = model.generate(**inputs, max_length=128)

# Decode output
translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(translation)

with open("output.txt", "w", encoding="utf-8") as f:
    f.write(translation)