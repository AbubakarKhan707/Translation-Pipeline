from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "Helsinki-NLP/opus-mt-en-ur"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = "Autoelectricians deal with a lot of things like motors, switches, and many practical expericments."
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

with open("output.txt", "w", encoding="utf-8") as f:
    f.write(tokenizer.decode(outputs[0], skip_special_tokens=True))