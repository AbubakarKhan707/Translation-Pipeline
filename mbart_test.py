from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load model + tokenizer
tokenizer = AutoTokenizer.from_pretrained("abdulwaheed1/english-to-urdu-translation-mbart")
model = AutoModelForSeq2SeqLM.from_pretrained("abdulwaheed1/english-to-urdu-translation-mbart")

# Input text
text = "An auto electrician is a specialist who focuses on the electrical systems and components of vehicles. Their job involves diagnosing, repairing, and installing electrical wiring, circuits, and electronic systems in cars, trucks, and other automobiles. They work with parts such as batteries, alternators, starters, lighting systems, air conditioning, and increasingly complex electronic features like sensors, GPS, alarms, and infotainment systems. With the rise of hybrid and electric vehicles, auto electricians also handle high-voltage systems, electric motors, and battery packs. Their role requires strong problem-solving skills, knowledge of diagnostic tools, and the ability to read wiring diagrams to ensure vehicles are safe, reliable, and meet modern technological standards."

# Tokenize input
inputs = tokenizer(text, return_tensors="pt", max_length=512)

# Generate translation
outputs = model.generate(**inputs, max_length=512)

# Decode output
translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(translation)

with open("mbart_output.txt", "w", encoding="utf-8") as f:
    f.write(translation)