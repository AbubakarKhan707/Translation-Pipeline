# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("translation", model="facebook/nllb-200-distilled-600M")

# translating english to urdu
print(pipe("", src_lang="eng_Latn", tgt_lang="urd_Arab"))