from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
import json

# Load data
with open("qa_pairs.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Create text pairs
texts = [f"Q: {d['question']} A: {d['answer']}" for d in data]

# Embed
model = SentenceTransformer("intfloat/e5-large-v2")
embeddings = model.encode(texts, normalize_embeddings=True)

# Cluster semantically
clusterer = AgglomerativeClustering(n_clusters=None, distance_threshold=0.3, linkage='average')
labels = clusterer.fit_predict(embeddings)

# Keep one per cluster
seen = set()
unique_data = []
for i, label in enumerate(labels):
    if label not in seen:
        seen.add(label)
        unique_data.append(data[i])

print(f"Removed {len(data) - len(unique_data)} duplicates")

with open("deduplicated_qa.json", "w") as f:
    json.dump(unique_data, f, indent=2)
