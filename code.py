# Step 0: Install libraries
!pip install -q sentence-transformers torch pandas scikit-learn transformers

# Step 1: Create Knowledge Base (KB)
kb_text = """
The Skyforge Guild is an organization of skyship engineers and inventors who reside in the floating city of Aerathis.
Founded over 300 years ago, the Guild maintains the airship docks, crafts levitation crystals, and trains apprentices
in the art of ether propulsion. Guild members wear bronze insignias shaped like wings and are known for their
precision craftsmanship.

The heart of the Guild’s technology lies in the Skyforge Core, a massive ether-reactor suspended beneath Aerathis.
It channels ambient aether from the surrounding skies to power airships and keep the city afloat. The reactor is tended
by the Core Keepers, a specialized branch of engineers who work in shifts around the clock.

Recently, a debate has arisen within the Guild: some engineers advocate replacing ether propulsion with storm-energy
conduits harnessed from lightning storms. However, traditionalists warn that unstable storm-energies could endanger
the delicate balance of Aerathis’ levitation. This controversy has led to political rifts among the senior engineers.
"""

# Step 2: Chunk, Embed, and Index
from sentence_transformers import SentenceTransformer
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from transformers import pipeline

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Split KB into chunks (paragraphs)
kb_chunks = [chunk.strip() for chunk in kb_text.split("\n") if chunk.strip()]

# Generate embeddings
embeddings = embedder.encode(kb_chunks)

# Store in a DataFrame
kb_index = pd.DataFrame({
    "chunk": kb_chunks,
    "embedding": list(embeddings)
})

kb_index

# Step 3: Retrieval function
def retrieve_relevant_chunks(query, top_k=2):
    query_emb = embedder.encode([query])
    similarities = cosine_similarity(query_emb, np.stack(kb_index["embedding"]))[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [kb_index.iloc[i]["chunk"] for i in top_indices]

# Step 4: Generation function (LLM augmentation)
# Load small generative model
generator = pipeline("text2text-generation", model="google/flan-t5-small")

def answer_query(query, top_k=2, max_new_tokens=100):
    retrieved_chunks = retrieve_relevant_chunks(query, top_k=top_k)
    context = "\n".join(retrieved_chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    response = generator(prompt, max_new_tokens=max_new_tokens)[0]["generated_text"]
    return response, retrieved_chunks

# Step 5: Test Cases

# Test Case 1: Factual (directly in KB)
query1 = "Who maintains the airship docks in Aerathis?"
ans1, chunks1 = answer_query(query1)
print("Q1:", query1)
print("Retrieved Context:", chunks1)
print("Answer:", ans1)

# Test Case 2: Foil / General (not in KB)
query2 = "Who is the current ruler of Aerathis?"
ans2, chunks2 = answer_query(query2)
print("\nQ2:", query2)
print("Retrieved Context:", chunks2)
print("Answer:", ans2)

# Test Case 3: Synthesis (combine info from multiple chunks)
query3 = "Why do some engineers oppose storm-energy conduits?"
ans3, chunks3 = answer_query(query3)
print("\nQ3:", query3)
print("Retrieved Context:", chunks3)
print("Answer:", ans3)
