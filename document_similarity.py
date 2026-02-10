from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample documents
doc1 = """
Artificial Intelligence is transforming industries by enabling machines to learn from data.
"""

doc2 = """
Machine learning and AI are changing industries through data-driven decision making.
"""

doc3 = """
Football is a popular sport played worldwide with millions of fans.
"""

documents = [doc1, doc2, doc3]

# Convert documents into TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(documents)

# Compute similarity matrix
similarity_matrix = cosine_similarity(tfidf_matrix)

print("📊 Document Similarity Matrix:\n")
print(similarity_matrix)

# Compare doc1 with others
print("\nSimilarity between Doc1 and Doc2:",
      round(similarity_matrix[0][1], 3))

print("Similarity between Doc1 and Doc3:",
      round(similarity_matrix[0][2], 3))
