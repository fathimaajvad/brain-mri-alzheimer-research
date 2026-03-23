from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

from rag.web_search import search_web
from rag.web_scraper import scrape_page

model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve_live_context(query):

    urls = search_web(query)

    documents = []

    for url in urls:

        text = scrape_page(url)

        if len(text) > 200:

            documents.append(text)

    embeddings = model.encode(documents)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    query_embedding = model.encode([query])

    distances, indices = index.search(np.array(query_embedding), 3)

    results = [documents[i][:500] for i in indices[0]]

    return results