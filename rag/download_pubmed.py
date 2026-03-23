from Bio import Entrez
from tqdm import tqdm
import time
import json

Entrez.email = "your_email@example.com"

query = "Alzheimer disease MRI biomarkers"

max_results = 5000

handle = Entrez.esearch(
    db="pubmed",
    term=query,
    retmax=max_results
)

record = Entrez.read(handle)
id_list = record["IdList"]

abstracts = []

print("Downloading abstracts...")

for pmid in tqdm(id_list):

    try:
        fetch = Entrez.efetch(
            db="pubmed",
            id=pmid,
            rettype="abstract",
            retmode="text"
        )

        text = fetch.read()

        abstracts.append({
            "pmid": pmid,
            "text": text
        })

        time.sleep(0.1)

    except:
        continue

with open("rag/pubmed_abstracts.json","w") as f:
    json.dump(abstracts,f)

print("Downloaded",len(abstracts),"abstracts")