# Ranked Retrieval System (TF-IDF)

Ranks documents by how well they match a free-text query, using TF-IDF term weights.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154f5b)
![Last commit](https://img.shields.io/github/last-commit/EyadH01/Ranked---Retrieval-System-)

## Overview

Boolean search only says whether a document matches. This project goes one step further and orders the results, so the most relevant documents come first.

## Key features

- Preprocessing: lowercasing, stopword removal, Porter stemming
- TF-IDF weight for every term in every document
- Query scoring by summing the TF-IDF weights of query terms
- Returns document IDs sorted by relevance

## Getting started

```bash
git clone https://github.com/EyadH01/Ranked---Retrieval-System-.git
cd Ranked---Retrieval-System-
pip install nltk
python tfidf_search_system.py
```

## Usage

```python
from tfidf_search_system import calculate_tf_idf, search

documents = {
    1: "Artificial intelligence is a branch of computer science",
    2: "Machine learning is a subfield of artificial intelligence",
    3: "Natural language processing is a technique for computers to understand human language",
}
tf_idf = calculate_tf_idf(documents)
print(search("machine learning natural language processing", documents, tf_idf))   # [3, 2, 1]
```

## Project structure

```
tfidf_search_system.py   preprocessing, TF-IDF, search and example
```

## Roadmap

- Cosine similarity between query and document vectors
- Precompute document frequencies for faster indexing

## Author

[Eyad Harb](https://github.com/EyadH01)
