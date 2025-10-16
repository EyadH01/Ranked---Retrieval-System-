# -*- coding: utf-8 -*-
"""
TF-IDF Based Document Retrieval System
Author: Eyad Harb
Description: A Python system that ranks documents based on TF-IDF similarity to a query.
"""

from collections import defaultdict
from math import log
from nltk.stem import PorterStemmer

def tokenize(text):
    """
    Preprocesses text by converting to lowercase, removing stop words, and applying stemming.

    Args:
        text (str): Text to preprocess

    Returns:
        list: List of processed tokens
    """
    stop_words = set([
        "the", "a", "is", "of", "and", "to", "in", "on", "for", "with", "as", "by"
    ])
    stemmer = PorterStemmer()
    return [stemmer.stem(word.lower()) for word in text.split() if word.lower() not in stop_words]

def calculate_tf_idf(documents):
    """
    Calculates TF-IDF scores for each term in each document.

    Args:
        documents (dict): Keys are doc_ids, values are document texts

    Returns:
        dict: Keys are terms, values are dictionaries mapping doc_id to TF-IDF score
    """
    tf_idf = defaultdict(dict)
    total_documents = len(documents)
    for doc_id, text in documents.items():
        word_count = {}
        for word in tokenize(text):
            word_count[word] = word_count.get(word, 0) + 1
        for word, count in word_count.items():
            tf = count / sum(word_count.values())
            idf = log(total_documents / (1 + sum(word in tokenize(doc) for doc in documents.values())))
            tf_idf[word][doc_id] = tf * idf
    return tf_idf

def search(query, documents, tf_idf):
    """
    Ranks documents based on TF-IDF similarity to a query.

    Args:
        query (str): User query
        documents (dict): Keys are doc_ids, values are document texts
        tf_idf (dict): TF-IDF scores per term

    Returns:
        list: List of doc_ids sorted by relevance
    """
    query_terms = tokenize(query)
    doc_scores = {doc_id: 0 for doc_id in documents}
    for term in query_terms:
        for doc_id in tf_idf.get(term, {}):
            doc_scores[doc_id] += tf_idf[term][doc_id]
    return sorted(doc_scores, key=doc_scores.get, reverse=True)

# Example usage
if __name__ == "__main__":
    documents = {
        1: "Artificial intelligence is a branch of computer science",
        2: "Machine learning is a subfield of artificial intelligence",
        3: "Natural language processing is a technique for computers to understand human language",
    }

    tf_idf = calculate_tf_idf(documents)
    query = "machine learning natural language processing"
    ranked_documents = search(query, documents, tf_idf)

    print("Ranked documents based on TF-IDF:")
    for doc_id in ranked_documents:
        print(f" - Document {doc_id}: {documents[doc_id]}")
