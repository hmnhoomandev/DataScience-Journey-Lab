from __future__ import annotations

import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def basic_nlp_report(texts: list[str]) -> dict[str, object]:
    clean_texts = [text for text in texts if isinstance(text, str) and text.strip()]
    joined = " ".join(clean_texts).lower()
    tokens = re.findall(r"[a-zA-Z][a-zA-Z']+", joined)
    stop = {"the", "a", "an", "and", "or", "to", "of", "in", "for", "is", "it", "with", "on", "this", "that"}
    keywords = Counter(token for token in tokens if token not in stop).most_common(15)
    output: dict[str, object] = {
        "documents": len(clean_texts),
        "tokens": len(tokens),
        "unique_terms": len(set(tokens)),
        "top_keywords": pd.DataFrame(keywords, columns=["term", "count"]),
    }
    if clean_texts:
        tfidf = TfidfVectorizer(max_features=15, stop_words="english")
        matrix = tfidf.fit_transform(clean_texts)
        output["tfidf_terms"] = pd.DataFrame(
            {"term": tfidf.get_feature_names_out(), "average_tfidf": matrix.mean(axis=0).A1}
        ).sort_values("average_tfidf", ascending=False)
        bow = CountVectorizer(max_features=15, stop_words="english")
        bow_matrix = bow.fit_transform(clean_texts)
        output["bag_of_words"] = pd.DataFrame(
            {"term": bow.get_feature_names_out(), "count": bow_matrix.sum(axis=0).A1}
        ).sort_values("count", ascending=False)
    return output
