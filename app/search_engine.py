def semantic_search(vector_store, query, top_k=5):
    """Run a similarity search and return results ranked by relevance.

    Returns a list of dicts with keys: content, source, relevance, distance.
    Results are ordered from most to least relevant.
    """
    results = vector_store.similarity_search_with_score(query, k=top_k)
    formatted = []
    for doc, score in results:
        distance = float(score)
        relevance = 1.0 / (1.0 + distance)
        formatted.append(
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "relevance": round(relevance, 4),
                "distance": round(distance, 4),
            }
        )
    return formatted
