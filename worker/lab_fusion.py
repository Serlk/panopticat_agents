"""Pure rank fusion shared by retrieval and offline model evaluation."""


def contribution(row, lexical_score, cosine, question, state):
    similarity = max(0, cosine)
    if question and state in ("NPU", "CACHE") and lexical_score < 3:
        return (
            min(1.0, lexical_score) * 0.45
            + similarity * 2
            + 0.20 * ("suggestion" in row)
        )
    return lexical_score + similarity


def fusion_rank(rows, hits, scores, question, state):
    def ranking(i):
        return contribution(rows[i], hits.get(i, 0), scores.get(i, 0), question, state)

    return sorted(
        (i for i in range(len(rows)) if i in hits or scores.get(i, -1) >= 0.35),
        key=lambda i: -ranking(i),
    )
