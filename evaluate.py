from rag import retrieve, answer

CASES = [
    ("How long do refunds take?", "refunds"),
    ("Where is my bill?", "receipt"),
    ("How do I report a broken item?", "damage"),
    ("What does the guarantee cover?", "warranty"),
    ("Can I change the destination?", "address"),
    ("Can I cancel before dispatch?", "cancel"),
    ("How long is standard shipping?", "shipping"),
    ("Can I return unused products?", "returns"),
    ("Where do I download invoices?", "receipt"),
    ("How long for repayment?", "refunds"),
    ("What is the deadline for a damaged shipment?", "damage"),
    ("How fast is express delivery?", "shipping"),
]
UNKNOWN = ["Do you sell gift cards?", "Which currencies are accepted?", "Is parking free?"]


def evaluate(expand):
    ranks = []
    for q, label in CASES:
        keys = [key for key, _ in retrieve(q, expand)]
        ranks.append(keys.index(label)+1 if label in keys else 0)
    return {"recall@3": sum(bool(r) for r in ranks)/len(ranks),
            "mrr@3": sum(1/r for r in ranks if r)/len(ranks)}


if __name__ == "__main__":
    print("BM25", evaluate(False))
    print("BM25 + aliases", evaluate(True))
    print("Correct source", sum(answer(q)["source"] == k for q,k in CASES), "/", len(CASES))
    print("Abstentions", sum(answer(q)["source"] is None for q in UNKNOWN), "/", len(UNKNOWN))
