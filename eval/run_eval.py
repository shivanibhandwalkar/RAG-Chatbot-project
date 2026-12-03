import json
from pathlib import Path
import time
from app.config import MIN_SCORE, TOP_K
from app.rag import answer
from app.store import search

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.json"
ABSTAIN_PHRASES = (
    "couldn't find",
    "could not find",
    "not found in the document",
    "no relevant information",
    "cannot answer from the provided",
)


def _is_hit(hit: dict, item: dict) -> bool:
    exp_source = item.get("expected_source")
    exp_page = item.get("expected_page")
    source_ok = (exp_source is None) or (hit.get("source") == exp_source)
    page_ok = (exp_page is None) or (hit.get("page") == exp_page)
    return source_ok and page_ok


def _is_abstained(reply_text: str) -> bool:
    low = (reply_text or "").lower()
    return any(phrase in low for phrase in ABSTAIN_PHRASES)


def main():
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"Missing {GOLDEN_PATH}. Create eval/golden.json first.")

    items = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if not items:
        raise ValueError("eval/golden.json is empty.")

    answerable_items = [x for x in items if x.get("answerable", True)]
    unanswerable_items = [x for x in items if not x.get("answerable", True)]

    hits_at_k = 0
    mrr_sum = 0.0
    latencies_ms = []

    print(f"Running eval on {len(items)} items (TOP_K={TOP_K}, MIN_SCORE={MIN_SCORE})...\n")

    for item in answerable_items:
        q = item["question"]
        doc_id = item.get("doc_id")

        t0 = time.perf_counter()
        raw_hits = search(q, k=TOP_K, doc_id=doc_id)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        filtered_hits = [h for h in raw_hits if h.get("score", 0.0) >= MIN_SCORE]

        rank_found = None
        for idx, h in enumerate(filtered_hits, start=1):
            if _is_hit(h, item):
                rank_found = idx
                break

        if rank_found is not None:
            hits_at_k += 1
            mrr_sum += 1.0 / rank_found
            status = f"HIT@{rank_found}"
        else:
            status = "MISS"

        top_score = filtered_hits[0]["score"] if filtered_hits else 0.0
        print(f"[{item['id']}] {status} | top_score={top_score:.3f} | {dt_ms:.1f} ms | {q}")

    abstain_correct = 0
    for item in unanswerable_items:
        q = item["question"]
        doc_id = item.get("doc_id")
        res = answer(q, doc_id)
        reply = res.get("answer", "") if isinstance(res, dict) else str(res)
        ok = _is_abstained(reply)
        if ok:
            abstain_correct += 1
        print(f"[{item['id']}] ABSTAIN={'PASS' if ok else 'FAIL'} | {q}")

    n_ans = len(answerable_items)
    n_unans = len(unanswerable_items)
    hit_rate = (hits_at_k / n_ans) if n_ans else 0.0
    mrr = (mrr_sum / n_ans) if n_ans else 0.0
    abstain_rate = (abstain_correct / n_unans) if n_unans else 0.0
    avg_ms = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0

    print("\n--- Summary ---")
    print(f"Hit Rate@{TOP_K}:      {hit_rate:.2%} ({hits_at_k}/{n_ans})")
    print(f"MRR@{TOP_K}:           {mrr:.4f}")
    print(f"Abstention Acc:      {abstain_rate:.2%} ({abstain_correct}/{n_unans})")
    print(f"Avg Retrieval Time:  {avg_ms:.1f} ms")


if __name__ == "__main__":
    main()