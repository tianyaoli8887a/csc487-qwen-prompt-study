"""Score a saved run on any computer, no packages or model required."""
import csv, json, sys
from pathlib import Path

split = sys.argv[1] if len(sys.argv) > 1 else "test"
data = [json.loads(s) for s in Path(f"data/{split}.jsonl").read_text().splitlines()]
with open(f"{split}_answers.csv", encoding="utf8") as file:
    rows = list(csv.DictReader(file))
assert [(r["id"],r["key"]) for r in rows] == [(q["id"],q["answerKey"]) for q in data]
print("Condition    Correct   Accuracy   Fixed   Lost   Net")
for name in ["none","matched","shuffled","retrieved"]:
    correct = sum(r[name] == r["key"] for r in rows)
    fixed = sum(r["none"] != r["key"] == r[name] for r in rows)
    lost = sum(r["none"] == r["key"] != r[name] for r in rows)
    print(f"{name:11} {correct:4}/{len(rows)} {correct/len(rows):9.1%} {fixed:6} {lost:6} {fixed-lost:+5}")
hits = sum(r["retrieved_fact"] == q["fact1"] for r,q in zip(rows,data))
print("Exact retrieval matches:",hits,"of",len(rows))
for exact in [True,False]:
    group = [r for r,q in zip(rows,data) if (r["retrieved_fact"] == q["fact1"]) == exact]
    print("Exact match" if exact else "Different wording", len(group), "questions")
    for name in ["none","matched","retrieved"]:
        print(" ", name, sum(r[name] == r["key"] for r in group), "correct")
