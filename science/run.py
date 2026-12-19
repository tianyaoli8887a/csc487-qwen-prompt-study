"""Score the same questions four ways on an Apple silicon Mac."""
import csv, json, os, re, sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from huggingface_hub import snapshot_download

if len(sys.argv) != 2 or sys.argv[1] not in ("dev", "test"):
    sys.exit("Usage: python run.py dev|test")
split = sys.argv[1]
rows = [json.loads(s) for s in Path(f"data/{split}.jsonl").read_text().splitlines()]
facts = Path("data/facts.txt").read_text().splitlines()
labels = "ABCD"
path = os.getenv("MODEL_PATH") or snapshot_download(
    "mlx-community/Qwen3-4B-Instruct-2507-4bit", revision="50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b")
model, tok = load(path)
ids = [tok.encode(c, add_special_tokens=False) for c in labels]
# A single logit represents a letter only if the tokenizer uses one token.
if not all(len(x) == 1 for x in ids):
    sys.exit("All answer letters must be single tokens.")
letter_ids = mx.array([x[0] for x in ids])

def words(text):
    return set(re.findall(r"[a-z]+", text.lower())) - set(
        "a an the of to is are was were be in on for and or it this that which what would will".split())

def retrieve(question):
    # Jaccard overlap on the stem plus all four options, never the key.
    query = words(question)
    def score(fact):
        terms = words(fact)
        return len(query & terms) / max(1, len(query | terms))
    return max(facts, key=score)  # First fact wins a tie.

def answer(question, fact):
    context = f"Fact: {fact}\n" if fact else ""
    text = context + question + "\nAnswer with only one letter: A, B, C, or D."
    chat = [{"role": "user", "content": text}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    tokens = mx.array([tok.encode(prompt, add_special_tokens=False)])
    # This pass has no KV cache or answers from any prior prompt.
    scores = model(tokens)[0, -1, letter_ids]
    return labels[mx.argmax(scores).item()]

with open(f"{split}_answers.csv", "x", newline="", encoding="utf8") as out:
    writer = csv.writer(out)
    writer.writerow(["id","key","none","matched","shuffled","retrieved","shuffled_id","retrieved_fact"])
    for i, row in enumerate(rows):
        q = row["question"]
        choices = [c["label"] + ". " + c["text"] for c in q["choices"]]
        question = "\n".join([q["stem"]] + choices)
        # Same set of sentences, reassigned by one position with wraparound.
        other = rows[(i+1) % len(rows)]
        if other["fact1"] == row["fact1"]:
            raise ValueError("The rotation assigned an identical fact.")
        found = retrieve(q["stem"] + " " + " ".join(c["text"] for c in q["choices"]))
        contexts = ["", row["fact1"], other["fact1"], found]
        answers = [answer(question, fact) for fact in contexts]
        writer.writerow([row["id"], row["answerKey"], *answers, other["id"], found])
        out.flush()
        if (i+1) % 10 == 0:
            print(split, i+1, "questions complete", flush=True)
