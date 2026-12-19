"""Rebuild data/ from the official OpenBookQA archive (Python standard library)."""
import hashlib, json, random, sys, urllib.request, zipfile
from pathlib import Path

archive = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("OpenBookQA.zip")
if not archive.exists():
    url = "https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip"
    urllib.request.urlretrieve(url, archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != "82368cf05df2e3b309c17d162e10b888b4d768fad6e171e0a041954c8553be46":
    sys.exit("Archive checksum mismatch. Use the September 2018 OpenBookQA release.")
data = Path("data")
data.mkdir(exist_ok=True)
root = "OpenBookQA-V1-Sep2018/Data/"
with zipfile.ZipFile(archive) as z:
    facts = [s.strip().strip('"') for s in z.read(root+"Main/openbook.txt").decode().splitlines() if s.strip()]
    (data / "facts.txt").write_text("\n".join(facts)+"\n", encoding="utf8")
    print(len(facts), "facts")
    for split, n in [("dev", 10), ("test", 200)]:
        rows = [json.loads(s) for s in z.open(root+f"Additional/{split}_complete.jsonl")]
        valid = [q for q in rows if q.get("fact1","").strip()]
        # Reset the generator independently on each split. No replacement.
        sample = random.Random(487).sample(valid, n)
        if len({q["id"] for q in sample}) != n:
            raise ValueError("Duplicate sampled ID")
        with (data / f"{split}.jsonl").open("w", encoding="utf8") as out:
            for q in sample:
                if q["fact1"] not in facts or q["answerKey"] not in list("ABCD"):
                    raise ValueError("Missing fact or invalid answer key")
                if [c["label"] for c in q["question"]["choices"]] != list("ABCD"):
                    raise ValueError("Unexpected choice order")
                item = {k:q[k] for k in ["id","question","fact1","answerKey"]}
                print(json.dumps(item, ensure_ascii=False), file=out)
        print(split, len(rows), "total,", len(rows)-len(valid), "excluded,", n, "sampled")
