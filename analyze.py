"""Score the saved experiment offline using only the Python standard library."""
import argparse
from collections import Counter
import csv
import json
from math import comb
from pathlib import Path
import re
import sys

from algebra.extension.run import cases

HOME = Path(__file__).resolve().parent
LABELS = ["A", "B", "C", "D"]
CONDITIONS = ("none", "matched", "retrieved", "shuffled")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def paired(pairs):
    """Count within-item changes. No pooling across experiments."""
    pairs = list(pairs)
    require(len(pairs) > 0, "Empty comparison")
    cells = Counter(pairs)
    plus, minus = cells[False, True], cells[True, False]
    return dict(n=len(pairs), before=cells[True, True] + minus,
                after=cells[True, True] + plus, both_right=cells[True, True],
                gain=plus, loss=minus, both_wrong=cells[False, False],
                change_pp=round(100 * (plus - minus) / len(pairs), 4))


def exact_p(gain, loss):
    """Two-sided conditional binomial test for discordant science pairs."""
    n = gain + loss
    low = min(gain, loss)
    return min(1.0, 2 * sum(comb(n, k) for k in range(low + 1)) / 2**n)


def terms(text):
    stop = set("a an the of to is are was were be in on for and or it this that which what would will".split())
    return set(re.findall("[a-z]+", text.lower())) - stop


def science(folder, split):
    """Check labels, source and order. Independently verify control sentences."""
    qs = read_lines(folder / "data" / (split + ".jsonl"))
    facts = (folder / "data/facts.txt").read_text(encoding="utf8").splitlines()
    with (folder / (split + "_answers.csv")).open(encoding="utf8", newline="") as f:
        rs = list(csv.DictReader(f))
    count = {"dev": 10, "test": 200}[split]
    require(len(qs) == len(rs) == count and len(facts) == 1326, f"Bad {split} counts")
    require(len({q["id"] for q in qs}) == count, f"Duplicate {split} ID")
    words = [terms(f) for f in facts]
    repeats = Counter(q["fact1"] for q in qs)
    rows = []
    for j, (q, r) in enumerate(zip(qs, rs)):
        tag, key = q["id"], q["answerKey"]
        choices = q["question"]["choices"]
        require([c["label"] for c in choices] == LABELS, f"Choice order at {tag}")
        require(r["id"] == tag and r["key"] == key and key in LABELS, f"Key mismatch at {tag}")
        require(q["fact1"].strip() and q["fact1"] in facts, f"Invalid fact at {tag}")
        require(all(r[k] in LABELS for k in CONDITIONS), f"Bad prediction at {tag}")
        other = qs[(j + 1) % count]
        require(r["shuffled_id"] == other["id"] and other["fact1"] != q["fact1"],
                f"Rotation mismatch at {tag}")
        query = terms(" ".join([q["question"]["stem"]] + [c["text"] for c in choices]))
        scores = [len(query & w) / max(1, len(query | w)) for w in words]
        best = max(scores)
        require(facts[scores.index(best)] == r["retrieved_fact"], f"Search mismatch at {tag}")
        if r["retrieved_fact"] == q["fact1"]:
            require(r["retrieved"] == r["matched"], f"Identical prompts differ at {tag}")
        rows.append(dict(id=tag, key=key, **{k: r[k] for k in CONDITIONS},
                         single_use=repeats[q["fact1"]] == 1,
                         exact_retrieval=r["retrieved_fact"] == q["fact1"],
                         tied=scores.count(best) > 1))
    def compare(name, subset):
        return paired((r["none"] == r["key"], r[name] == r["key"]) for r in subset)
    stats = {name: compare(name, rows) for name in CONDITIONS[1:]}
    stats["distinct_facts"] = len(repeats)
    stats["changed_letters"] = sum(r["none"] != r["matched"] for r in rows)
    stats["ties"] = sum(r["tied"] for r in rows)
    stats["single_use"] = compare("matched", [r for r in rows if r["single_use"]])
    for value in (True, False):
        group = [r for r in rows if r["exact_retrieval"] == value]
        if group:
            stats["exact" if value else "other"] = {
                k: compare(k, group) for k in ("retrieved", "matched")}
    stats["retrieved_to_matched"] = paired(
        (r["retrieved"] == r["key"], r["matched"] == r["key"]) for r in rows)
    if split == "test":
        single = stats["single_use"]
        stats["single_exact_p"] = exact_p(single["gain"], single["loss"])
        stats["matched_exact_p"] = exact_p(stats["matched"]["gain"], stats["matched"]["loss"])
    return stats, rows


def polynomial(reply):
    """Parse the observed three-term notation without executing generated text.

    Accept optional left sides, Unicode/caret exponents and permuted terms.
    Flag unfamiliar notation for manual review instead of inventing a score.
    """
    rhs = reply.rsplit("=", 1)[-1].replace("²", "^2").replace("−", "-")
    rhs = "".join(rhs.split())
    token = re.compile(r"([+-]?)([0-9]*)(a\^2|ab|ba|b\^2)")
    values = {}
    pos = 0
    while pos < len(rhs):
        found = token.match(rhs, pos)
        require(found is not None, f"Review unrecognized output {reply!r}")
        sign, digits, name = found.groups()
        if name == "ba":
            name = "ab"
        require((pos == 0 or sign) and name not in values, f"Check terms in {reply!r}")
        values[name] = (-1 if sign == "-" else 1) * int(digits or 1)
        pos = found.end()
    require(len(values) == 3, f"Review incomplete output {reply!r}")
    return values["a^2"], values["ab"], values["b^2"]


def algebra(folder):
    saved = read_lines(folder / "extension/responses.jsonl")
    plan = list(cases())
    require(len(saved) == len(plan) == 48, "Expected 48 algebra records")
    out = []
    for spec, row in zip(plan, saved):
        require(all(row[k] == v for k, v in spec.items()), f"Wrong prompt at {spec['item']}")
        m, n, sign = row["m"], row["n"], row["sign"]
        a, cross, b = polynomial(row["response"])
        target = (m*m, sign*2*m*n, n*n)
        out.append(dict(item=row["item"], prefix=row["prefix"], sign=sign,
                        a2=a, ab=cross, b2=b, expected_a2=target[0], expected_ab=target[1],
                        expected_b2=target[2], correct=(a, cross, b) == target))
    pairs = list(zip(out[::2], out[1::2]))
    require(len({x["item"] for x, y in pairs if x["item"] == y["item"]}) == 24,
            "Lost algebra pairing")
    stats = {label: paired((x["correct"], y["correct"]) for x, y in pairs
                           if sign is None or sign == x["sign"])
             for label, sign in (("all", None), ("sum", 1), ("difference", -1))}
    stats["text_changes"] = sum(x["response"] != y["response"]
                                for x, y in zip(saved[::2], saved[1::2]))
    changed = [(x, y) for x, y in pairs if x["ab"] != y["ab"]]
    stats["middle_changes"] = len(changed)
    stats["changed_still_wrong"] = sum(not x["correct"] and not y["correct"] for x, y in changed)
    stats["wrong_outer"] = sum(r["a2"] != r["expected_a2"] or
                               r["b2"] != r["expected_b2"] for r in out)
    stats["wrong_sign"] = sum(r["ab"] * r["sign"] <= 0 for r in out)
    stats["wrong_magnitude"] = sum(abs(r["ab"]) != abs(r["expected_ab"]) for r in out)
    return stats, out


def original_prompts(folder):
    """Text checks for saved evidence. The derivation itself was read qualitatively."""
    rows = read_lines(folder / "presentation/responses.jsonl")
    q = "How do you expand the square of the sum of two numbers?"
    require([r["prompt"] for r in rows] == ["1 + 1", "1 + 1\n" + q, q], "Prompt mismatch")
    responses = [r["response"] for r in rows]
    follow = json.loads((folder / "derivation/answer.json").read_text(encoding="utf8"))
    require(follow["prompt"] == "Starting from 1 + 1, derive the expansion of the square "
            "of the sum of two numbers.", "Derivation prompt mismatch")
    return {"bare_response": responses[0],
            "literal_identity": ["(a+b)^2=a^2+2ab+b^2" in "".join(t.split()) for t in responses],
            "two_questions": "your second question" in responses[1],
            "derivation_mentions": [s for s in ("distributive property", "multiplication is commutative")
                                    if s in follow["response"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HOME, help="Repository or replay directory")
    parser.add_argument("--out", type=Path, help="Write tables in a new directory")
    args = parser.parse_args()
    d = args.data
    dev, dr = science(d / "science", "dev")
    test, tr = science(d / "science", "test")
    require(not {r["id"] for r in dr} & {r["id"] for r in tr}, "Dev/test overlap")
    ext, ar = algebra(d / "algebra")
    stats = dict(test=test, dev=dev, original=original_prompts(d / "algebra"), extension=ext)
    results = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    for section in (test["matched"], test["retrieved"], test["shuffled"], ext["all"]):
        print(json.dumps(section))
    print("Exact paired p (matched facts)", round(test["matched_exact_p"], 7))
    print("Errors in outer terms, middle sign, middle magnitude",
          ext["wrong_outer"], ext["wrong_sign"], ext["wrong_magnitude"])
    print("Presentation", stats["original"])
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "summary.json").write_text(results, encoding="utf8")
        for name, rows in (("test", tr), ("dev", dr), ("algebra", ar)):
            with (args.out / (name + ".csv")).open("x", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    elif d == HOME:
        require(results == (HOME / "results/summary.json").read_text(encoding="utf8"),
                "Results differ from the reference tables. Run with --out to inspect.")
        print("Saved summary reproduced.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        sys.exit(f"Analysis stopped. {error}")
