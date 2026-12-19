"""Paired binomial test. Do not send answer keys to the model."""
import json
import os
from pathlib import Path

PAIRS = [(1,1),(2,3),(4,7),(9,5),(11,13),(17,14),(23,31),(47,26),
         (53,68),(79,87),(124,137),(253,169)]
REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"


def cases():
    for m, n in PAIRS:
        for operation, sign in (("sum", 1), ("difference", -1)):
            first = (str(m) if m != 1 else "") + "a"
            second = (str(n) if n != 1 else "") + "b"
            q = (f"Expand the square of the {operation} of {first} and {second}. "
                 "Give only the expanded polynomial on one line.")
            for prefix in (False, True):
                yield dict(item=f"{operation}-{m}-{n}", m=m, n=n, sign=sign,
                           prefix=prefix, prompt=("1 + 1\n" if prefix else "") + q)


def main():
    from huggingface_hub import snapshot_download
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    path = os.getenv("MODEL_PATH") or snapshot_download(
        "mlx-community/Qwen3-4B-Instruct-2507-4bit", revision=REVISION)
    model, tokenizer = load(path)
    with Path("responses.jsonl").open("x", encoding="utf8") as out:
        for case in cases():
            chat = [{"role": "user", "content": case["prompt"]}]
            prompt = tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True)
            reply = generate(model, tokenizer, prompt=prompt, max_tokens=128,
                             sampler=make_sampler(temp=0.0), verbose=False)
            print(json.dumps(dict(case, response=reply), ensure_ascii=False),
                  file=out, flush=True)
            print(case["item"], case["prefix"], repr(reply), flush=True)


if __name__ == "__main__":
    main()
