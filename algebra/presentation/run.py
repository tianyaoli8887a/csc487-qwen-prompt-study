"""Generate each answer in a fresh chat and preserve the complete text."""
import json
import os

from huggingface_hub import snapshot_download
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def main():
    path = os.getenv("MODEL_PATH") or snapshot_download(
        "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        revision="50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b")
    model, tok = load(path)
    question = "How do you expand the square of the sum of two numbers?"
    tests = [("addition", "1 + 1"),
             ("addition_and_question", "1 + 1\n" + question),
             ("question_alone", question)]
    # Exclusive creation protects the saved responses from a second run.
    with open("responses.jsonl", "x", encoding="utf8") as output:
        for label, text in tests:
            chat = [{"role": "user", "content": text}]
            prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            answer = generate(model, tok, prompt=prompt, max_tokens=384,
                              sampler=make_sampler(temp=0.0), verbose=False)
            row = dict(condition=label, prompt=text, response=answer)
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)


if __name__ == "__main__":
    main()
