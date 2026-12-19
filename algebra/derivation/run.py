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
    # The prompt sets the goal but supplies neither a formula nor a law.
    question = ("Starting from 1 + 1, derive the expansion of the square "
                "of the sum of two numbers.")
    chat = [{"role": "user", "content": question}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    answer = generate(model, tok, prompt=prompt, max_tokens=768,
                      sampler=make_sampler(temp=0.0), verbose=False)
    with open("answer.json", "x", encoding="utf8") as output:
        json.dump(dict(prompt=question, response=answer), output, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
