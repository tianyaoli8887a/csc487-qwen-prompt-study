"""Regenerate the predictions in a clean directory. Never replace the originals."""
import argparse
import importlib.util
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="New, unused output directory")
    p.add_argument("--archive", type=Path, help="Optional official source ZIP")
    args = p.parse_args()
    dest = args.dest.resolve()
    if dest.exists():
        p.error("Choose a new directory. The destination already exists.")
    if args.archive and not args.archive.is_file():
        p.error("Cannot read the OpenBookQA archive")
    if sys.flags.optimize:
        p.error("Run without -O so the historical scripts check all input assertions.")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        p.error("Full replay needs Apple silicon. Use analyze.py for offline scoring.")
    for dependency in ("mlx", "mlx_lm", "huggingface_hub"):
        if not importlib.util.find_spec(dependency):
            p.error(f"Missing {dependency}. Install requirements.txt or use analyze.py.")
    if os.getenv("MODEL_PATH"):
        local = Path(os.environ["MODEL_PATH"]).expanduser().resolve()
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (local / name).is_file():
                p.error(f"Missing {name} in MODEL_PATH")
        if local.name != "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b":
            p.error("MODEL_PATH must point to the pinned snapshot directory in README.md.")
        os.environ["MODEL_PATH"] = str(local)
    dest.mkdir(parents=True)
    different = []

    def run(folder, script, *options):
        print("Running", folder, script, *options, flush=True)
        subprocess.run([sys.executable, str(ROOT / folder / script), *options],
                       cwd=dest / folder, check=True)

    def compare(relative):
        if (ROOT / relative).read_bytes() != (dest / relative).read_bytes():
            different.append(str(relative))
            print("DIFF", relative, flush=True)
        else:
            print("MATCH", relative, flush=True)

    science = dest / "science"
    science.mkdir()
    if args.archive:
        run("science", "prepare.py", str(args.archive.resolve()))
        for name in ("dev.jsonl", "test.jsonl", "facts.txt"):
            compare(Path("science/data") / name)
        if different:
            raise ValueError("Preprocessing changed the inputs. Inspect before inference.")
    else:
        shutil.copytree(ROOT / "science/data", science / "data")
    for split in ("dev", "test"):
        run("science", "run.py", split)
        compare(Path("science") / (split + "_answers.csv"))
    for kind, output in (("presentation", "responses.jsonl"),
                         ("derivation", "answer.json"),
                         ("extension", "responses.jsonl")):
        folder = Path("algebra") / kind
        (dest / folder).mkdir(parents=True)
        run(folder, "run.py")
        compare(folder / output)
    if different:
        sys.exit("Outputs differ. Inspect " + ", ".join(different))
    print("All prediction files match byte for byte.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Replay stopped. Partial outputs kept. {error}")
