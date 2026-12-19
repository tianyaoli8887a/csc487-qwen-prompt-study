# What Does One Extra Line Give Qwen?

[Results](results/summary.json) · [Science questions](science/data/test.jsonl) · [Algebra responses](algebra/extension/responses.jsonl)

I kept each question fixed and changed the line above it. The first study used elementary science questions. The second study looked at what followed the expression `1 + 1` when I included or omitted a question about the square of a sum.

## Reproduce the results

Run these commands from this directory. Python 3.9 or later is sufficient for scoring. All saved inputs and predictions are included. No installation, account, model, GPU or network is required for this step.

```sh
python3 -B analyze.py
python3 -B -m unittest -v test_analysis
```

The analysis checks the question order and keys, verifies the two control sentences on each item, reads the raw algebra responses and compares the computed summary to the saved one. To export the tables, choose a new directory.

```sh
python3 -B analyze.py --out my-tables
diff -r results my-tables
```

| Comparison | Correct before | Correct after | Wrong to right | Right to wrong |
| --- | ---: | ---: | ---: | ---: |
| No fact to associated fact | 163/200 | 178/200 | 21 | 6 |
| No fact to word overlap | 163/200 | 162/200 | 15 | 16 |
| No fact to another item's fact | 163/200 | 154/200 | 10 | 19 |
| Algebra question to the same question after 1 + 1 | 12/24 | 13/24 | 1 | 0 |

The primary science comparison is the first row. The last row is an extension run after the presentation. The original three prompts and the separate derivation are qualitative observations. They are outside the denominator of 24.

## How to read the evidence

- **Science.** [Preparation](science/prepare.py) loads the September 2018 archive. It checks SHA-256, keeps nonblank `fact1` values and resets Python's seed to 487 for each split. Both splits contained 500 eligible rows. The local [development sample](science/data/dev.jsonl) contains 10 questions for checking the pipeline. The [test sample](science/data/test.jsonl) contains 200. They share no IDs. No model training was performed.
- [Science inference](science/run.py) runs four independent prompts per item. `none` is the unprefixed baseline. `matched` supplies the dataset fact. `retrieved` uses the first maximum Jaccard overlap with the question and options among [1,326 facts](science/data/facts.txt). `shuffled` is a one-position rotation, with wraparound, of facts in the fixed sample order. Each prefixed prompt begins with `Fact: ` and the fact, followed by a newline. The instruction and four options are constant. The model sees no answer labels other than the four candidate letters. The highest next-token logit among A–D determines the recorded choice.
- [Saved test choices](science/test_answers.csv) include the rotated source ID and retrieved text. Look up 1568 and 1137 to check the examples. [Paired rows](results/test.csv) flag single-use facts, ties and exact retrieval. Two wrong-to-wrong switches account for the difference between 29 letter changes and 27 changes in correctness. The exact two-sided McNemar calculation doubles the smaller tail of a fair binomial over discordant pairs, capped at 1. Repeated facts motivate the single-use sensitivity check.
- **Initial algebra prompts.** Read the full [three replies](algebra/presentation/responses.jsonl) and [derivation](algebra/derivation/answer.json). Text matches in the analysis are navigation checks. The interpretation of the proof relies on reading the answer. The geometric example is an illustration in the paper.
- **Algebra extension.** The [design](algebra/extension/protocol.txt) and [prompt generator](algebra/extension/run.py) fix twelve coefficient pairs, two signs and two prompt conditions. [Raw responses](algebra/extension/responses.jsonl) record the complete English prompt and answer. Only the prompt string is sent. The [scored table](results/algebra.csv) compares coefficients with the integer targets `m*m`, `sign*2*m*n` and `n*n`. For the 48 observed replies, the parser reads the expression after an optional equals sign, handles superscript or caret notation and preserves signs. It never executes generated text. Unfamiliar notation in a new run stops scoring for manual review under the original protocol. No rows are silently dropped.

## Regenerate all model responses

The reference machine was an Apple M4 Pro Mac with 24 GiB unified memory, macOS 26.6.2, Python 3.13.15 and MLX with Metal. This describes the tested setup. For full inference use an Apple silicon Mac, enough memory for a 4-bit 4B model and a few GB of free space. The first download needs Internet access. The model weights are external. No paid API or training is needed.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export HF_HOME="$PWD/.hf"
python replay.py run-01
python analyze.py --data run-01 --out run-01-tables
diff -r results run-01-tables
```

[replay.py](replay.py) uses a **new** destination and compares all five prediction files byte for byte. It will refuse to overwrite an existing run. Each algebra request uses Qwen's chat template and greedy decoding at temperature 0. The presentation, derivation and extension allow 384, 768 and 128 new tokens per response. For an offline model, set `MODEL_PATH` to the local snapshot directory named `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` of [the MLX model](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit). A folder name alone cannot authenticate weights. Use a trusted download of that revision. On a different software stack the outputs may differ. A mismatch leaves the new files in place for inspection.

### Rebuild the inputs too

For a complete replay starting with the original source, download the [official OpenBookQA release](https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip) as `OpenBookQA.zip`. Checksum `82368cf05df2e3b309c17d162e10b888b4d768fad6e171e0a041954c8553be46`.

```sh
python replay.py run-02 --archive OpenBookQA.zip
```

To check preprocessing without a model, use a new folder in the repository root.

```sh
mkdir input-check
(cd input-check && python3 ../science/prepare.py ../OpenBookQA.zip)
diff -r science/data input-check/data
```

## Data and model credits

- [Todor Mihaylov, Peter Clark, Tushar Khot and Ashish Sabharwal (2018)](https://aclanthology.org/D18-1260/), EMNLP, 2381–2391. The [Allen Institute for AI dataset](https://huggingface.co/datasets/allenai/openbookqa) supplies the questions, choices, keys, facts and IDs. Unused fields were omitted.
- [Qwen Team](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [MLX Community](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit). Checkpoint and conversion used for both tasks.
- [Mirzadeh et al. (2024)](https://arxiv.org/abs/2410.05229) provided context for testing different numerical instances. I used my own algebra prompts.

[Original project files](ai_logs/README.md)
