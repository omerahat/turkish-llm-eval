# turkish-llm-eval

Small, self-contained scripts for evaluating Turkish instruction-tuned LLMs in chat mode (0-shot).

I used these scripts to evaluate [omerahat-Bilge-9B-Instruct-TR](https://huggingface.co/omer-ahat/omerahat-Bilge-9B-Instruct-TR) while building it. The scores on its model card (except TurkishMMLU) come from this code.

| File | Purpose |
|---|---|
| `bench.py` | Builds the prompts and scores the answers |
| `generate.py` | Runs a model on the prompts with vLLM |
| `ifeval_breakdown.py` | IFEval pass rate per instruction type |
| `repetition.py` | Share of answers stuck in a repetition loop |

The benchmark prompts and the answer patterns are in Turkish on purpose.

## Test data

The datasets are not redistributed here. Download them into `tests/`:

```bash
hf download BILGEM-AI/ARC-Challenge-TR --repo-type dataset --revision c861177dbf --local-dir tests/ARC-Challenge-TR
hf download BILGEM-AI/GSM8K-TR --repo-type dataset --revision 5d316a3183 --local-dir tests/GSM8K-TR
hf download BILGEM-AI/Hellaswag-TR --repo-type dataset --revision 55e4ac26ba --local-dir tests/Hellaswag-TR
hf download BILGEM-AI/PIQA-TR --repo-type dataset --revision 2f8e3fe25d --local-dir tests/PIQA-TR
hf download bezir/IFEval_tr --repo-type dataset --revision 07e8c2cf4a --local-dir tests/IFEval_tr
```

Check each dataset page for its license.

## Usage

`generate.py` reads prompt files from `/content/w/` (it was written for Google Colab).

```bash
pip install -r requirements.txt
python bench.py make prompts.jsonl
mkdir -p /content/w && cp prompts.jsonl /content/w/
python generate.py <model_dir> answers.jsonl
python bench.py score answers.jsonl
python ifeval_breakdown.py answers.jsonl
python repetition.py answers.jsonl
```

## Settings

- 0-shot, the model's own chat template (ChatML if it has none), thinking disabled
- Greedy decoding (temperature 0), no repetition penalty, BF16
- Multiple choice: at most 48 tokens; GSM8K: 768; IFEval: 1280

## Limitations

- **No log-probabilities.** For multiple choice the model writes an answer and the letter is extracted with a regex. An answer without a letter counts as wrong. Scores are not directly comparable with log-likelihood based evaluation (for example the lm-eval defaults) or with scores on model cards.
- Option order is not shuffled.
- The IFEval checks are an own re-implementation, not the official code.
- IFEval reports the strict prompt-level score only, not the loose or instruction-level scores.
- All test sets used by `bench.py` are translations from English, so this is not a measure of general Turkish ability.
- The four-test average (`AVG4`) is a plain mean and is not corrected for chance (two options in PIQA, open answers in GSM8K).
- Multiple-choice answers are cut at 48 tokens. Models that explain before answering, such as base or reasoning models, can lose points. The cut-off counter only covers GSM8K and IFEval.
- If more than 10% of the answers contain `</think>`, `bench.py` treats every answer without it as empty. `ifeval_breakdown.py` and `repetition.py` read the raw answers and do not remove the thinking part.

## License

MIT. The license covers the code only, not the datasets or models.
