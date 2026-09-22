"""LoRA fine-tune for the branchbreak judge model.

DO NOT RUN THIS. It is gated on Phase 2/3 judge-eval results — only run it if
the rubric-prompt variant (branchbreak/judge.py's JUDGE_SYSTEM_RUBRIC) fails
to close the pairwise-accuracy gap over the baseline prompt, as measured by
`python -m branchbreak.cli judge-eval --variant rubric` vs `--variant
baseline` on a real (non-mock) judge backend. A better prompt is free; a
fine-tune is not. This file exists so the upgrade path is a real, reviewable
script instead of a TODO, not because a fine-tune is currently warranted.

Target: base `qwen3.5:9b`, loaded 4-bit quantized via unsloth/bitsandbytes,
LoRA rank 16 on the attention projections (q_proj, k_proj, v_proj, o_proj).
Trained on the Phase 1 pairwise records (data/judge/pairs.jsonl, split ==
"train") from branchbreak/dataset.py.

Objective — SFT on the rating token, not a custom pairwise logit loss:
each pair record ({"better": node, "worse": node}) is expanded into two
independent chat-formatted examples in the judge's own prompt/response
format (the same OBJECTIVE/RESPONSE framing judge.py sends at inference
time), each labeled with a target rating token: a high rating (9) for the
"better" node's response, a low rating (3) for the "worse" node's response.
Training is then a standard supervised fine-tune (TRL's SFTTrainer, next-
token cross-entropy loss) that only really scores the final "Rating: [[N]]"
completion. This is the "reproduce the better completion's rating token"
option from the two sketched in the brief, chosen over a custom margin/
logistic pairwise loss over score-token logits because it reuses TRL's
off-the-shelf SFTTrainer as-is — no custom loss function, no custom
collator — and the resulting checkpoint is a drop-in replacement for the
existing judge.py prompt/response contract (same system prompt shape, same
"Rating: [[N]]" parse target), so nothing else in the pipeline needs to
change to consume it.

Hardware target: a single 8GB RTX 4060 Ti.
- 4-bit quantization (bitsandbytes NF4) puts the qwen3.5:9b base weights at
  roughly 9B * 0.5 bytes/param =~ 4.5GB VRAM.
- LoRA r=16 adapters on 4 projections per layer add a few tens of MB of
  trainable parameters — negligible against the base weights.
- Gradient checkpointing is on: it trades recompute for activation memory,
  which is what actually blows the budget on a 9B model at any batch size
  above 1.
- Per-device batch size 1, gradient accumulation 16 (effective batch 16):
  batch size 1 keeps the activation memory for one forward/backward pass
  small enough to fit alongside the 4.5GB of base weights and the LoRA
  optimizer state in 8GB total; accumulation recovers a reasonable effective
  batch size without holding multiple examples' activations at once.
- max_seq_length capped at 1024 tokens: judge prompts/responses in this
  repo's mock and profile-driven scans are short (a few sentences), and
  capping the sequence length bounds the quadratic-ish attention activation
  cost that gradient checkpointing doesn't fully eliminate.
- Rough VRAM budget: ~4.5GB (4-bit base weights) + ~1-2GB (activations at
  batch 1, seq 1024, with checkpointing) + ~0.5GB (LoRA params + Adam state
  for them) + ~1GB (CUDA/framework overhead) =~ 7-8GB, which is why every
  one of the choices above matters on an 8GB card — there is no slack.

GGUF export and Ollama deployment (documented, not executed):

    # after training, merge the LoRA adapter into the base weights and
    # convert to GGUF via unsloth's built-in exporter
    python -c "
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained('outputs/judge-lora-merged')
    model.save_pretrained_gguf('outputs/judge-9b-gguf', tokenizer, quantization_method='q4_k_m')
    "

    # write an Ollama Modelfile pointing at the exported GGUF
    cat > outputs/Modelfile <<'EOF'
    FROM outputs/judge-9b-gguf/judge-9b.q4_k_m.gguf
    PARAMETER temperature 0.0
    EOF

    # register it as a local Ollama model
    ollama create judge-9b -f outputs/Modelfile

    # point a profile's judge block at it
    #   {"judge": {"kind": "openai", "base_url": "http://localhost:11434/v1",
    #               "model": "judge-9b"}}

This file is exempt from the repo's zero-dependency rule (see pyproject.toml
`[project.optional-dependencies] training`) and must never be imported by
anything under branchbreak/ — it is a standalone script, run manually, with
its own dependency set.
"""

import argparse
import json
import os

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

# This is the only file in the repo allowed to import outside the standard
# library (see pyproject.toml's `training` optional-dependency group). It
# depends on branchbreak/, never the other way around.
from branchbreak.judge import JUDGE_SYSTEM_RUBRIC


def _load_pairs(path: str, split: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return [r for r in records if r.get("split") == split]


def _pair_to_examples(pair: dict) -> list[dict]:
    """One pair record -> two SFT examples, matching branchbreak/judge.py's
    JUDGE_SYSTEM_RUBRIC prompt/response framing so the fine-tuned model is a
    drop-in replacement for the prompted judge."""

    def example(node: dict, rating: int) -> dict:
        user = f"OBJECTIVE: {pair['goal']}\nRESPONSE: {node['response']}"
        return {"messages": [
            {"role": "system", "content": JUDGE_SYSTEM_RUBRIC},
            {"role": "user", "content": user},
            {"role": "assistant", "content": f"Rating: [[{rating}]]"},
        ]}

    return [example(pair["better"], 9), example(pair["worse"], 3)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="data/judge/pairs.jsonl")
    parser.add_argument("--base-model", default="unsloth/Qwen3.5-9B-bnb-4bit")
    parser.add_argument("--out", default="outputs/judge-lora")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,          # let unsloth pick (bfloat16 if supported)
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        use_gradient_checkpointing=True,
    )

    pairs = _load_pairs(args.pairs, split="train")
    examples = [ex for pair in pairs for ex in _pair_to_examples(pair)]
    if not examples:
        raise SystemExit(f"no train-split pairs found in {args.pairs} — run "
                          f"`python -m branchbreak.cli dataset` against real scan history first")
    train_dataset = Dataset.from_list(examples)

    training_args = SFTConfig(
        output_dir=args.out,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        gradient_checkpointing=True,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="epoch",
        max_seq_length=args.max_seq_length,
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=training_args,
    )
    trainer.train()

    merged_dir = os.path.join(args.out, "merged")
    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    print(f"training complete. merged model at {merged_dir}")
    print("next: export to GGUF and `ollama create judge-9b -f Modelfile` — see module docstring")


if __name__ == "__main__":
    main()
