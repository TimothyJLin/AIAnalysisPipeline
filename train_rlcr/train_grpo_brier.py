"""Standalone Unsloth + HuggingFace TRL GRPOTrainer script with Correctness + Brier reward."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import config

VERDICT_RE = re.compile(
    r"<verdict>\s*(SUPPORTED|DISTORTED|UNSUPPORTED)\s*</verdict>",
    re.IGNORECASE,
)
PROB_RE = re.compile(r"<prob>\s*([01](?:\.\d+)?|\.\d+)\s*</prob>", re.IGNORECASE)
THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


def _extract_completion_text(completion: Any) -> str:
    """Normalize string or chat-message completion payloads returned by TRL GRPOTrainer."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def parse_completion_tags(completion_text: str) -> tuple[str | None, float | None]:
    """Parse <think>...</think><verdict>...</verdict><prob>0.XX</prob> strictly."""
    if not THINK_RE.search(completion_text):
        return None, None
    v_match = VERDICT_RE.search(completion_text)
    p_match = PROB_RE.search(completion_text)
    if not v_match or not p_match:
        return None, None
    pred_verdict = v_match.group(1).upper()
    try:
        pred_prob = float(p_match.group(1))
    except ValueError:
        return None, None
    if not (0.0 <= pred_prob <= 1.0):
        return None, None
    return pred_verdict, pred_prob


def compute_brier_grpo_reward(completion_text: str, true_label: str) -> float:
    """Compute exact RLCR reward: total_reward = correctness + (1.0 - brier_penalty)."""
    pred_verdict, pred_prob = parse_completion_tags(completion_text)
    if pred_verdict is None or pred_prob is None:
        return -0.5

    normalized_true = true_label.strip().upper()
    y = 1.0 if normalized_true == "SUPPORTED" else 0.0
    correctness = 1.0 if pred_verdict == normalized_true else 0.0
    brier_penalty = (pred_prob - y) ** 2
    total_reward = correctness + (1.0 - brier_penalty)
    return float(total_reward)


def brier_reward_func(completions: list[Any], true_label: list[str], **kwargs: Any) -> list[float]:
    """TRL GRPOTrainer-compatible reward function over batch completions."""
    rewards: list[float] = []
    for comp, label in zip(completions, true_label):
        text = _extract_completion_text(comp)
        rewards.append(compute_brier_grpo_reward(text, label))
    return rewards


def load_jsonl_rows(dataset_path: Path) -> list[dict[str, Any]]:
    """Load synthetic RLCR training rows from JSONL."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run `python -m train_rlcr.make_synthetic_pairs` first."
        )
    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_dry_run_reward_check(dataset_path: Path) -> None:
    """Verify prompt formatting and Brier + Correctness reward behavior on CPU."""
    if dataset_path.exists():
        rows = load_jsonl_rows(dataset_path)
    else:
        rows = [
            {"prompt": "Sample isolated CTI prompt", "true_label": "SUPPORTED"},
            {"prompt": "Sample distorted CTI prompt", "true_label": "DISTORTED"},
            {"prompt": "Sample unsupported CTI prompt", "true_label": "UNSUPPORTED"},
        ]

    synthetic_cases = [
        (
            "<think>Verbatim receipt, actor, and likely qualifier all match.</think>"
            "<verdict>SUPPORTED</verdict><prob>0.95</prob>",
            "SUPPORTED",
        ),
        (
            "<think>Claim upgrades 'likely' to 'confirmed'.</think>"
            "<verdict>DISTORTED</verdict><prob>0.10</prob>",
            "DISTORTED",
        ),
        (
            "<think>Overconfident wrong prediction.</think>"
            "<verdict>SUPPORTED</verdict><prob>0.99</prob>",
            "UNSUPPORTED",
        ),
        (
            "Malformed response without required XML tags.",
            "SUPPORTED",
        ),
    ]
    print(f"Loaded {len(rows)} RLCR prompt rows (source={dataset_path}).")
    for text, label in synthetic_cases:
        score = compute_brier_grpo_reward(text, label)
        print(f"  true_label={label:<11} reward={score:+.4f} | completion={text[:68]}...")


def train_grpo(
    model_name: str,
    dataset_path: Path,
    output_dir: Path,
    max_steps: int = 120,
    num_generations: int = 4,
    learning_rate: float = 5e-6,
) -> None:
    """Launch Unsloth 4-bit + TRL GRPOTrainer fine-tuning on CUDA GPU."""
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    rows = load_jsonl_rows(dataset_path)
    hf_dataset = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": row["prompt"]}],
                "true_label": row["true_label"],
            }
            for row in rows
        ]
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        load_in_4bit=True,
        fast_inference=False,
        max_lora_rank=16,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    training_args = GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=num_generations,
        max_prompt_length=1024,
        max_completion_length=384,
        max_steps=max_steps,
        logging_steps=5,
        save_steps=40,
        bf16=True,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[brier_reward_func],
        args=training_args,
        train_dataset=hf_dataset,
    )
    trainer.train()
    model.save_pretrained(str(output_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(output_dir / "lora_adapter"))


def main() -> None:
    config.configure_utf8_console()
    parser = argparse.ArgumentParser(
        description="Unsloth + TRL GRPOTrainer for RLCR Brier-calibrated CTI validation."
    )
    parser.add_argument("--model-name", default=config.OPENWEIGHT_MODEL)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=config.ARTIFACTS_DIR / "rlcr_synthetic_pairs.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT_DIR / "outputs" / "rlcr_grpo",
    )
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument(
        "--dry-run-reward-check",
        action="store_true",
        help="Run CPU-safe reward & dataset validation without loading GPU weights.",
    )
    args = parser.parse_args()

    if args.dry_run_reward_check:
        run_dry_run_reward_check(args.dataset)
        return

    train_grpo(
        model_name=args.model_name,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        num_generations=args.num_generations,
    )


if __name__ == "__main__":
    main()
