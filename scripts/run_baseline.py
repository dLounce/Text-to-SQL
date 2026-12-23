import argparse
import json

from src.evaluation.generate import generate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--chat-template", action="store_true",
                        help="wrap prompts in the model's chat template (OmniSQL needs this)")
    parser.add_argument("--n", type=int, default=1,
                        help="outputs per question; >1 stores candidates for scripts/vote.py")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lora", help="LoRA adapter folder, e.g. a GRPO adapter_best")
    args = parser.parse_args()
    if args.n > 1 and args.temperature == 0:
        parser.error("--n > 1 needs --temperature > 0, or every sample is the same")

    rows = json.load(open(args.test_file))
    preds = generate_predictions(args.model, rows, args.out,
                                 max_tokens=args.max_tokens,
                                 chat_template=args.chat_template,
                                 temperature=args.temperature, n=args.n, seed=args.seed,
                                 lora=args.lora)
    print(f"saved {len(preds)} predictions to {args.out}")


if __name__ == "__main__":
    main()