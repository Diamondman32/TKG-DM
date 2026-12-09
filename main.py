import argparse
from config import *
from pipeline import StableDiffusionGenerator
from evaluate import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="A program for creating greenback images using diverse techniques")
    parser.add_argument("--method", type=str, choices=METHODS, default="tkg", help="Choose the generation technique (e.g., gbp, tkg)")
    parser.add_argument("--device", type=int, default=0, help="Index of the CUDA GPU to be used")
    parser.add_argument("--mode", type=str, choices=["trials", "compare"], default="trials",
                        help="trials: full sigma x shift sweep + evaluation; compare: fixed 0.07 shift vs size-aware shift")
    parser.add_argument("--no-generate", action="store_true", help="Skip generation step and evaluate existing images")
    return parser.parse_args()

def main():
    args = parse_args()
    device = f"cuda:{args.device}"
    if not args.no_generate:
        generator = StableDiffusionGenerator(method=args.method, device=device, seed=1234)

    # config has seeds, prompts, etc
    # To run another trial you need to move or delete previous trial data

    if args.mode == "trials":
        if not (args.no_generate):
            generator.run_trials()
        evaluate(OUT_DIR, device)

    if args.mode == "compare":
        if not (args.no_generate):
            generator.run_comparison(args.device)
        evaluate("outputs/trials_compare/auto", device)
        evaluate("outputs/trials_compare/fixed", device)

if __name__ == "__main__":
    main()
