"""Train and compare spam classifiers.

Usage:
    python train.py                                   # uses the bundled demo data
    python train.py --data data/SMSSpamCollection     # real UCI dataset
"""
import argparse

from spamshield.model import train


def main():
    parser = argparse.ArgumentParser(description="Train SpamShield model")
    parser.add_argument("--data", default="data/sample_sms.csv")
    parser.add_argument("--output_dir", default="model")
    args = parser.parse_args()

    summary = train(args.data, args.output_dir)

    print(f"Samples: {summary['n_samples']}")
    print(f"{'model':<24}{'cv_f1':>8}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}")
    for name, m in summary["results"].items():
        print(f"{name:<24}{m['cv_f1']:>8}{m['test_accuracy']:>8}"
              f"{m['test_precision']:>8}{m['test_recall']:>8}{m['test_f1']:>8}")
    print(f"\nBest model: {summary['best_model']}  (saved to {args.output_dir}/spam_model.joblib)")


if __name__ == "__main__":
    main()
