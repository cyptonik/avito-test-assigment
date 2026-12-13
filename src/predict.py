"""Generate test scores from the supplied final model, without retraining."""
import argparse
from pathlib import Path

from ranking import ROOT
from predict_text_candidate import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'submission/reproduced.csv')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    predict(ROOT / 'reports/experiments/text_v10/catboost_user_trees_v12.json',
            args.output, args.threads)


if __name__ == '__main__':
    main()
