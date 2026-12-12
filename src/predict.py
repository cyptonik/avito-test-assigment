"""Generate test scores from the supplied final model, without retraining."""
import argparse
from pathlib import Path

from catboost import CatBoostRanker

from ranking import ROOT
from train import write_predictions
from prepare import prepare
from extra_features import prepare_extra
from global_features import prepare_global


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path,
                        default=ROOT / 'models/catboost_global_v4_full.cbm')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'submission/reproduced.csv')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare('test')
    prepare_extra('test', 'lex_v2')
    prepare_global('test', 'global_v4_full')
    model = CatBoostRanker()
    model.load_model(args.model)
    write_predictions(model, args.output, args.threads, extra='global_v4_full')


if __name__ == '__main__':
    main()
