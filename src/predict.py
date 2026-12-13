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
    parser.add_argument('--variant', choices=['pctr_v5', 'reranker_v7', 'user_trees_v12'],
                        default='user_trees_v12')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'submission/reproduced.csv')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.variant == 'user_trees_v12':
        if args.model is not None:
            parser.error('user_trees_v12 uses the fingerprinted model in its bundle; omit --model')
        from predict_text_candidate import predict
        predict(ROOT / 'reports/experiments/text_v10/catboost_user_trees_v12.json',
                args.output, args.threads)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare('test')
    prepare_extra('test', 'lex_v2')
    prepare_global('test', 'global_v4_full')
    extra = 'global_v4_full'
    if args.variant in ('pctr_v5', 'reranker_v7'):
        from pctr_features import prepare_pctr
        extra = prepare_pctr('test')
    if args.variant == 'reranker_v7':
        from reranker_snapshot import prepare_test_snapshot
        extra = prepare_test_snapshot()
    model = CatBoostRanker()
    model_path = args.model or ROOT / 'models' / f'catboost_{args.variant}_full.cbm'
    model.load_model(model_path)
    write_predictions(model, args.output, args.threads, extra=extra)


if __name__ == '__main__':
    main()
