"""Prepare the selected ranker's training features after frozen text inference."""
import argparse

from extra_features import prepare_extra
from global_features import prepare_global
from pctr_features import prepare_pctr
from prepare import prepare
from reranker_features import prepare_reranker


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--validation-day', type=int, choices=[3, 4])
    mode.add_argument('--full', action='store_true')
    args = parser.parse_args()
    day = args.validation_day
    base = 'global_v4_full' if args.full else f'global_v4_day{day}'
    for split in (('train', 'test') if args.full else ('train',)):
        prepare(split)
        prepare_extra(split, 'lex_v2')
        prepare_global(split, base, day)
        prepare_pctr(split, day)
        prepare_reranker(split, day)
