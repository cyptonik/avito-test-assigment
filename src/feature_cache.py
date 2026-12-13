"""Validate text provenance before delegating fold and base feature checks."""
import json

from global_features import load_model_features as load_original
from ranking import ROOT


def load_model_features(split, version, validation_day=None, full=False):
    info = json.loads((ROOT / 'cache' / version / split / 'manifest.json').read_text())
    if 'text_snapshot_context' in info:
        from reranker_snapshot import check_context as check_snapshot
        check_snapshot(info, split)
    if 'reranker_context' in info:
        from reranker_features import check_context as check_reranker
        check_reranker(info, split)
    if 'pctr_extension' in info:
        from pctr_features import check_context
        check_context(info, split)
    return load_original(split, version, validation_day, full)
