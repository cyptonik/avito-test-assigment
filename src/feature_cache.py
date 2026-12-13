"""Validate optional experimental generators before delegating fold/base checks."""
import json

from global_features import load_model_features as load_original
from ranking import ROOT


def load_model_features(split, version, validation_day=None, full=False):
    info = json.loads((ROOT / 'cache' / version / split / 'manifest.json').read_text())
    if 'pctr_extension' in info:
        from pctr_features import check_context
        check_context(info, split)
    return load_original(split, version, validation_day, full)
