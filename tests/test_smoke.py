"""Smoke test so the package imports and the test gate has something to run.

Extend this as real modules land; the tokenizer round-trip tests (DEL2) are the
first real tests expected here.
"""

import accompanist


def test_package_imports():
    assert accompanist.__version__
