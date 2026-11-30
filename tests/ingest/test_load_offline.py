import pytest

from ingest.load import load


def test_rejects_wrong_dimension_before_touching_db():
    with pytest.raises(ValueError, match="768"):
        load(None, [], [object()], [[1.0] * 767])


def test_rejects_length_mismatch():
    with pytest.raises(ValueError, match="differ"):
        load(None, [], [object(), object()], [[0.0] * 768])
