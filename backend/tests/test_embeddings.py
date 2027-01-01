import math

import pytest

from ingestion.embedding_service import validate_vector


def test_valid_normalized_vector():
    validate_vector([1/math.sqrt(384)]*384)


@pytest.mark.parametrize('vector',[[0.]*384,[1.]*383,[float('nan')]*384,[float('inf')]*384,[1.]*384])
def test_reject_invalid_vectors(vector):
    with pytest.raises(ValueError):
        validate_vector(vector)
