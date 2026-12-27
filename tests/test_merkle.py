import hashlib

import pytest

from vio.integrity.merkle import leaf, root


def test_root_order_independent_and_sensitive():
    a = {"x/a": "1" * 64, "x/b": "2" * 64, "x/c": "3" * 64}
    assert root(a) == root(dict(reversed(list(a.items()))))
    b = dict(a, **{"x/b": "4" * 64})
    assert root(a) != root(b)
    assert root({"p": "f" * 64}) == leaf("p", "f" * 64).hex()
    l1, l2 = leaf("p", "1" * 64), leaf("q", "2" * 64)
    assert root({"p": "1" * 64, "q": "2" * 64}) == hashlib.sha256(b"node\0" + l1 + l2).hexdigest()
    with pytest.raises(ValueError):
        root({})
