"""SourceId.ext echoes the rejected name."""

from __future__ import annotations

import re

import pytest

from qsokit.ids import SourceId


@pytest.mark.parametrize("bad", ["3C 273", 17, None])
def test_external_name_error_includes_the_value(bad):
    pattern = f"external source name.*{re.escape(repr(bad))}"
    with pytest.raises(ValueError, match=pattern):
        SourceId.ext(bad)
    with pytest.raises(ValueError, match=pattern):
        SourceId("ext", bad)
