import pandas as pd
import pytest

from helixpipe.analysis.scripts.rebuild_structure_cache_from_nodes import (
    _require_unique_mapping,
)


def test_normalized_cache_key_collision():
    frame = pd.DataFrame(
        {"authoritative_id": ["001", "1"], "sequence_or_smiles": ["C", "CC"]}
    )
    with pytest.raises(ValueError, match="多个结构"):
        _require_unique_mapping(frame, key_transform=int, description="分子")
    frame["sequence_or_smiles"] = "C"
    assert _require_unique_mapping(frame, key_transform=int, description="分子") == {
        1: "C"
    }
