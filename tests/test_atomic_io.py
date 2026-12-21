import json

import numpy as np
import pandas as pd
import pytest

from helixpipe.utils.atomic_io import (
    atomic_save_numpy,
    atomic_write_dataframe,
    atomic_write_json,
)


def test_atomic_publication(tmp_path):
    target = tmp_path / "new" / "data.json"
    atomic_write_json(target, {"ok": True})
    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})
    assert json.loads(target.read_text()) == {"ok": True}
    assert list(target.parent.iterdir()) == [target]
    atomic_save_numpy(tmp_path / "features.npy", np.array([1]))
    assert np.load(tmp_path / "features.npy").tolist() == [1]
    atomic_write_dataframe(tmp_path / "nodes.csv", pd.DataFrame({"id": [1]}))
    assert pd.read_csv(tmp_path / "nodes.csv").to_dict("list") == {"id": [1]}
