import gzip
import pickle

import pytest

from helixpipe.analysis.scripts.build_name_cid_map import build_map


def test_build_map_uses_first_cid_and_preserves_output_on_error(tmp_path):
    source = tmp_path / "names.gz"
    output = tmp_path / "cache" / "names.pkl"
    with gzip.open(source, "wt") as stream:
        stream.write("12\tDrug\ninvalid\n13\tdrug\n")
    build_map(source, output)
    assert pickle.loads(output.read_bytes()) == {"drug": 12}
    with pytest.raises(FileNotFoundError):
        build_map(tmp_path / "missing", output)
    assert pickle.loads(output.read_bytes()) == {"drug": 12}
