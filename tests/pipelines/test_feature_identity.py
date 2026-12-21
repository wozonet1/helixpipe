from types import SimpleNamespace

from helixpipe.pipelines.compilation.feature_pipeline import _feature_order_metadata


def test_same_logic_ids_do_not_hide_entity_replacement():
    def metadata(cid):
        mapper = SimpleNamespace(
            node_types=["drug", "protein"],
            is_molecule=lambda kind: kind == "drug",
            is_protein=lambda kind: kind == "protein",
            get_ordered_ids=lambda kind: [cid] if kind == "drug" else ["P1"],
            auth_id_to_logic_id_map={cid: 0, "P1": 7},
            logic_id_to_auth_id_map={0: cid, 7: "P1"},
            logic_id_to_type_map={0: "drug", 7: "protein"},
        )
        return _feature_order_metadata(mapper)

    before, after = metadata(42), metadata(43)
    assert before["node_order_sha256"] == after["node_order_sha256"]
    assert before["entity_identity_sha256"] != after["entity_identity_sha256"]
