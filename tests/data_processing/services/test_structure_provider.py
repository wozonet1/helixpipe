from helixpipe.data_processing.services.structure_provider import StructureProvider


class _FakePreparedRequest:
    url = "https://rest.uniprot.org/uniprotkb/search?query=fake"


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def prepare_request(self, request):  # noqa: ANN001
        return _FakePreparedRequest()

    def get(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return _FakeResponse(self.payload)


def test_parse_uniprot_fasta_splits_only_on_record_marker() -> None:
    provider = StructureProvider.__new__(StructureProvider)
    fasta_text = """>sp|P14060|3BHS1_HUMAN 3 beta-hydroxysteroid dehydrogenase/Delta 5-->4-isomerase type 1 OS=Homo sapiens
MTGWSCLV
TGAGGFLG
>sp|P00533|EGFR_HUMAN Epidermal growth factor receptor OS=Homo sapiens
MRPSGTAG
AALLALLA
"""

    parsed = provider._parse_uniprot_fasta(fasta_text)

    assert parsed == {
        "P14060": "MTGWSCLVTGAGGFLG",
        "P00533": "MRPSGTAGAALLALLA",
    }


def test_is_valid_uniprot_format_accepts_standard_accessions() -> None:
    provider = StructureProvider.__new__(StructureProvider)

    assert provider._is_valid_uniprot_format("P00533")
    assert provider._is_valid_uniprot_format("A0A024R3S9")
    assert not provider._is_valid_uniprot_format("Q96CA5 P98170")


def test_fetch_sequences_for_secondary_accessions_maps_to_requested_id() -> None:
    provider = StructureProvider.__new__(StructureProvider)
    provider.proxies = None
    provider._session = _FakeSession(
        {
            "results": [
                {
                    "primaryAccession": "Q92616",
                    "secondaryAccessions": ["A8KAY1", "A8KAY2"],
                    "sequence": {"value": "MAADTQV"},
                }
            ]
        }
    )

    result = provider._fetch_sequences_for_secondary_accessions(["A8KAY1", "A8MISS"])

    assert result == {"A8KAY1": "MAADTQV"}
