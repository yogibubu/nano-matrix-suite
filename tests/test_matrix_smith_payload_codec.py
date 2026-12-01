from matrix_smith.payload_codec import (
    BASE64_CANONICAL_JSON_ENCODING,
    LEGACY_CANONICAL_JSON_ENCODING,
    decode_canonical_json_lines,
    encode_canonical_json_lines,
    is_payload_subsection_header,
)


def test_canonical_json_payload_codec_round_trips_marker_like_data() -> None:
    payload = '{"coordinates":[-0.24,0.0,-0.05],"label":"[ARTIFACT_JSON]"}'

    encoded = encode_canonical_json_lines(payload, width=7)

    assert decode_canonical_json_lines(
        encoded,
        encoding=BASE64_CANONICAL_JSON_ENCODING,
    ) == payload
    assert decode_canonical_json_lines(
        (payload,),
        encoding=LEGACY_CANONICAL_JSON_ENCODING,
    ) == payload


def test_payload_subsection_markers_exclude_numeric_json_arrays() -> None:
    assert is_payload_subsection_header("[ARTIFACT_JSON]")
    assert is_payload_subsection_header("[BLOCK_2]")
    assert not is_payload_subsection_header("[-0.24,0.0,-0.05]")
    assert not is_payload_subsection_header("[0]")
    assert not is_payload_subsection_header("[Artifact_JSON]")
