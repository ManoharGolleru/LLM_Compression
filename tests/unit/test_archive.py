from llmcompress.archive import measure_archives


def test_archive_measurements_are_bit_exact(tmp_path):
    p = tmp_path / "payload.bin"
    p.write_bytes((b"abc123" * 1000))
    results = measure_archives(p, codecs=("gzip", "zlib"))
    assert {r.codec for r in results} == {"gzip", "zlib"}
    assert all(r.round_trip_ok for r in results)
    assert all(r.value_kind == "measured" for r in results)
