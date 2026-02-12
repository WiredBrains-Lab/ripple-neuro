from __future__ import annotations

from array import array
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ripple
from ripple import NxFile, flatten, main, read_nfx, read_nsx

DATA_DIR = ROOT / "tests" / "data"


def _extract_expected_header_values(json_path: Path) -> dict[str, object]:
    payload = json.loads(json_path.read_text())
    fields = payload["fields"]["header"]["fields"]

    major = fields["version"]["fields"]["1"]["value"]
    minor_entry = fields["version"]["fields"]["2"]
    minor = minor_entry.get("value", major)

    return {
        "label": fields["label"]["value"],
        "num_channels": fields["num_channels"]["value"],
        "sampling_frequency": fields["sampling_frequency"]["value"],
        "comments": fields["comments"]["value"],
        "version": (major, minor),
        "timestamp": fields["timestamp"]["value"],
    }


class RipplePortTests(unittest.TestCase):
    def test_read_nfx_flatten_option_returns_flattened(self) -> None:
        flat = read_nfx(str(DATA_DIR / "test.nf3"), as_numpy=False, flatten=True)

        self.assertEqual(flat.__class__.__name__, "NxFlattenedFile")
        self.assertEqual(len(flat.labels), flat.header.num_channels)
        self.assertEqual(flat.labels, [h.label for h in flat.channel_headers])
        self.assertEqual(len(flat.data), len(flat.data_packets[0].data))

    def test_read_nfx_flatten_option_with_no_packets(self) -> None:
        flat = read_nfx(str(DATA_DIR / "test.nf3"), read_packets=False, as_numpy=False, flatten=True)

        self.assertEqual(flat.__class__.__name__, "NxFlattenedFile")
        self.assertEqual(len(flat.data_packets), 0)
        self.assertEqual(flat.data, [])
        self.assertEqual(len(flat.labels), flat.header.num_channels)

    def test_read_nsx_flatten_option_with_no_packets(self) -> None:
        if not (ROOT / "test.ns5").exists():
            self.skipTest("Large NS5 fixture not available in this checkout")
        flat = read_nsx(str(ROOT / "test.ns5"), read_packets=False, as_numpy=False, flatten=True)

        self.assertEqual(flat.__class__.__name__, "NxFlattenedFile")
        self.assertEqual(len(flat.data_packets), 0)
        self.assertEqual(flat.data, [])
        self.assertEqual(len(flat.labels), flat.header.num_channels)

    def test_flatten_adds_labels_and_direct_data(self) -> None:
        nfx_file = read_nfx(str(DATA_DIR / "test.nf3"), as_numpy=False)
        flat = flatten(nfx_file, as_numpy=False)

        self.assertEqual(flat.header, nfx_file.header)
        self.assertEqual(flat.channel_headers, nfx_file.channel_headers)
        self.assertEqual(flat.data_packets, nfx_file.data_packets)
        self.assertEqual(flat.labels, [h.label for h in nfx_file.channel_headers])

        packet = nfx_file.data_packets[0]
        self.assertEqual(len(flat.data), len(packet.data))
        self.assertEqual(len(flat.data[0]), nfx_file.header.num_channels)
        self.assertAlmostEqual(flat.data[0][0], packet.data[0][0], places=6)

    def test_flatten_concatenates_multiple_packets(self) -> None:
        nfx_file = read_nfx(str(DATA_DIR / "test.nf3"), as_numpy=False)
        packet = nfx_file.data_packets[0]
        double_file = NxFile(
            header=nfx_file.header,
            channel_headers=nfx_file.channel_headers,
            data_packets=[packet, packet],
        )
        flat = flatten(double_file, as_numpy=False)

        self.assertEqual(len(flat.data), 2 * len(packet.data))
        self.assertEqual(flat.data[0], packet.data[0])
        self.assertEqual(flat.data[len(packet.data)], packet.data[0])

    def test_as_numpy_true_falls_back_if_numpy_missing(self) -> None:
        nfx_file = read_nfx(str(DATA_DIR / "test.nf3"), read_packets=True, as_numpy=True)
        packet_data = nfx_file.data_packets[0].data
        if ripple.np is None:
            self.assertIsInstance(packet_data, list)
        else:
            self.assertEqual(packet_data.__class__.__module__.split(".")[0], "numpy")

    def test_cli_prints_header_metadata(self) -> None:
        path = DATA_DIR / "test.nf3"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exit_code = main([str(path)])
        output = buf.getvalue()

        self.assertEqual(exit_code, 0)
        self.assertIn(f"File: {path}", output)
        self.assertIn("Type: NFX", output)
        self.assertIn("Channels: 1", output)
        self.assertIn("Data Packets Parsed: skipped (use --read-packets)", output)

    def test_cli_numpy_flag_works_with_fallback(self) -> None:
        path = DATA_DIR / "test.nf3"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exit_code = main([str(path), "--numpy"])
        self.assertEqual(exit_code, 0)
        self.assertIn(f"File: {path}", out.getvalue())

    def test_small_nfx_matches_known_raw_data(self) -> None:
        fpath = DATA_DIR / "test.nf3"
        raw_path = DATA_DIR / "test.raw"

        nfx_file = read_nfx(str(fpath))

        self.assertEqual(nfx_file.header.comments, "1.14.4.41 Trellis[]")
        self.assertEqual(nfx_file.header.num_channels, 1)
        self.assertEqual(nfx_file.header.label, "2 ksamp/sec")
        self.assertEqual(nfx_file.header.sampling_frequency, 2000.0)
        self.assertEqual(nfx_file.header.timestamp, 159923640)
        self.assertEqual(nfx_file.header.version, (2, 2))
        self.assertEqual(len(nfx_file.channel_headers), 1)
        self.assertEqual(len(nfx_file.data_packets), 1)
        self.assertEqual(nfx_file.data_packets[0].timestamp, 0)

        expected = array("f")
        expected.frombytes(raw_path.read_bytes())
        if expected.itemsize != 4:
            self.fail("Unexpected float size for array('f')")

        values = [row[0] for row in nfx_file.data_packets[0].data]
        self.assertEqual(len(values), len(expected))

        for i, value in enumerate(values):
            self.assertAlmostEqual(value, expected[i], places=6, msg=f"Mismatch at sample {i}")

    def test_large_nf3_header_matches_json_fixture(self) -> None:
        if not (ROOT / "test.nf3").exists() or not (ROOT / "test.nf3.json").exists():
            self.skipTest("Large NF3 fixtures not available in this checkout")
        expected = _extract_expected_header_values(ROOT / "test.nf3.json")
        nfx_file = read_nfx(str(ROOT / "test.nf3"), read_packets=False)

        self.assertEqual(nfx_file.header.label, expected["label"])
        self.assertEqual(nfx_file.header.num_channels, expected["num_channels"])
        self.assertEqual(nfx_file.header.sampling_frequency, expected["sampling_frequency"])
        self.assertEqual(nfx_file.header.comments, expected["comments"])
        self.assertEqual(nfx_file.header.version, expected["version"])
        self.assertEqual(nfx_file.header.timestamp, expected["timestamp"])

    def test_large_ns5_header_matches_json_fixture(self) -> None:
        if not (ROOT / "test.ns5").exists() or not (ROOT / "test.ns5.json").exists():
            self.skipTest("Large NS5 fixtures not available in this checkout")
        expected = _extract_expected_header_values(ROOT / "test.ns5.json")
        nsx_file = read_nsx(str(ROOT / "test.ns5"), read_packets=False)

        self.assertEqual(nsx_file.header.label, expected["label"])
        self.assertEqual(nsx_file.header.num_channels, expected["num_channels"])
        self.assertEqual(nsx_file.header.sampling_frequency, expected["sampling_frequency"])
        self.assertEqual(nsx_file.header.comments, expected["comments"])
        self.assertEqual(nsx_file.header.version, expected["version"])
        self.assertEqual(nsx_file.header.timestamp, expected["timestamp"])


if __name__ == "__main__":
    unittest.main()
