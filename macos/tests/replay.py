"""End-to-end CLI tests. Only the Python standard library is used."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "moe-replay"
MODEL = ROOT.parent / "models" / "qwen3.8-flash-next-q6_k_xl.seccf2.bin"
SAMPLE = ROOT / "build" / "sample.trace"


def replay(trace, *args, expected=0):
    result = subprocess.run([BIN, MODEL, trace, *map(str, args)], capture_output=True, text=True,
                            timeout=120, check=False)
    if result.returncode != expected:
        raise AssertionError((result.returncode, result.stdout, result.stderr))
    return result.stderr if expected else json.loads(result.stdout)


class ReplayTests(unittest.TestCase):
    def test_sample(self):
        r = replay(SAMPLE)
        self.assertIn(r["backend"], ("metal", "accelerate"))
        self.assertEqual((r["windows"], r["slots"], r["lookups"]), (1395, 1927, 1334639))
        self.assertEqual(r["lru_reads"], 670696)
        self.assertLess(abs(r["forecast_reads"] - 563079), 2000)
        self.assertGreater(r["mean_prediction_ms"], 0)

    def test_all_experts_fit(self):
        r = replay(SAMPLE, "accelerate", 24576)
        self.assertEqual(r["backend"], "accelerate")
        self.assertEqual((r["forecast_reads"], r["lru_reads"]), (0, 0))

    def test_invalid_arguments(self):
        for args in [("unknown",), ("auto", "512x"), ("auto", 511), ("auto", 24577)]:
            self.assertIn("Usage", replay(SAMPLE, *args, expected=2))

    def test_short_trace(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny test.trace"
            header = struct.pack("<8sI", b"MOETR001", 1)
            window = struct.pack("<HBBHHBB", 2, 1, 1, 0, 24575, 1, 1)
            path.write_bytes(header + window)
            r = replay(path, "accelerate", 512)
            self.assertEqual((r["lookups"], r["windows"]), (2, 1))
            self.assertEqual(r["lru_reads"], r["forecast_reads"])
            for invalid in [header, header + window[:-1], header + window + b"x", b"_",
                            header + struct.pack("<HBBHHBB", 2, 1, 1, 1, 1, 1, 1),
                            header + struct.pack("<HBBHB", 1, 1, 1, 24576, 1),
                            header + struct.pack("<HBBHB", 1, 1, 1, 1, 0)]:
                path.write_bytes(invalid)
                self.assertTrue(replay(path, "accelerate", expected=1))


if __name__ == "__main__":
    unittest.main()
