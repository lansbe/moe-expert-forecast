"""Turn the exact upstream NumPy sample into a compact stream at build time.

Only the system Python standard library is required. No unpickling, extraction
to disk or downloads. The result contains no text and no token IDs.
"""
import ast
import hashlib
import io
from pathlib import Path
import struct
import sys
import zipfile

DIGEST = "3d5b4c8140cd9a689d7be8bdf30de6b72749a4e3357905cbb3f9e029cbc555d2"


def main(source, destination):
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the original data/sample_trace.npz")

    def array(name, dtype):
        raw = archive.read(name + ".npy")
        if raw[:8] != b"\x93NUMPY\x01\x00":
            raise ValueError("Unsupported NPY version")
        offset = 10 + struct.unpack_from("<H", raw, 8)[0]
        info = ast.literal_eval(raw[10:offset].decode("ascii"))
        if info["fortran_order"] or info["descr"] != dtype:
            raise ValueError("Unexpected layout for " + name)
        return memoryview(raw)[offset:]

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        rows = array("rows", "<i4").cast("i")
        starts = array("new_request", "|b1")
        valid = array("has_hidden", "|b1")
        offsets = array("ptr", "<i8").cast("q")
        ids = array("ids", "<u2")
        counts = array("counts", "|u1")
        hidden = array("hidden", "<f2")
        with open(destination, "wb") as out:
            out.write(struct.pack("<8sI", b"MOETR001", len(rows)))
            for i, n in enumerate(rows):
                lo, hi = offsets[i:i+2]
                out.write(struct.pack("<HBB", hi-lo, n, starts[i] | valid[i] << 1))
                out.write(ids[lo*2:hi*2])
                out.write(counts[lo:hi])
                if valid[i]:
                    out.write(hidden[i*5120:(i+1)*5120])


if __name__ == "__main__":
    main(*sys.argv[1:])
