#!/usr/bin/env python3
"""Astral Age entrypoint (make.fun program/v1).

Copies the entry's still sheet, keyframes.jpg (made from video.mp4 with
the kit's exact commands), to /output/entry.png and prints that path.
Standard library only.

With --self-test, copies to a temporary directory instead and verifies the
result: it must be a JPEG, at most 1 MiB, and 1004x886 pixels, then prints
PASS. Dimensions are read from the JPEG SOF marker with struct, so no
third-party library is needed.
"""
import os
import shutil
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 1_048_576
EXPECTED_SIZE = (1004, 886)


def copy_sheet(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(os.path.join(HERE, "keyframes.jpg"), out)
    return out


def jpeg_dimensions(path):
    """Return (width, height) from a JPEG's SOF marker, stdlib only."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG (bad SOI marker)")
    i = 2
    while i < len(data) - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):  # SOF0/1/2: height, width follow
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return width, height
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        i += 2 + length
    raise ValueError("no SOF marker found")


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_sheet(tmp)
        size = os.path.getsize(out)
        dims = jpeg_dimensions(out)
        assert size <= MAX_BYTES, "entry.png %d bytes > 1 MiB" % size
        assert dims == EXPECTED_SIZE, "dimensions %s != %s" % (dims, EXPECTED_SIZE)
        print("PASS: entry.png %d bytes, %dx%d JPEG" % (size, dims[0], dims[1]))


def main(argv):
    if "--self-test" in argv:
        self_test()
        return
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    print(copy_sheet(out_dir))


if __name__ == "__main__":
    main(sys.argv[1:])
