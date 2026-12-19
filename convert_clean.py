#!/usr/bin/env python3
"""
Convert Sensor Logger exports whose zip contains empty CSV files (e.g. Annotation.csv).

convert_sensorlogger.py stops on a 0-byte CSV ("No columns to parse from file"). This wrapper copies only the
non-empty files to a temporary folder and then runs the converter, so the converter itself stays unchanged.

    python convert_clean.py recordings --out converted
    python convert_clean.py recordings --out converted --overwrite

Run it from the repository folder (next to convert_sensorlogger.py). Any option after the folder name is passed on
to convert_sensorlogger.py (--out, --overwrite, --platform, --standardised).
"""
import argparse
import pathlib
import sys
import tempfile
import zipfile

import convert_sensorlogger as cs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=pathlib.Path, help="folder with the .zip / .json exports")
    a, rest = ap.parse_known_args()
    if not a.src.is_dir():
        sys.exit(f"{a.src} is not a folder")
    with tempfile.TemporaryDirectory() as tmp:
        inputs = []
        for p in sorted(a.src.iterdir()):
            if p.suffix.lower() == ".json":
                inputs.append(p)
            elif p.suffix.lower() == ".zip":
                d = pathlib.Path(tmp) / p.stem             # folder name = recording name (wlk_T03P1_S1)
                d.mkdir()
                try:
                    with zipfile.ZipFile(p) as z:
                        for i in z.infolist():
                            name = i.filename.lower()
                            if i.file_size > 0 and name.endswith((".csv", ".json")) and "__macosx" not in name:
                                (d / pathlib.Path(i.filename).name).write_bytes(z.read(i))
                    inputs.append(d)
                except zipfile.BadZipFile:
                    inputs.append(p)                        # let the converter report it as rejected
        if not inputs:
            sys.exit(f"no .zip or .json files in {a.src}")
        return cs.main([str(x) for x in inputs] + rest)


if __name__ == "__main__":
    sys.exit(main())
