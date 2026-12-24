# SPDX-License-Identifier: Apache-2.0
"""Convert a recording readable by MNE to the CSV layout used by din_zuna_cli."""

import argparse
from pathlib import Path

import mne
import numpy as np

SAMPLE_RATE = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--montage", help="MNE montage for files without electrode positions, e.g. standard_1005")
    args = parser.parse_args()
    raw = mne.io.read_raw(args.input, preload=True, verbose="ERROR").pick("eeg")
    if args.montage:
        raw.set_montage(args.montage, match_case=False)
    if round(raw.info["sfreq"]) != SAMPLE_RATE:
        raw.resample(SAMPLE_RATE, verbose="ERROR")
    positions = np.array([channel["loc"][:3] for channel in raw.info["chs"]])
    if not np.isfinite(positions).all() or (positions == 0).all(1).any():
        raise SystemExit("Some channels have no electrode position; pass --montage")
    rows = np.concatenate((positions.T, raw.get_data(units="uV").T))
    np.savetxt(args.output, rows, fmt="%.9g", delimiter=",", header=",".join(raw.ch_names), comments="")
    print(f"{len(raw.ch_names)} channels, {raw.n_times / SAMPLE_RATE:.1f} s, marked bad: {raw.info['bads'] or 'none'}")


if __name__ == "__main__":
    main()
