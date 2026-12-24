import os
import re
import glob
import argparse

import numpy as np


def count_total_points(input_dir):
    total = 0
    for path in sorted(glob.glob(os.path.join(input_dir, "*.txt"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                total += sum(1 for line in f if line.strip())
        except OSError as e:
            print(f"  [warn] unreadable, skipped: {os.path.basename(path)} ({e})")
    digits = max(6, len(str(total)))
    return digits, total


def sort_key(path):
    name = os.path.basename(path)
    m = re.search(r"(\d+)", name)
    return (0, int(m.group(1))) if m else (1, name)


def prepare(input_dir, output_dir, prefix, flip_normals=True):
    files = sorted(glob.glob(os.path.join(input_dir, "*.txt")), key=sort_key)
    if not files:
        raise SystemExit(f"No .txt files in {input_dir}")

    os.makedirs(output_dir, exist_ok=True)

    digits, total = count_total_points(input_dir)
    print(f"{len(files)} files, {total:,} points, Global_ID counter width {digits}")
    print(f"prefix {prefix!r}, normals {'flipped' if flip_normals else 'kept as-is'}")
    print("-" * 60)

    header = "Global_ID\tx\ty\tz\tnormal_x\tnormal_y\tnormal_z\tlabel"
    counter = 1
    written = 0

    for path in files:
        name = os.path.basename(path)
        out_path = os.path.join(output_dir, name)

        rows = []
        skipped = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 7:
                    skipped += 1
                    continue
                x, y, z = parts[0], parts[1], parts[2]
                label = parts[3]
                nx, ny, nz = parts[4], parts[5], parts[6]
                rows.append((x, y, z, nx, ny, nz, label))

        if not rows:
            print(f"  [warn] no usable rows, skipped: {name}")
            continue

        xyz = np.array([[r[0], r[1], r[2]] for r in rows], dtype=np.float64)
        normals = np.array([[r[3], r[4], r[5]] for r in rows], dtype=np.float64)
        labels = np.array([float(r[6]) for r in rows]).astype(np.int64)

        if flip_normals:
            normals = -normals

        ids = np.array(
            [int(f"{prefix}{str(counter + i).zfill(digits)}") for i in range(len(rows))],
            dtype=np.int64,
        )
        counter += len(rows)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")
            for gid, p, n, lb in zip(ids, xyz, normals, labels):
                f.write(
                    f"{gid}\t{p[0]:.6f}\t{p[1]:.6f}\t{p[2]:.6f}\t"
                    f"{n[0]:.6f}\t{n[1]:.6f}\t{n[2]:.6f}\t{lb}\n"
                )

        note = f"  ({skipped} malformed lines dropped)" if skipped else ""
        print(f"  {name}  {len(rows):,} points{note}")
        written += 1

    print("-" * 60)
    print(f"wrote {written} files to {output_dir}")
    print(f"Global_ID range: {prefix}{'0' * (digits - 1)}1 .. {prefix}{str(counter - 1).zfill(digits)}"
          f" (written as integers)")


def main():
    parser = argparse.ArgumentParser(
        description="Reorder columns, assign Global_ID and flip normals on "
                    "CloudCompare-labelled point clouds."
    )
    parser.add_argument("-i", "--input_dir", required=True,
                        help="directory of labelled .txt files (x y z label nx ny nz)")
    parser.add_argument("-o", "--output_dir", required=True,
                        help="directory to write the prepared files into")
    parser.add_argument("--prefix", required=True,
                        help="cohort marker prepended to every Global_ID, e.g. 0207")
    parser.add_argument("--keep_normals", action="store_true",
                        help="do not flip the normals (default is to flip them "
                             "outward, which is what the models were trained on)")
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        raise SystemExit(f"Input directory not found: {args.input_dir}")
    if not args.prefix.isdigit():
        raise SystemExit(f"--prefix must be digits only, got {args.prefix!r}")

    prepare(args.input_dir, args.output_dir, args.prefix,
            flip_normals=not args.keep_normals)


if __name__ == "__main__":
    main()
