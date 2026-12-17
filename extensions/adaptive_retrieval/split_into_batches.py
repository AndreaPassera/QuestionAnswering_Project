import argparse
import math
import os

import pandas as pd


def split_into_batches(input_path, batch_size, output_dir, shuffle, seed):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    if shuffle:
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    name = os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    n_batches = math.ceil(len(df) / batch_size)
    for i in range(n_batches):
        chunk = df.iloc[i * batch_size : (i + 1) * batch_size]
        out_path = os.path.join(output_dir, f"{name}_batch_{i:03d}.csv")
        chunk.to_csv(out_path, index=False)

    print(f"Input rows:  {len(df)}")
    print(f"Batch size:  {batch_size}")
    print(f"Batches:     {n_batches} (last one has {len(df) - (n_batches - 1) * batch_size} rows)")
    print(f"Saved to:    {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split a CSV dataset into fixed-size batches."
    )
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="data/modified/batches")
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1.")

    split_into_batches(
        args.input_path, args.batch_size, args.output_dir, args.shuffle, args.seed
    )