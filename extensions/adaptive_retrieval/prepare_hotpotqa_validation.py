import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(test_size):
    input_path = "data/data/original/hotpotqa_dev.csv"
    output_dir = "data/data/modified"

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=42,
        shuffle=True,
    )

    os.makedirs(output_dir, exist_ok=True)

    val_path = os.path.join(output_dir, "hotpotqa_val.csv")
    test_path = os.path.join(output_dir, "hotpotqa_test.csv")

    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Original dev set: {len(df)}")
    print(f"Validation set:   {len(val_df)}")
    print(f"Test set:         {len(test_df)}")
    print(f"\nSaved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split HotpotQA dev into validation and test sets."
    )

    parser.add_argument(
        "--test_size",
        type=float,
        required=True,
        help="Share of examples assigned to the test set (0-1).",
    )

    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        parser.error("--test_size must be between 0 and 1.")

    split_dataset(args.test_size)