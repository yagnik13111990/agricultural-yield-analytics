from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

@dataclass(frozen= True)
class Splitted:
    """Training, validation, and test partitions ordered through time."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def train_validation_test_split(
        data: pd.DataFrame,
        *,
        train_end_year: int = 2007,
        validation_end_year: int = 2010,
        year_column: str = "year"
) -> Splitted:
    
    """Split observations chronologically without using future information.

    Training contains years up to ``train_end_year``. Validation contains the
    following years through ``validation_end_year``. Test contains every later
    year. Each returned partition is sorted deterministically.
    """

    if year_column not in data.columns:
        raise ValueError(f"Missing year column: {year_column}")
    if data.empty:
        raise ValueError("Cannot split an empty dataset.")
    if train_end_year >= validation_end_year:
        raise ValueError(
            "train_end_year must be earlier than validation_end_year."
        )
    if data[year_column].isna().any():
        raise ValueError("Year values cannot be missing.")

    sort_cols = [col for col in [year_column, "area", "item"] if col in data.columns]

    ordered = data.sort_values(sort_cols).reset_index(drop= True)

    train_data = ordered.loc[ordered[year_column].le(train_end_year)].reset_index(drop= True)

    validation_data = ordered.loc[ordered[year_column].gt(train_end_year) &
                                ordered[year_column].le(validation_end_year)].reset_index(drop= True)

    test_data = ordered.loc[ordered[year_column].gt(validation_end_year)].reset_index(drop= True)

    partitioned = {
        "train": train_data,
        "validation": validation_data,
        "test": test_data
    }

    empty_partition = [name for name, partition in partitioned.items() if partition.empty]

    if empty_partition:
        names = " ".join(empty_partition)
        raise ValueError(f"Temporal split created empty partitions: {names}")

    if len(train_data) + len(validation_data) + len(test_data) != len(ordered):
        raise RuntimeError("Temporal split did not allocate every observation.")

    return Splitted(
        train= train_data,
        validation= validation_data,
        test= test_data
    )
