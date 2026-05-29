"""Synthetic data generation package."""

from data.synthetic_generator import (
    MACRO_COLUMNS,
    SyntheticDataset,
    generate_all,
    generate_chart_images,
    generate_macro_dataset,
    generate_text_snippets,
)

__all__ = [
    "SyntheticDataset",
    "generate_all",
    "generate_macro_dataset",
    "generate_text_snippets",
    "generate_chart_images",
    "MACRO_COLUMNS",
]
