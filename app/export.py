"""Excel export of the merged statement table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


def to_xlsx(df: pd.DataFrame, out_path: Path | str) -> Path:
    """Write df to xlsx with light formatting: bold header, frozen top row,
    roughly auto-sized columns (capped)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Statement")
        ws = writer.sheets["Statement"]

        # Bold header
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "A2"

        # Column widths from max content length, capped at 45
        for col_idx, col in enumerate(df.columns, start=1):
            header_len = len(str(col))
            sample = df[col].fillna("").astype(str).head(200)
            width = max([header_len] + [len(v) for v in sample]) if len(sample) else header_len
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(width + 2, 8), 45)

    return out_path
