"""Excel export of the merged statement table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


def to_xlsx(df: pd.DataFrame, out_path: Path | str, raw_tables=None, warnings=(), deterministic=None) -> Path:
    """Write df to xlsx with light formatting: bold header, frozen top row,
    roughly auto-sized columns (capped)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Statement")
        frames = {"Statement": df}
        if deterministic is not None:
            deterministic.to_excel(writer, index=False, sheet_name="Deterministic")
            frames["Deterministic"] = deterministic
        sources = []
        for idx, table in enumerate(raw_tables or [], start=1):
            name = f"Raw_{idx}"
            frames[name] = table.df
            table.df.to_excel(writer, index=False, sheet_name=name)
            sources.append({"Sheet": name, "PDF page": table.page_no,
                            "View": ("Unaligned source text" if getattr(table, "unstructured", False)
                                     else "Full-page recovery" if getattr(table, "recovered", False) else "Layout table"),
                            "Rows": len(table.df), "Columns": len(table.df.columns)})
        if sources:
            source_df = pd.DataFrame(sources)
            source_df.to_excel(writer, index=False, sheet_name="Sources")
            frames["Sources"] = source_df
            review = pd.DataFrame({"Review notes": [
                "OCR may misread financial values. Compare Statement with the PDF and Raw sheets; "
                "Raw sheets include every extraction view and may overlap.", *warnings
            ]})
            review.to_excel(writer, index=False, sheet_name="Review")
            frames["Review"] = review

        for name, frame in frames.items():
            ws = writer.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "A2"
            # Extracted text must remain literal, including account IDs and '=…'.
            for row in ws:
                for cell in row:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
                        cell.number_format = "@"
            for col_idx, col in enumerate(frame.columns, start=1):
                sample = frame.iloc[:, col_idx - 1].fillna("").astype(str).head(200)
                width = max([len(str(col))] + [len(value) for value in sample])
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(width + 2, 8), 45)

    return out_path
