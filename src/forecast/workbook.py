"""The planning workbook.

Values are written as values, except where a reader would expect to change an
input and see the effect: the service level on the Stock sheet, and totals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .models import MODEL_LABELS

BOLD = Font(bold=True)
TITLE = Font(bold=True, size=13)
NOTE = Font(italic=True, color="595959")
RULE = Border(bottom=Side(style="thin", color="000000"))
INPUT = Font(bold=True, color="1F4E79")
PCT = "0.0%"
NUM = "#,##0"
DEC = "0.00"
DEC3 = "0.000"


def _header(ws, row: int, labels: list[str]) -> None:
    for col, label in enumerate(labels, start=1):
        cell = ws.cell(row=row, column=col, value=label)
        cell.font = BOLD
        cell.border = RULE
        cell.alignment = Alignment(wrap_text=True, vertical="bottom")


def _widths(ws, widths: list[float]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _table(ws, start_row: int, frame: pd.DataFrame, formats: dict[str, str] | None = None) -> int:
    formats = formats or {}
    _header(ws, start_row, list(frame.columns))
    for r, row in enumerate(frame.itertuples(index=False), start=start_row + 1):
        for c, (name, value) in enumerate(zip(frame.columns, row, strict=True), start=1):
            if isinstance(value, np.generic):
                value = value.item()
            cell = ws.cell(row=r, column=c, value=value)
            if name in formats:
                cell.number_format = formats[name]
    return start_row + len(frame) + 1


def build(
    path: Path,
    *,
    meta: dict,
    selection: dict,
    backtest: pd.DataFrame,
    intervals_summary: pd.DataFrame,
    stocking_backtest: pd.DataFrame,
    test: pd.DataFrame,
    test_stocking: pd.DataFrame,
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    items: pd.DataFrame,
) -> None:
    wb = Workbook()

    # ---------------------------------------------------------------- Summary
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "Demand forecast and weekly stock levels: store CA_3, department FOODS_3"
    ws["A1"].font = TITLE
    lines = [
        ("Prepared by", meta["author"]),
        ("Date", meta["date"]),
        ("Data", "M5 competition data (Walmart), daily unit sales to " + meta["last_date"]),
        ("Forecast period", f"{meta['first_forecast_date']} to {meta['last_forecast_date']}"),
        ("Items", meta["n_items"]),
        ("Model", MODEL_LABELS[selection["chosen"]]),
        ("Stock quantiles", meta["interval_method_label"]),
        ("Status", "Independent analysis of public data; not an operational forecast."),
    ]
    for r, (k, v) in enumerate(lines, start=3):
        ws.cell(row=r, column=1, value=k).font = BOLD
        ws.cell(row=r, column=2, value=v)

    r = 3 + len(lines) + 1
    ws.cell(row=r, column=1, value="How to use this workbook").font = BOLD
    notes = [
        "Stock: recommended stock per item and week. Change the service level in cell "
        "Stock!B3 (90%, 95% or 98%); the stock column and totals update.",
        "Forecast_daily: daily point forecast and upper quantiles per item.",
        "Backtest: accuracy of every model in the five backtest windows, and how the "
        "stock levels performed there. Results for the held-out test window are below.",
        "In testing, stock at the 95% level was short slightly more often than 5% of "
        "item-weeks. For a true 5% rate, use the 98% level.",
        "Items: demand class and history summary per item. Dictionary: column definitions.",
        "Stock levels cover demand in each week on its own. They ignore stock carried "
        "over, lead times and pack sizes, and should be read as demand-side targets.",
    ]
    for k, text in enumerate(notes, start=r + 1):
        ws.cell(row=k, column=1, value=text)
    r = r + len(notes) + 2

    ws.cell(row=r, column=1, value="Held-out test window, " + meta["test_dates"]).font = BOLD
    r = _table(ws, r + 1, test, {"WRMSSE": DEC3, "MAE": DEC, "Bias": PCT, "Total WAPE": PCT})
    r += 1
    ws.cell(row=r, column=1, value="Stock levels in the test window").font = BOLD
    r = _table(
        ws,
        r + 1,
        test_stocking,
        {
            "Target stockout rate": PCT,
            "Observed stockout rate": PCT,
            "Units short": NUM,
            "Share of demand short": PCT,
            "Surplus units": NUM,
            "Stock as share of demand": DEC,
        },
    )
    _widths(ws, [26, 22, 14, 14, 16, 14, 14])

    # ---------------------------------------------------------------- Stock
    ws = wb.create_sheet("Stock")
    ws["A1"] = "Recommended weekly stock by item"
    ws["A1"].font = TITLE
    ws["A3"] = "Service level"
    ws["A3"].font = BOLD
    ws["B3"] = 0.95
    ws["B3"].number_format = "0%"
    ws["B3"].font = INPUT
    dv = DataValidation(type="list", formula1='"0.9,0.95,0.98"', allow_blank=False)
    dv.error = "Choose 0.9, 0.95 or 0.98."
    ws.add_data_validation(dv)
    dv.add("B3")
    ws["C3"] = "Input: 90%, 95% or 98%"
    ws["C3"].font = NOTE

    header_row = 6
    cols = [
        "Item",
        "Week",
        "Week start",
        "Week end",
        "Forecast (units)",
        "Stock at 90%",
        "Stock at 95%",
        "Stock at 98%",
        "Stock at selected level",
    ]
    _header(ws, header_row, cols)
    for i, row in enumerate(weekly.itertuples(index=False), start=header_row + 1):
        ws.cell(row=i, column=1, value=row.item_id)
        ws.cell(row=i, column=2, value=int(row.week))
        ws.cell(row=i, column=3, value=row.week_start).number_format = "yyyy-mm-dd"
        ws.cell(row=i, column=4, value=row.week_end).number_format = "yyyy-mm-dd"
        ws.cell(row=i, column=5, value=round(float(row.forecast), 1)).number_format = "0.0"
        ws.cell(row=i, column=6, value=int(row.q90))
        ws.cell(row=i, column=7, value=int(row.q95))
        ws.cell(row=i, column=8, value=int(row.q98))
        ws.cell(
            row=i,
            column=9,
            value=f"=IF($B$3=0.9,F{i},IF($B$3=0.98,H{i},G{i}))",
        )
    last = header_row + len(weekly)
    ws["A4"] = "Total, all items and weeks"
    ws["A4"].font = BOLD
    for col in "EFGHI":
        cell = ws[f"{col}4"]
        cell.value = f"=SUM({col}{header_row + 1}:{col}{last})"
        cell.number_format = NUM
        cell.font = BOLD
    ws.freeze_panes = ws.cell(row=header_row + 1, column=2)
    ws.auto_filter.ref = f"A{header_row}:I{last}"
    _widths(ws, [16, 7, 12, 12, 11, 10, 10, 10, 12])

    # ---------------------------------------------------------------- Forecast_daily
    ws = wb.create_sheet("Forecast_daily")
    frame = daily.rename(
        columns={
            "item_id": "Item",
            "date": "Date",
            "point": "Point forecast",
            "q50": "50%",
            "q80": "80%",
            "q90": "90%",
            "q95": "95%",
            "q98": "98%",
        }
    )
    _table(ws, 1, frame, {"Date": "yyyy-mm-dd", "Point forecast": DEC})
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(frame.shape[1])}{len(frame) + 1}"
    _widths(ws, [16, 12, 13, 8, 8, 8, 8, 8])

    # ---------------------------------------------------------------- Backtest
    ws = wb.create_sheet("Backtest")
    ws["A1"] = "Point accuracy by model and backtest window (WRMSSE, lower is better)"
    ws["A1"].font = TITLE
    r = _table(
        ws, 3, backtest, {c: DEC3 for c in backtest.columns if c != "Model"} | {"Beats naive": "0"}
    )
    ws.cell(row=r + 1, column=1, value=meta["selection_note"]).font = NOTE
    r += 3
    ws.cell(row=r, column=1, value="Quantile methods for the chosen model").font = BOLD
    r = _table(
        ws,
        r + 1,
        intervals_summary,
        {"Scaled pinball": DEC3} | {c: PCT for c in intervals_summary.columns if "%" in c},
    )
    r += 1
    ws.cell(row=r, column=1, value="Weekly stock levels in the backtest").font = BOLD
    _table(
        ws,
        r + 1,
        stocking_backtest,
        {
            "Target stockout rate": PCT,
            "Observed stockout rate": PCT,
            "Units short": NUM,
            "Share of demand short": PCT,
            "Surplus units": NUM,
            "Stock as share of demand": DEC,
        },
    )
    _widths(ws, [26, 13, 13, 13, 13, 13, 11, 11, 11])

    # ---------------------------------------------------------------- Items
    ws = wb.create_sheet("Items")
    _table(
        ws,
        1,
        items,
        {
            "Mean daily units": DEC,
            "Zero-sale days": PCT,
            "ADI": DEC,
            "CV2": DEC,
            "Last price ($)": DEC,
        },
    )
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(items.shape[1])}{len(items) + 1}"
    _widths(ws, [16, 12, 12, 12, 13, 12, 9, 9, 12])

    # ---------------------------------------------------------------- Dictionary
    ws = wb.create_sheet("Dictionary")
    _header(ws, 1, ["Sheet", "Column", "Meaning"])
    for r, (sheet, col, text) in enumerate(meta["dictionary"], start=2):
        ws.cell(row=r, column=1, value=sheet)
        ws.cell(row=r, column=2, value=col)
        ws.cell(row=r, column=3, value=text).alignment = Alignment(wrap_text=True)
    _widths(ws, [16, 24, 90])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
