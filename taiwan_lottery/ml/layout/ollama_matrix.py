"""Plain Ollama matrix protocol shared by HTTP and CLI acceptance."""
from dataclasses import dataclass
import json
import re

from .ollama_vision import Cell, Transcription


def matrix_prompt(rows=None, cols=None):
    shape = f"盤面為 {rows} 列、{cols} 欄，每列都必須有 {cols} 格。" if rows else "依照片判斷列數與欄數。"
    return (
        "請逐格辨識照片中的刮刮卡盤面。" + shape +
        "依原始位置由上到下、由左到右，只輸出 JSON 二維陣列。"
        '已開且看得清楚用整數，未開用 null，已開但看不清楚用 "?"。'
        "不要猜測、補數、去重、交換位置或輸出任何解釋。"
    )


# Match quoted JSON strings first, so leading-zero repair cannot touch their contents.
_tokens = re.compile(r'"(?:[^"\\]|\\.)*"|(?<=[\[,])\s*(-?0[0-9]+)(?=\s*[,\]])')
_fence = re.compile(r"```(?:json(?=[\s\[])|(?=\s*\[))\s*(.*?)(```|\Z)", re.S | re.I)
def _invalid_constant(token):
    raise ValueError(f"不是 JSON 數值：{token}")


_decoder = json.JSONDecoder(parse_constant=_invalid_constant)


def _normalize_number(match):
    token = match[1]
    if token is None:
        return match[0]
    # Bound conversions and leave unreasonably long tokens for JSON validation.
    if len(token) > 16:
        return match[0]
    return match[0][:-len(token)] + str(int(token))


def _completed_cells(row_text):
    values = []
    rest = row_text[1:].lstrip()
    while rest:
        try:
            value, end = _decoder.raw_decode(rest)
        except (ValueError, RecursionError):
            break
        suffix = rest[end:].lstrip()
        # A trailing digit could be part of a token cut off by the stream.
        if not suffix or suffix[0] not in ",]":
            break
        values.append(value)
        if suffix[0] == "]":
            break
        rest = suffix[1:].lstrip()
    return values


def _read_matrix(text):
    blocks = _fence.findall(text)
    if len(blocks) > 1:
        return None, "找到多個 Markdown 區塊，無法確認哪一個是盤面。"
    content = _tokens.sub(_normalize_number, blocks[0][0] if blocks else text).strip()
    fence_issue = "Markdown 區塊未結束。" if blocks and not blocks[0][1] else None
    try:
        return _decoder.decode(content), fence_issue
    except json.JSONDecodeError as exc:
        reason = f"JSON 格式不完整或錯誤（第 {exc.lineno} 行、第 {exc.colno} 字元：{exc.msg}）。"
    except (ValueError, RecursionError) as exc:
        reason = str(exc)

    # Recover a source prefix at explicit row and cell boundaries.
    # Stop at the first syntax error; scanning ahead could move rows or cells.
    if not content.startswith("["):
        return None, reason
    prefix = []
    rest = content[1:].lstrip()
    while rest.startswith("["):
        try:
            row, end = _decoder.raw_decode(rest)
        except (ValueError, RecursionError):
            if cells := _completed_cells(rest):
                prefix.append(cells)
            break
        prefix.append(row)
        rest = rest[end:].lstrip()
        if not rest.startswith(","):
            break
        rest = rest[1:].lstrip()
    return prefix or None, reason


def _cell(value):
    if isinstance(value, str):
        token = value.strip()
        if token.casefold() == "null":
            value = None
        elif re.fullmatch(r"-?[0-9]{1,16}", token):
            value = int(token)
    if value is None:
        return Cell.model_construct(state="UNOPENED", value=None)
    if value == "?":
        return Cell.model_construct(state="UNCERTAIN", value=None)
    if type(value) is int:
        return Cell.model_construct(state="OPENED", value=value)
    raise ValueError("應為整數、null 或「?」")


@dataclass
class MatrixInspection:
    board: Transcription | None
    diagnostics: dict
    unresolved_positions: set[tuple[int, int]]


def inspect_matrix(text, rows=None, cols=None):
    matrix, syntax_issue = _read_matrix(text)
    expected = {"rows": rows, "cols": cols, "cells": rows * cols} if rows is not None else None
    is_array = isinstance(matrix, list)
    widths = [len(row) if isinstance(row, list) else None for row in matrix] if is_array else []
    height = len(widths) if is_array else None
    width = widths[0] if widths and None not in widths and len(set(widths)) == 1 else None
    count = sum(1 if n is None else n for n in widths) if is_array else None
    issues = [syntax_issue] if syntax_issue else []
    if not is_array or not widths:
        issues.append("未找到非空的二維矩陣。")
    if expected and height is not None and height != rows:
        issues.append(f"列數不符：預期 {rows} 列，輸出 {height} 列。")
    if expected and count is not None and count != expected["cells"]:
        issues.append(f"格數不符：預期 {expected['cells']} 格，輸出 {count} 格。")
    normalized = []
    for index, row in enumerate(matrix if is_array else [], 1):
        cells = []
        normalized.append(cells)
        if not isinstance(row, list):
            issues.append(f"第 {index} 列不是陣列。")
            continue
        if not row or (cols is not None and len(row) != cols):
            issues.append(f"第 {index} 列輸出 {len(row)} 格" + (f"，預期 {cols} 格。" if cols is not None else "。"))
        for col, value in enumerate(row, 1):
            try:
                cells.append(_cell(value))
            except ValueError as exc:
                issues.append(f"R{index}C{col} {exc}。")
                cells.append(None)
    if is_array and widths and width is None and cols is None:
        issues.append("各列欄數不同，無法確認矩形尺寸。")
    target_rows, target_cols = (rows, cols) if expected else (height, width)
    usable_shape = (target_rows is not None and target_cols is not None
                    and 1 <= target_rows <= 100 and 1 <= target_cols <= 100
                    and target_rows * target_cols <= 400)
    if target_rows is not None and target_cols is not None and not usable_shape:
        issues.append("盤面必須為矩形，列與欄各 1 至 100，總格數最多 400。")

    board = None
    unresolved = set()
    if usable_shape and any(cell is not None for row in normalized for cell in row):
        # The editable grid is separate from the exact model matrix. If a row
        # or column could have shifted, leave the affected positions unassigned.
        placed = []
        for r in range(target_rows):
            align = not syntax_issue and height == target_rows and widths[r] == target_cols
            for c in range(target_cols):
                cell = normalized[r][c] if align else None
                if cell is None:
                    unresolved.add((r+1,c+1))
                    cell = Cell.model_construct(state="UNCERTAIN",value=None)
                placed.append(cell)
        board = Transcription.model_construct(rows=target_rows,cols=target_cols,cells=placed)
    diagnostics = {"raw_output":text,"expected":expected,"actual":{
        "rows":height,"cols":width,"row_lengths":widths,"cells":count,
        "partial":bool(syntax_issue and is_array)},
        "issues":issues,"source_matrix":matrix if is_array and issues else None}
    return MatrixInspection(board, diagnostics, unresolved)


def parse_matrix(text, rows=None, cols=None):
    inspected = inspect_matrix(text, rows, cols)
    if inspected.board is None or inspected.diagnostics["issues"]:
        raise ValueError(" ".join(inspected.diagnostics["issues"]) or "無法確認盤面。")
    return inspected.board


class MatrixCounter:
    """Count complete scalar cells only after the enclosing row has started."""
    cell = re.compile(r'\s*(?:-?[0-9]+|null|"(?:\s*-?[0-9]+\s*|\s*(?i:null)\s*|\?)")\s*([,\]])')
    between_rows = re.compile(r'\s*,?\s*\[')

    def __init__(self):
        self.started = False
        self.in_row = False
        self.count = 0
        self.buffer = ""

    def feed(self,text):
        if not self.started:
            _, bracket, text = text.partition("[")
            if not bracket:
                return
            self.started = True
        self.buffer += text
        while True:
            if self.in_row:
                match = self.cell.match(self.buffer)
                if not match:
                    return
                self.count += 1
                self.in_row = match[1] != "]"
            else:
                match = self.between_rows.match(self.buffer)
                if not match:
                    return
                self.in_row = True
            self.buffer = self.buffer[match.end():]
