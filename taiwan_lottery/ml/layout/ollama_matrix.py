"""Plain Ollama matrix protocol shared by HTTP and CLI acceptance."""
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


def parse_matrix(text, rows=None, cols=None):
    text = text.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I):
        text = fenced[1]
    matrix = json.loads(text)
    if not isinstance(matrix,list) or not 1 <= len(matrix) <= 100 or not isinstance(matrix[0],list):
        raise ValueError("Expected a rectangular matrix")
    height, width = len(matrix), len(matrix[0])
    if (not 1 <= width <= 100 or height*width > 400 or
        any(not isinstance(row,list) or len(row)!=width for row in matrix) or
        (rows is not None and (height,width)!=(rows,cols))):
        raise ValueError("Matrix dimensions differ")
    cells = []
    for row in matrix:
        for value in row:
            if value is None:
                cell = Cell.model_construct(state="UNOPENED",value=None)
            elif value == "?":
                cell = Cell.model_construct(state="UNCERTAIN",value=None)
            elif type(value) is int:
                cell = Cell.model_construct(state="OPENED",value=value)
            else:
                raise ValueError("Expected integer, null or ?")
            cells.append(cell)
    return Transcription.model_construct(rows=height,cols=width,cells=cells)


class MatrixCounter:
    """Count complete scalar cells only after the enclosing row has started."""
    cell = re.compile(r'\s*(?:-?\d+|null|"\?")\s*([,\]])')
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
