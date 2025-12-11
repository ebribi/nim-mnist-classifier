type
  Matrix* = object
    data*: seq[float]
    rows*, cols*: int

proc newMatrix*(rows, cols: int): Matrix {.inline.} =
  Matrix(data: newSeq[float](rows * cols), rows: rows, cols: cols)

proc `[]`*(m: Matrix, i, j: int): float {.inline.} =
  m.data[i * m.cols + j]

proc `[]=`*(m: var Matrix, i, j: int, val: float) {.inline.} =
  m.data[i * m.cols + j] = val

proc `[]`*(m: var Matrix, i: int): seq[float] =
  result = newSeq[float](m.cols)
  for j in 0..<m.cols:
    result[j] = m[i,j]

proc len*(m: Matrix): int {.inline.} = m.rows
