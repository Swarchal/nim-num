## Reading and writing arrays: numpy's `.npy` format, and delimited text.
##
## `.npy` is a short text header — a Python dict literal naming the dtype,
## the memory order and the shape — followed by the raw buffer. Three dtypes
## are understood, one per element type: `<f8` for `float`, `<i8` for `int`
## and `|b1` for `bool`, all little-endian. `save` writes format version 1.0
## in C order, byte-for-byte what `numpy.save` writes; `load` also reads
## versions 2.0 and 3.0 and Fortran-ordered data, which is what numpy writes
## for a transposed array.

import std/[algorithm, strutils]
import core
import shape

const npyMagic = "\x93NUMPY"

# --- element encoding --------------------------------------------------------

func npyDescr[T](): string =
  ## The `.npy` dtype string for an element type.
  when T is float:
    "<f8"
  elif T is int and sizeof(int) == 8:
    "<i8"
  elif T is bool:
    "|b1"
  else:
    {.error: "npy files hold only float, int (64-bit) or bool elements".}

func elementWidth[T](): int =
  when T is bool: 1 else: 8

func elementBits[T](value: T): uint64 =
  when T is float:
    cast[uint64](value)
  elif T is int:
    cast[uint64](value)
  else:
    uint64(ord(value))

func elementFromBits[T](bits: uint64): T =
  when T is float:
    cast[float](bits)
  elif T is int:
    cast[int](bits)
  else:
    bits != 0

proc addLittleEndian(bytes: var string, bits: uint64, width: int) =
  for byteIndex in 0 ..< width:
    bytes.add char((bits shr (8 * byteIndex)) and 0xff)

func readLittleEndian(bytes: string, start, width: int): uint64 =
  for byteIndex in 0 ..< width:
    result = result or (uint64(ord(bytes[start + byteIndex])) shl (8 * byteIndex))

# --- the header --------------------------------------------------------------

func shapeTuple(shape: seq[int]): string =
  ## A shape as Python writes a tuple: `()`, `(3,)`, `(2, 3)`.
  case shape.len
  of 0:
    "()"
  of 1:
    "(" & $shape[0] & ",)"
  else:
    "(" & shape.join(", ") & ")"

func npyHeader(descr: string, shape: seq[int]): string =
  ## The magic string, version 1.0, the header length and the dict, padded
  ## with spaces so the data starts on a 64-byte boundary, as numpy does.
  var dict =
    "{'descr': '" & descr & "', 'fortran_order': False, 'shape': " & shapeTuple(shape) &
    ", }"
  let prefixLength = npyMagic.len + 2 + 2
  let unpadded = prefixLength + dict.len + 1
  let padding = (64 - unpadded mod 64) mod 64
  dict.add repeat(' ', padding)
  dict.add '\n'
  if dict.len > int(high(uint16)):
    raise newException(ValueError, "save: the shape is too long for an npy header")
  result = npyMagic & "\x01\x00"
  result.addLittleEndian(uint64(dict.len), 2)
  result.add dict

func headerField(header, key, path: string): string =
  ## The text after `'key':` up to the end of its value. Only the three
  ## keys numpy writes are asked for, and none of their values holds a comma
  ## outside parentheses, so the value ends at the first comma not inside
  ## a tuple.
  let keyPosition = header.find("'" & key & "'")
  if keyPosition < 0:
    raise
      newException(ValueError, "load: " & path & " has no '" & key & "' in its header")
  var position = header.find(':', keyPosition) + 1
  var depth = 0
  while position < header.len:
    let character = header[position]
    if character == '(':
      inc depth
    elif character == ')':
      dec depth
    elif depth == 0 and character in {',', '}'}:
      break
    result.add character
    inc position
  result = result.strip()

func parseShape(text, path: string): seq[int] =
  if not (text.startsWith('(') and text.endsWith(')')):
    raise newException(ValueError, "load: " & path & " has a malformed shape " & text)
  for field in text[1 ..^ 2].split(','):
    let trimmed = field.strip()
    if trimmed.len > 0:
      result.add parseInt(trimmed)

# --- .npy --------------------------------------------------------------------

proc save*[T](a: NDArray[T], path: string) =
  ## Writes `a` to `path` as a `.npy` file, which `numpy.load` reads back.
  ## Any view can be saved: the values are written in row-major order.
  var bytes = npyHeader(npyDescr[T](), a.shape)
  for value in a:
    bytes.addLittleEndian(elementBits(value), elementWidth[T]())
  writeFile(path, bytes)

proc load*[T](path: string): NDArray[T] =
  ## Reads a `.npy` file. The element type is named, as everywhere in this
  ## library — `load[float]("a.npy")` — and must match the file's dtype:
  ## `<f8` for `float`, `<i8` for `int`, `|b1` for `bool`. A file of
  ## another dtype raises rather than being converted; `astype` does that.
  let bytes = readFile(path)
  if not bytes.startsWith(npyMagic) or bytes.len < 10:
    raise newException(ValueError, "load: " & path & " is not an npy file")
  let majorVersion = ord(bytes[6])
  var headerStart, headerLength: int
  case majorVersion
  of 1:
    headerStart = 10
    headerLength = int(readLittleEndian(bytes, 8, 2))
  of 2, 3:
    headerStart = 12
    headerLength = int(readLittleEndian(bytes, 8, 4))
  else:
    raise newException(
      ValueError, "load: " & path & " has unsupported npy version " & $majorVersion
    )
  let dataStart = headerStart + headerLength
  if bytes.len < dataStart:
    raise newException(ValueError, "load: " & path & " has a truncated header")
  let header = bytes[headerStart ..< dataStart]

  let descr = headerField(header, "descr", path).strip(chars = {'\'', '"'})
  if descr != npyDescr[T]():
    raise newException(
      ValueError,
      "load: " & path & " holds dtype '" & descr & "', but load[" & $T & "] reads '" &
        npyDescr[T]() & "'",
    )
  let fortranOrder = headerField(header, "fortran_order", path) == "True"
  let fileShape = parseShape(headerField(header, "shape", path), path)

  let width = elementWidth[T]()
  let count = prod(fileShape)
  if bytes.len - dataStart != count * width:
    raise newException(
      ValueError,
      "load: " & path & " should hold " & $count & " values for shape " &
        shapeTuple(fileShape) & " but its data is " & $(bytes.len - dataStart) & " bytes",
    )
  var values = newSeq[T](count)
  for index in 0 ..< count:
    values[index] =
      elementFromBits[T](readLittleEndian(bytes, dataStart + index * width, width))

  if fortranOrder:
    # Column-major data is the row-major data of the transpose.
    var reversedShape = fileShape
    reversedShape.reverse()
    result = initNDArray[T](reversedShape, values).transpose().asContiguous()
  else:
    result = initNDArray[T](fileShape, values)

# --- delimited text ----------------------------------------------------------

proc loadtxt*(path: string, delimiter = ',', skipRows = 0): NDArray[float] =
  ## Reads a table of numbers, one row per line, as numpy's `loadtxt` does:
  ## the first `skipRows` lines are skipped, `#` starts a comment, blank
  ## lines are ignored, and every row must have the same number of fields.
  ## `nan`, `inf` and `-inf` are read as such. A single row or a single
  ## column comes back 1-d, a single value 0-d, and an empty file as an
  ## empty 1-d array.
  var values: seq[float]
  var rowCount = 0
  var columnCount = 0
  var lineNumber = 0
  for rawLine in lines(path):
    inc lineNumber
    if lineNumber <= skipRows:
      continue
    var line = rawLine
    let commentStart = line.find('#')
    if commentStart >= 0:
      line = line[0 ..< commentStart]
    line = line.strip()
    if line.len == 0:
      continue
    let fields = line.split(delimiter)
    if rowCount == 0:
      columnCount = fields.len
    elif fields.len != columnCount:
      raise newException(
        ValueError,
        "loadtxt: line " & $lineNumber & " of " & path & " has " & $fields.len &
          " fields, the first row had " & $columnCount,
      )
    for field in fields:
      try:
        values.add parseFloat(field.strip())
      except ValueError:
        raise newException(
          ValueError,
          "loadtxt: line " & $lineNumber & " of " & path & " has a field '" &
            field.strip() & "' that is not a number",
        )
    inc rowCount
  if rowCount == 0:
    return initNDArray[float](@[0], values)
  result = initNDArray[float](@[rowCount, columnCount], values).squeeze()

proc savetxt*[T: SomeNumber](a: NDArray[T], path: string, delimiter = ',') =
  ## Writes a 1-d or 2-d array as delimited text that `loadtxt` and numpy's
  ## `loadtxt` read back exactly. A 1-d array is written one value per
  ## line, as numpy does. Floats are written in their shortest round-trip
  ## form, so nothing is lost, rather than numpy's fixed `%.18e`.
  if a.ndim notin 1 .. 2:
    raise newException(
      ValueError, "savetxt: expected a 1-d or 2-d array, got " & $a.ndim & "-d"
    )
  let table =
    if a.ndim == 1:
      a.reshape(a.size, 1)
    else:
      a
  var text = ""
  for rowIndex in 0 ..< table.shape[0]:
    for columnIndex in 0 ..< table.shape[1]:
      if columnIndex > 0:
        text.add delimiter
      text.add $table.elemAt(rowIndex, columnIndex)
    text.add '\n'
  writeFile(path, text)
