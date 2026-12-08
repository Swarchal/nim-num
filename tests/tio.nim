import std/[unittest, math, os]
import num

# The .npy fixtures in tests/data were written by numpy 2.2's `np.save`.
let dataDir = currentSourcePath().parentDir() / "data"
let scratchDir = getTempDir() / "num_tio"
createDir(scratchDir)

proc fixture(name: string): string =
  dataDir / name

proc scratch(name: string): string =
  scratchDir / name

suite "npy files written by numpy":
  test "float, int and bool":
    let floats = load[float](fixture("float2d.npy"))
    check floats.shape == @[2, 3]
    check floats.toSeq() == @[0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    let ints = load[int](fixture("int1d.npy"))
    check ints.shape == @[4]
    check ints.toSeq() == @[-3, 0, 7, 1099511627776]
    check load[bool](fixture("bool1d.npy")).toSeq() == @[true, false, true]

  test "0-d, empty and non-finite":
    let scalar = load[float](fixture("scalar.npy"))
    check scalar.shape.len == 0
    check scalar.item == 2.5
    let empty = load[float](fixture("empty.npy"))
    check empty.shape == @[0, 3]
    let special = load[float](fixture("version2.npy")).toSeq()
    check special[0] == 1.0
    check special[1].isNaN
    check special[2] == Inf
    check special[3] == -0.5

  test "Fortran order is a transposed array":
    let a = load[float](fixture("fortran.npy"))
    check a.shape == @[3, 2]
    check a.toSeq() == @[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    check a.isContiguous

  test "a dtype that does not match the element type raises":
    expect ValueError:
      discard load[int](fixture("float2d.npy"))
    expect ValueError:
      discard load[float](fixture("float32.npy"))

  test "a file that is not npy raises":
    writeFile(scratch("not.npy"), "hello")
    expect ValueError:
      discard load[float](scratch("not.npy"))
    let header = readFile(fixture("float2d.npy"))
    writeFile(scratch("truncated.npy"), header[0 ..< header.len - 8])
    expect ValueError:
      discard load[float](scratch("truncated.npy"))

suite "npy round trip":
  test "save writes what numpy writes":
    let a = arange(6).reshape(2, 3).astype(float) / 4.0
    save(a, scratch("float2d.npy"))
    check readFile(scratch("float2d.npy")) == readFile(fixture("float2d.npy"))
    save(toNDArray(@[true, false, true]), scratch("bool1d.npy"))
    check readFile(scratch("bool1d.npy")) == readFile(fixture("bool1d.npy"))
    save(initNDArray[float](newSeq[int](), @[2.5]), scratch("scalar.npy"))
    check readFile(scratch("scalar.npy")) == readFile(fixture("scalar.npy"))

  test "every supported type comes back unchanged":
    let floats = toNDArray(@[@[1.5, NegInf], @[-0.0, 1e300]])
    save(floats, scratch("f.npy"))
    check load[float](scratch("f.npy")) == floats
    let ints = toNDArray(@[low(int), -1, 0, high(int)])
    save(ints, scratch("i.npy"))
    check load[int](scratch("i.npy")) == ints
    let flags = toNDArray(@[@[true], @[false]])
    save(flags, scratch("b.npy"))
    check load[bool](scratch("b.npy")) == flags

  test "a view is saved in row-major order":
    let a = arange(12).reshape(3, 4)
    save(a.t, scratch("view.npy"))
    let back = load[int](scratch("view.npy"))
    check back.shape == @[4, 3]
    check back == a.t

  test "an empty array":
    save(zeros[float](0, 3), scratch("empty.npy"))
    check load[float](scratch("empty.npy")).shape == @[0, 3]

suite "delimited text":
  test "loadtxt reads a table":
    writeFile(scratch("t.csv"), "x,y\n# comment\n1, 2\n\n3,4.5 # note\nnan,-inf\n")
    let a = loadtxt(scratch("t.csv"), skipRows = 1)
    check a.shape == @[3, 2]
    let values = a.toSeq()
    check values[0 .. 3] == @[1.0, 2.0, 3.0, 4.5]
    check values[4].isNaN
    check values[5] == NegInf

  test "loadtxt squeezes a single row, column or value, as numpy does":
    writeFile(scratch("row.csv"), "1,2,3\n")
    check loadtxt(scratch("row.csv")).shape == @[3]
    writeFile(scratch("column.csv"), "1\n2\n")
    check loadtxt(scratch("column.csv")).shape == @[2]
    writeFile(scratch("one.csv"), "5\n")
    let one = loadtxt(scratch("one.csv"))
    check one.shape.len == 0
    check one.item == 5.0
    writeFile(scratch("blank.csv"), "")
    check loadtxt(scratch("blank.csv")).shape == @[0]

  test "loadtxt with another delimiter":
    writeFile(scratch("t.tsv"), "1\t2\n3\t4\n")
    check loadtxt(scratch("t.tsv"), delimiter = '\t').toSeq() == @[1.0, 2.0, 3.0, 4.0]

  test "loadtxt raises on ragged rows and on text":
    writeFile(scratch("ragged.csv"), "1,2\n3\n")
    expect ValueError:
      discard loadtxt(scratch("ragged.csv"))
    writeFile(scratch("text.csv"), "1,two\n")
    expect ValueError:
      discard loadtxt(scratch("text.csv"))

  test "savetxt writes rows, and a 1-d array as a column":
    savetxt(arange(6).reshape(2, 3), scratch("ints.csv"))
    check readFile(scratch("ints.csv")) == "0,1,2\n3,4,5\n"
    savetxt(toNDArray(@[0.1, 2.0]), scratch("column.csv"), delimiter = ' ')
    check readFile(scratch("column.csv")) == "0.1\n2.0\n"

  test "savetxt then loadtxt loses nothing":
    let a = toNDArray(@[@[0.1, 1.0 / 3.0, 1e-300], @[NegInf, 123456789.125, -0.0]])
    savetxt(a, scratch("round.csv"))
    check loadtxt(scratch("round.csv")) == a

  test "savetxt raises unless 1-d or 2-d":
    expect ValueError:
      savetxt(zeros[float](2, 2, 2), scratch("cube.csv"))
    expect ValueError:
      savetxt(initNDArray[float](newSeq[int](), @[1.0]), scratch("scalar.csv"))
