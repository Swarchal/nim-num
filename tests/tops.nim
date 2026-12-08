import std/[unittest, math, sequtils]
import num

suite "arithmetic":
  test "elementwise and scalar forms agree":
    let a = toNDArray(@[1.0, 2.0, 3.0])
    check (a + a).toSeq() == @[2.0, 4.0, 6.0]
    check (a + 1.0).toSeq() == @[2.0, 3.0, 4.0]
    check (1.0 + a).toSeq() == @[2.0, 3.0, 4.0]
    check (a * 2.0).toSeq() == @[2.0, 4.0, 6.0]
    check (10.0 - a).toSeq() == @[9.0, 8.0, 7.0]
    check (-a).toSeq() == @[-1.0, -2.0, -3.0]

  test "division of ints gives floats, div truncates":
    let a = toNDArray(@[1, 2, 3])
    check (a / 2).toSeq() == @[0.5, 1.0, 1.5]
    check (a div 2).toSeq() == @[0, 1, 1]
    check (a mod 2).toSeq() == @[1, 0, 1]

  test "a scalar reads from either side of /, div and mod":
    let a = toNDArray(@[1, 2, 3])
    check (6 / a).toSeq() == @[6.0, 3.0, 2.0]
    check (7 div a).toSeq() == @[7, 3, 2]
    check (7 mod a).toSeq() == @[0, 1, 1]
    let f = toNDArray(@[1.0, 2.0, 4.0])
    check (f / 2.0).toSeq() == @[0.5, 1.0, 2.0]
    check (2.0 / f).toSeq() == @[2.0, 1.0, 0.5]
    let m = arange(6).reshape(2, 3)
    check (12 div (m + 1)).shape == @[2, 3]
    check (12 div (m + 1)).toSeq() == @[12, 6, 4, 3, 2, 2]

  test "binary ops broadcast":
    let a = arange(6).reshape(2, 3)
    let b = arange(3)
    check (a + b).toSeq() == @[0, 2, 4, 3, 5, 7]
    let col = arange(2).reshape(2, 1)
    check (a + col).toSeq() == @[0, 1, 2, 4, 5, 6]
    expect ValueError: discard a + arange(4)

  test "in-place ops write through a view":
    var a = zeros[float](2, 3)
    var row = a[0, All]
    row += 5.0
    check a[0, 1] == 5.0
    check a[1, 1] == 0.0
    a += ones[float](2, 3)
    check a[1, 1] == 1.0

  test "all four compound assignments take an array as well as a scalar":
    var a = ones[float](2, 2) * 6.0
    a *= toNDArray(@[@[1.0, 2.0], @[3.0, 4.0]])
    check a.toSeq() == @[6.0, 12.0, 18.0, 24.0]
    a /= toNDArray(@[@[6.0, 6.0], @[6.0, 6.0]])
    check a.toSeq() == @[1.0, 2.0, 3.0, 4.0]
    a -= toNDArray(@[1.0, 1.0])              # the right-hand side broadcasts
    check a.toSeq() == @[0.0, 1.0, 2.0, 3.0]
    a *= 2.0
    check a.toSeq() == @[0.0, 2.0, 4.0, 6.0]

  test "a compound assignment does not stretch its destination":
    # `a` is where the answer goes; broadcasting it would aim many writes at
    # one cell
    var row = toNDArray(@[1.0, 2.0, 3.0])
    expect ValueError: row *= ones[float](2, 3)

  test "*= and /= read an overlapping source as it was":
    var a = arange(5).astype(float) + 1.0
    var win = a[1..3]
    win *= a[0..2]
    check a.toSeq() == @[1.0, 2.0, 6.0, 12.0, 5.0]

suite "comparisons":
  test "give bool arrays, elementwise":
    let a = arange(4)
    check (a > 1).toSeq() == @[false, false, true, true]
    check (a.eq 2).toSeq() == @[false, false, true, false]
    check (a.neq 2).toSeq() == @[true, true, false, true]
    check ((a > 0) and (a < 3)).toSeq() == @[false, true, true, false]
    check (not (a > 0)).toSeq() == @[true, false, false, false]

  test "== is whole-array, not elementwise":
    check arange(3) == arange(3)
    check not (arange(3) == arange(4))

  test "allclose tolerates float noise":
    let a = toNDArray(@[0.1 + 0.2, 1.0])
    check allclose(a, toNDArray(@[0.3, 1.0]))
    check not allclose(a, toNDArray(@[0.4, 1.0]))
    check not allclose(toNDArray(@[NaN]), toNDArray(@[NaN]))

  test "allclose: an infinity is close only to itself":
    check allclose(toNDArray(@[Inf, -Inf]), toNDArray(@[Inf, -Inf]))
    check not allclose(toNDArray(@[1.0]), toNDArray(@[Inf]))
    check not allclose(toNDArray(@[Inf]), toNDArray(@[1.0]))
    check not allclose(toNDArray(@[Inf]), toNDArray(@[-Inf]))
    check not allclose(toNDArray(@[1e308]), toNDArray(@[Inf]))

suite "math":
  test "ufuncs":
    check allclose(sqrt(toNDArray(@[4.0, 9.0])), toNDArray(@[2.0, 3.0]))
    check allclose(exp(zeros[float](2)), ones[float](2))
    check abs(toNDArray(@[-1, 2])).toSeq() == @[1, 2]
    check square(toNDArray(@[2, 3])).toSeq() == @[4, 9]
    check sign(toNDArray(@[-2.0, 0.0, 5.0])).toSeq() == @[-1.0, 0.0, 1.0]
    let s = sign(toNDArray(@[NaN, -1.0]))    # a hole has no sign
    check isNaN(s[0])
    check s[1] == -1.0
    check allclose(pow(toNDArray(@[2.0, 3.0]), 2.0), toNDArray(@[4.0, 9.0]))

  test "the float-only ufuncs take integers and give floats":
    let ints = toNDArray(@[1, 2, 4])
    let floats = toNDArray(@[1.0, 2.0, 4.0])
    check reciprocal(ints) == toNDArray(@[1.0, 0.5, 0.25])
    check sqrt(ints) == sqrt(floats)
    check ln(ints) == ln(floats)
    check floor(ints) == floats
    check pow(ints, 2) == toNDArray(@[1.0, 4.0, 16.0])
    check (ints ^ 0.5) == (floats ^ 0.5)
    check pow(ints, ints) == pow(floats, floats)
    check typeof(sqrt(ints)) is NDArray[float]
    # any integer width, not only `int`
    let small = toNDArray(@[1'i32, 2, 4])
    check sqrt(small) == sqrt(floats)
    check small / 2'i32 == toNDArray(@[0.5, 1.0, 2.0])
    check 4'i32 / small == toNDArray(@[4.0, 2.0, 1.0])
    check small / small == ones[float](3)
    # a float32 array keeps its precision
    check typeof(sqrt(toNDArray(@[4.0'f32]))) is NDArray[float32]

  test "maximum is elementwise, max is the fold":
    let a = toNDArray(@[1, 5, 3])
    let b = toNDArray(@[4, 2, 3])
    check maximum(a, b).toSeq() == @[4, 5, 3]
    check minimum(a, 3).toSeq() == @[1, 3, 3]
    check max(a) == 5

  test "the scalar reads from either side, as it does for every operator":
    let a = toNDArray(@[1, 5, 3])
    check maximum(3, a).toSeq() == maximum(a, 3).toSeq()
    check minimum(3, a).toSeq() == minimum(a, 3).toSeq()
    check maximum(0, a).toSeq() == @[1, 5, 3]

  test "the elementwise pair propagates a hole, as the folds do":
    # Nim's `min`/`max` are written over `<`, which is false in both
    # directions for NaN, so they returned whichever operand came first
    let a = toNDArray(@[1.0, NaN, 3.0])
    let b = toNDArray(@[2.0, 2.0, NaN])
    check isNaN(maximum(a, b)).toSeq() == @[false, true, true]
    check isNaN(minimum(a, b)).toSeq() == @[false, true, true]
    check maximum(a, b).toSeq()[0] == 2.0
    check isNaN(maximum(a, 2.0)).toSeq() == @[false, true, false]
    check isNaN(minimum(2.0, a)).toSeq() == @[false, true, false]
    check clip(a, 0.0, 2.0).toSeq()[0] == 1.0
    check isNaN(clip(a, 0.0, 2.0))[1]

  test "clip":
    check clip(arange(5), 1, 3).toSeq() == @[1, 1, 2, 3, 3]
    # an inverted bound gave whichever end each element met first
    expect ValueError: discard clip(arange(5), 3, 1)

  test "isNaN and isFinite":
    let a = toNDArray(@[1.0, NaN, Inf])
    check a.isNaN.toSeq() == @[false, true, false]
    check a.isFinite.toSeq() == @[true, false, false]

suite "where and mapping":
  test "where picks elementwise":
    let a = arange(4)
    check where(a > 1, a, zeros[int](4)).toSeq() == @[0, 0, 2, 3]
    check where(a > 1, a, -1).toSeq() == @[-1, -1, 2, 3]

  test "mapIt decides its own element type":
    let a = arange(4)
    check a.mapIt(it * 2).toSeq() == @[0, 2, 4, 6]
    check a.mapIt(it.float / 2.0).toSeq() == @[0.0, 0.5, 1.0, 1.5]
    check a.mapIt(it mod 2 == 0).toSeq() == @[true, false, true, false]

  test "zipIt sees x and y":
    check zipIt(arange(3), arange(3), x * y).toSeq() == @[0, 1, 4]

  test "mapIt and applyIt leave std/sequtils' own alone":
    # this file imports std/sequtils: an untyped first parameter made both
    # calls ambiguous for a seq and captured `applyIt` on one outright
    check @[1, 2, 3].mapIt(it * 2) == @[2, 4, 6]
    var q = @[1, 2, 3]
    q.applyIt(it + 1)
    check q == @[2, 3, 4]
    check arange(3).mapIt(it * 2).toSeq() == @[0, 2, 4]
    var b = arange(3)
    b.applyIt(it + 1)
    check b.toSeq() == @[1, 2, 3]
