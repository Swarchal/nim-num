## Elementwise operations — numpy's ufuncs.
##
## Everything here is built from two templates, `mapIt` (one array) and
## `zipIt` (two, broadcast against each other), so broadcasting, the result
## element type, and the traversal are each stated once. An operator is then
## a one-liner, and adding one costs a line rather than a loop.
##
## Element-wise equality is `eq`/`neq`, **not** `==`/`!=`: `==` already means
## whole-array equality and returns a `bool`, and Nim cannot overload on the
## return type. This matches racoon's `Column`, deliberately.

import std/math
import ./core
import ./shape
import ./creation

# ------------------------------------------------------------ the two -----

template mapIt*[T](a: NDArray[T], op: untyped): untyped =
  ## `a` with `op` applied to each element, which `op` sees as `it`. The
  ## result's element type is whatever `op` returns, so
  ## `x.mapIt(it > 0)` gives an `NDArray[bool]` with no extra machinery.
  ##
  ## `a` is typed for the reason `[]=`'s first parameter is: `std/sequtils`
  ## exports a `mapIt` too, and an untyped parameter made every call to
  ## either one ambiguous in a module that imported both.
  block:
    let src = a
    type R = typeof((
      block:
        var it {.inject.}: typeof(src.buf[0])
        op))
    var res = newNDArray[R](src.shape)
    var i = 0
    for elem in src:
      let it {.inject.} = elem
      res.buf[i] = op
      i.inc
    res

template zipIt*(a, b: untyped, op: untyped): untyped =
  ## `op` over two arrays broadcast to their common shape, seeing the
  ## operands as `x` and `y`.
  block:
    let (xs, ys) = broadcast2(a, b)
    type R = typeof((
      block:
        var x {.inject.}: typeof(xs.buf[0])
        var y {.inject.}: typeof(ys.buf[0])
        op))
    var res = newNDArray[R](xs.shape)
    var i = 0
    for oa, ob in offsets2(xs, ys):
      let x {.inject.} = xs.buf[oa]
      let y {.inject.} = ys.buf[ob]
      res.buf[i] = op
      i.inc
    res

template applyIt*[T](a: var NDArray[T], op: untyped) =
  ## In-place `mapIt`: writes through the view, so `a` may be a slice of a
  ## larger array and only that window changes. Typed for the same reason
  ## as `mapIt` — untyped, it captured `applyIt` on a `seq` as well.
  for off in a.offsets:
    let it {.inject.} = a.buf[off]
    a.buf[off] = op

proc map*[T, U](a: NDArray[T], f: proc(x: T): U): NDArray[U] =
  ## `f` applied to each element: `mapIt` for when the operation is already
  ## a proc — passed in as a value, or built elsewhere from a scalar one. A
  ## type error then points at the call, not into a template expansion.
  ## `f` is a closure, so it may capture; a plain proc converts to one.
  ## Slower than `mapIt` by an indirect call per element.
  mapIt(a, f(it))

# --------------------------------------------------------- arithmetic -----

proc scalarArray*[T](s: T): NDArray[T] =
  ## A 0-d array holding `s`. Scalar operands go through this rather than
  ## through their own loop: a 0-d array broadcasts to any shape with strides
  ## of 0, so `a + 1` and `a + b` are the same code path.
  initNDArray[T](@[], @[s])

template binOp(name, body: untyped) =
  proc name*[T](a, b: NDArray[T]): NDArray[T] = zipIt(a, b, body)
  proc name*[T](a: NDArray[T], s: T): NDArray[T] = name(a, scalarArray(s))
  proc name*[T](s: T, a: NDArray[T]): NDArray[T] = name(scalarArray(s), a)

binOp(`+`, x + y)
binOp(`-`, x - y)
binOp(`*`, x * y)

proc `-`*[T](a: NDArray[T]): NDArray[T] = mapIt(a, -it)

proc `/`*[T: SomeFloat](a, b: NDArray[T]): NDArray[T] = zipIt(a, b, x / y)
proc `/`*[T: SomeFloat](a: NDArray[T], s: T): NDArray[T] = a / scalarArray(s)
proc `/`*[T: SomeFloat](s: T, a: NDArray[T]): NDArray[T] = scalarArray(s) / a

proc `/`*[T: SomeInteger](a, b: NDArray[T]): NDArray[float] =
  zipIt(a, b, float(x) / float(y))
proc `/`*[T: SomeInteger](a: NDArray[T], s: T): NDArray[float] = a / scalarArray(s)
proc `/`*[T: SomeInteger](s: T, a: NDArray[T]): NDArray[float] = scalarArray(s) / a
  ## Integer division gives floats, as numpy's `/` does; `div` is the
  ## truncating one. This is the same rule racoon's `/` follows.

proc `div`*(a, b: NDArray[int]): NDArray[int] = zipIt(a, b, x div y)
proc `div`*(a: NDArray[int], s: int): NDArray[int] = a div scalarArray(s)
proc `div`*(s: int, a: NDArray[int]): NDArray[int] = scalarArray(s) div a
proc `mod`*(a, b: NDArray[int]): NDArray[int] = zipIt(a, b, x mod y)
proc `mod`*(a: NDArray[int], s: int): NDArray[int] = a mod scalarArray(s)
proc `mod`*(s: int, a: NDArray[int]): NDArray[int] = scalarArray(s) mod a

template inplaceZip(dst, src, op: untyped) =
  ## The body every compound assignment shares: broadcast the right-hand
  ## side to the destination, walk the two in lockstep, write through the
  ## view. `op` sees the operands as `x` and `y`, as `zipIt` does.
  ##
  ## The destination is not broadcast — it is where the answer goes, and
  ## stretching it would make one cell the target of many writes. So the
  ## right-hand side must fit `dst` as it stands: `a += rowVector` is fine,
  ## `rowVector += a` is not.
  block:
    # `a += a[0..2]` reads cells the loop has already written, so a source
    # sharing the destination's buffer is materialised first — the same
    # guarantee `setSelect` makes.
    let source = if src.buf == dst.buf: src.copy() else: src
    let rhs = source.broadcastTo(dst.shape)
    for oa, ob in offsets2(dst, rhs):
      let x {.inject.} = dst.buf[oa]
      let y {.inject.} = rhs.buf[ob]
      dst.buf[oa] = op

proc `+=`*[T](a: var NDArray[T], b: NDArray[T]) = inplaceZip(a, b, x + y)
proc `+=`*[T](a: var NDArray[T], s: T) = applyIt(a, it + s)
proc `-=`*[T](a: var NDArray[T], b: NDArray[T]) = inplaceZip(a, b, x - y)
proc `-=`*[T](a: var NDArray[T], s: T) = applyIt(a, it - s)
proc `*=`*[T](a: var NDArray[T], b: NDArray[T]) = inplaceZip(a, b, x * y)
proc `*=`*[T](a: var NDArray[T], s: T) = applyIt(a, it * s)
proc `/=`*[T: SomeFloat](a: var NDArray[T], b: NDArray[T]) = inplaceZip(a, b, x / y)
proc `/=`*[T: SomeFloat](a: var NDArray[T], s: T) = applyIt(a, it / s)
  ## The four compound assignments, each in both forms. `/=` is float-only,
  ## as `/` is: integer division that rounds is `div`, and it would have to
  ## round to write back into an int array.

# -------------------------------------------------------- comparisons -----

template cmpOp(name, body: untyped) =
  proc name*[T](a, b: NDArray[T]): NDArray[bool] = zipIt(a, b, body)
  proc name*[T](a: NDArray[T], s: T): NDArray[bool] = name(a, scalarArray(s))
  proc name*[T](s: T, a: NDArray[T]): NDArray[bool] = name(scalarArray(s), a)

cmpOp(`<`, x < y)
cmpOp(`<=`, x <= y)
# `>` and `>=` are `system` templates that swap the operands onto `<` and
# `<=`, so `a > 6` is `6 < a` — the same comparison, NaN included. Defining
# them here as well is what Nim's InvalidCmpOp warning is about.
cmpOp(eq, x == y)
cmpOp(neq, x != y)

proc `and`*(a, b: NDArray[bool]): NDArray[bool] = zipIt(a, b, x and y)
proc `or`*(a, b: NDArray[bool]): NDArray[bool] = zipIt(a, b, x or y)
proc `xor`*(a, b: NDArray[bool]): NDArray[bool] = zipIt(a, b, x xor y)
proc `not`*(a: NDArray[bool]): NDArray[bool] = mapIt(a, not it)

# --------------------------------------------------------------- math -----

## Each float-only operation here has an integer form returning
## `NDArray[float]`, as numpy's ufuncs do, so code generic over the element
## type needs no `astype(float)` — which would copy the array — before
## calling one. A float array keeps its own precision (`float32` stays
## `float32`); an integer one has none to keep, so it becomes `float`.

func log1p*[T: SomeFloat](x: T): T =
  ## `ln(1 + x)`, accurate when `x` is small. Written as `ln(1 + x)` it is
  ## not: `1 + 1e-10` has already rounded away most of `x` before `ln` sees
  ## it. Goldberg's trick divides that rounding back out — `u - 1` is
  ## exactly the part of `x` that survived the sum, so `x / (u - 1)`
  ## corrects for the rest. `std/math` has no `log1p`.
  let u = T(1) + x
  if u == T(1): x
  elif u == Inf: u # the general form would be Inf / Inf
  else: ln(u) * x / (u - T(1))

func expm1*[T: SomeFloat](x: T): T =
  ## `exp(x) - 1`, accurate when `x` is small, by Kahan's trick — the same
  ## correction as `log1p`'s, run the other way.
  let u = exp(x)
  if u == T(1): x
  elif u - T(1) == T(-1): T(-1)
  elif u == Inf: u
  else: (u - T(1)) * x / ln(u)

template mathFn(name: untyped) =
  # `name` is unqualified, not `math.name`, so that `log1p` and `expm1`
  # above are reachable too. The array overloads cannot capture the call:
  # `it` is a scalar.
  proc name*[T: SomeFloat](a: NDArray[T]): NDArray[T] = mapIt(a, name(it))
  proc name*[T: SomeInteger](a: NDArray[T]): NDArray[float] =
    mapIt(a, name(float(it)))

mathFn(sqrt)
mathFn(exp)
mathFn(ln)
mathFn(log1p)
mathFn(expm1)
mathFn(log10)
mathFn(log2)
mathFn(sin)
mathFn(cos)
mathFn(tan)
mathFn(arcsin)
mathFn(arccos)
mathFn(arctan)
mathFn(sinh)
mathFn(cosh)
mathFn(tanh)
mathFn(floor)
mathFn(ceil)
mathFn(round)
mathFn(trunc)
mathFn(degToRad)
mathFn(radToDeg)
mathFn(erf)
mathFn(erfc)
mathFn(gamma)
mathFn(lgamma)

proc abs*[T](a: NDArray[T]): NDArray[T] = mapIt(a, abs(it))
proc square*[T](a: NDArray[T]): NDArray[T] = mapIt(a, it * it)
proc reciprocal*[T: SomeFloat](a: NDArray[T]): NDArray[T] = mapIt(a, T(1) / it)
proc reciprocal*[T: SomeInteger](a: NDArray[T]): NDArray[float] =
  ## numpy's integer `reciprocal` truncates, so `1 / 2` is 0; this one is
  ## the real reciprocal, as `/` on integers is real division.
  mapIt(a, 1.0 / float(it))

proc pow*[T: SomeFloat](a: NDArray[T], p: T): NDArray[T] = mapIt(a, math.pow(it, p))
proc pow*[T: SomeFloat](a, b: NDArray[T]): NDArray[T] = zipIt(a, b, math.pow(x, y))
proc `^`*[T: SomeFloat](a: NDArray[T], p: T): NDArray[T] = pow(a, p)
proc pow*[T: SomeInteger](a: NDArray[T], p: float): NDArray[float] =
  ## Always `float`, even for an integer power: `math.pow` is a float
  ## function, and a negative or fractional `p` has no integer answer.
  mapIt(a, math.pow(float(it), p))
proc pow*[T: SomeInteger](a, b: NDArray[T]): NDArray[float] =
  zipIt(a, b, math.pow(float(x), float(y)))
proc `^`*[T: SomeInteger](a: NDArray[T], p: float): NDArray[float] = pow(a, p)

func isHole*[T](x: T): bool {.inline.} =
  ## True only for NaN — **the single elementwise statement of what a hole
  ## is**, so no operation, fold, sort or bin restates `x != x` and none of
  ## them can disagree about it. `isNaN` below is the whole-array reading of
  ## the same question. Non-float element types never reach the branch:
  ## `when` compiles it away, so an int array pays nothing for the check.
  when T is SomeFloat: x != x
  else: false

func minKeepNaN*[T](x, y: T): T {.inline.} =
  ## `min`, with a hole winning. Nim's `min` is written over `<`, which is
  ## false in both directions for NaN, so it silently returns whichever
  ## operand it happened to test first — the same bug the folds had. This
  ## is what `minimum` and `min(axis)` both compare with.
  when T is SomeFloat:
    if isHole(x) or isHole(y): T(NaN) else: system.min(x, y)
  else:
    system.min(x, y)

func maxKeepNaN*[T](x, y: T): T {.inline.} =
  when T is SomeFloat:
    if isHole(x) or isHole(y): T(NaN) else: system.max(x, y)
  else:
    system.max(x, y)

proc isNaN*[T: SomeFloat](a: NDArray[T]): NDArray[bool] = mapIt(a, isHole(it))
proc isFinite*[T: SomeFloat](a: NDArray[T]): NDArray[bool] =
  mapIt(a, not isHole(it) and it != Inf and it != -Inf)

proc allclose*[T: SomeFloat](a, b: NDArray[T], rtol = 1e-5, atol = 1e-8): bool =
  ## Elementwise closeness with numpy's tolerance rule
  ## (`|a-b| <= atol + rtol*|b|`), for the comparisons exact equality is the
  ## wrong test for. NaN is never close to anything, and an infinity is
  ## close only to itself: the tolerance rule cannot say so on its own,
  ## since with an infinite operand both sides are `Inf` and `Inf > Inf` is
  ## false, which made `Inf` close to every value.
  let (xs, ys) = broadcast2(a, b)
  for oa, ob in offsets2(xs, ys):
    let u = xs.buf[oa]
    let v = ys.buf[ob]
    if isHole(u) or isHole(v): return false
    if u == v: continue
    if abs(u) == Inf or abs(v) == Inf: return false
    if abs(u - v) > atol + rtol * abs(v): return false
  true

proc sign*[T](a: NDArray[T]): NDArray[T] =
  ## A hole has no sign, so NaN stays NaN — it compares false both ways and
  ## would otherwise fall through to 0.
  mapIt(a, (if isHole(it): it elif it > T(0): T(1) elif it < T(0): T(-1)
            else: T(0)))

## `maximum`/`minimum` are the *elementwise* pair, as in numpy; `max`/`min`
## in `reductions` are the folds. Both orders of the scalar form are here,
## as they are for every operator above — `maximum(0.0, a)` is how a floor
## reads when the bound is the thing being talked about. All four propagate
## NaN, agreeing with the folds and with numpy's ufuncs.

proc maximum*[T](a, b: NDArray[T]): NDArray[T] = zipIt(a, b, maxKeepNaN(x, y))
proc maximum*[T](a: NDArray[T], s: T): NDArray[T] = maximum(a, scalarArray(s))
proc maximum*[T](s: T, a: NDArray[T]): NDArray[T] = maximum(scalarArray(s), a)
proc minimum*[T](a, b: NDArray[T]): NDArray[T] = zipIt(a, b, minKeepNaN(x, y))
proc minimum*[T](a: NDArray[T], s: T): NDArray[T] = minimum(a, scalarArray(s))
proc minimum*[T](s: T, a: NDArray[T]): NDArray[T] = minimum(scalarArray(s), a)

proc clip*[T](a: NDArray[T], lo, hi: T): NDArray[T] =
  ## Every element brought inside `lo .. hi`. An inverted bound is a caller's
  ## mistake, not a request: `clip(a, 3, 1)` used to give whichever end each
  ## element was compared against first, which is neither bound and no
  ## intelligible answer.
  if lo > hi:
    raise newException(ValueError,
      "clip: lo (" & $lo & ") is above hi (" & $hi & ")")
  mapIt(a, (if it < lo: lo elif it > hi: hi else: it))

# ------------------------------------------------------------ selection ----

proc where*[T](cond: NDArray[bool], a, b: NDArray[T]): NDArray[T] =
  ## Elementwise choice, all three operands broadcast together. The condition
  ## is copied contiguous first: `offsets2` walks two arrays and a third
  ## odometer here would be a second statement of the same traversal.
  let shape = broadcastShapes(broadcastShapes(cond.shape, a.shape), b.shape)
  let c = cond.broadcastTo(shape).copy()
  let x = a.broadcastTo(shape)
  let y = b.broadcastTo(shape)
  result = newNDArray[T](shape)
  var i = 0
  for ox, oy in offsets2(x, y):
    result.buf[i] = (if c.buf[i]: x.buf[ox] else: y.buf[oy])
    i.inc

proc where*[T](cond: NDArray[bool], a: NDArray[T], s: T): NDArray[T] =
  where(cond, a, full(a.shape, s))
proc where*[T](cond: NDArray[bool], s: T, b: NDArray[T]): NDArray[T] =
  where(cond, full(b.shape, s), b)
