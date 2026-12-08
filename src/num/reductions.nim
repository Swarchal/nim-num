## Folds: over the whole array, or along one axis.
##
## Every axis reduction is written with the `axisFold` template, so the
## traversal, the output shape and `keepDims` are each stated once and a new
## reduction is a line. The whole-array forms are separate rather than
## `axisFold` over a flattened copy — they need no allocation at all.
##
## An axis reduction **removes** that axis (`keepDims = true` leaves it at
## length 1), which is what makes `a - a.mean(axis = 1, keepDims = true)`
## broadcast back over the rows.
##
## Two rules hold across every fold here, and both are stated once rather
## than per-operation:
##
## - **A hole propagates.** NaN comes out of `min`, `max`, `ptp`, `sum` and
##   `mean` alike, and `argmin`/`argmax` return the first one's position.
##   The `nan`-prefixed forms further down are the ones that skip it.
## - **What must be non-empty is what the fold is over.** `min` of an empty
##   array raises because there is no answer; `min` of a (3, 0) *along axis
##   0* does not, because the result has no lanes that need one. The guards
##   are `checkNonEmpty` and `checkNonEmptyAxis`, and an axis form wants the
##   second.

import std/[math, algorithm]
import ./core
import ./shape
import ./creation
import ./ops   # isHole and the NaN-keeping comparisons: elementwise, so they
               # live with the other elementwise things and the folds borrow
               # them rather than restating the rule one layer down

template axisFold*(a: untyped, axisArg: int, keepDims: bool,
                   initVal, accExpr: untyped): untyped =
  ## Fold along one axis. `accExpr` sees the running accumulator as `acc` and
  ## the element as `it`; the result's element type is `initVal`'s.
  block:
    let src = a
    let ax = normAxis(axisArg, src.ndim)
    var redShape = src.shape
    redShape.delete(ax)
    let rstr = contiguousStrides(redShape)
    var res = full(redShape, initVal)
    for idx, elem in src.pairs:
      var o = 0
      for k in 0 ..< src.ndim:
        if k < ax: o += idx[k] * rstr[k]
        elif k > ax: o += idx[k] * rstr[k - 1]
      let acc {.inject.} = res.buf[o]
      let it {.inject.} = elem
      res.buf[o] = accExpr
    if keepDims:
      var keepShape = src.shape
      keepShape[ax] = 1
      res = res.reshape(keepShape)
    res

# ----------------------------------------------------------------- sums ----

proc sum*[T](a: NDArray[T]): T =
  result = T(0)
  for x in a: result = result + x

proc sum*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  axisFold(a, axis, keepDims, T(0), acc + it)

proc prod*[T](a: NDArray[T]): T =
  result = T(1)
  for x in a: result = result * x

proc prod*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  axisFold(a, axis, keepDims, T(1), acc * it)

# ------------------------------------------------------------ extremes ----

func checkNonEmpty[T](a: NDArray[T], op: string) =
  ## An empty fold has no answer for min/max — there is no identity to
  ## return — so it raises rather than inventing one.
  if a.size == 0:
    raise newException(ValueError, op & " of an empty array")

func checkNonEmptyAxis[T](a: NDArray[T], axis: int, op: string) =
  ## The guard an *axis* fold wants, which is not the same one. What has to
  ## be non-empty is the axis being folded over: every lane of the result
  ## needs a value, and a lane is one run along that axis. The array as a
  ## whole may still be empty — `min` of a (3, 0) along axis 0 is an empty
  ## array rather than an error, because there is no lane to answer for.
  ## Checking `a.size` instead made that case raise while `sum` of it did
  ## not, so the same call shape worked or failed depending on the fold.
  if a.shape[normAxis(axis, a.ndim)] == 0:
    raise newException(ValueError, op & " along an axis of length 0")

## **NaN propagates through the plain extremes**, as it does through `sum`
## and `mean`, and `nanMin`/`nanMax` below are the forms that skip it — the
## same split as `mean`/`nanMean`. It has to be said in the comparison
## rather than left to `<`: NaN compares false in *both* directions, so a
## plain `x < result` silently skips a hole that arrives late and silently
## keeps one that arrives first. `min` then answered 1.0 for
## `[1.0, NaN, 3.0]` and NaN for `[NaN, 1.0, 3.0]` — the same multiset, two
## answers, decided by where the hole sat. That is the bug `nanLast` fixes
## for sorting; this is the same bug in the folds.

proc min*[T](a: NDArray[T]): T =
  checkNonEmpty(a, "min")
  var first = true
  for x in a:
    if isHole(x): return x
    if first or x < result:
      result = x
      first = false

proc max*[T](a: NDArray[T]): T =
  checkNonEmpty(a, "max")
  var first = true
  for x in a:
    if isHole(x): return x
    if first or x > result:
      result = x
      first = false

proc min*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  checkNonEmptyAxis(a, axis, "min")
  axisFold(a, axis, keepDims, high(T), minKeepNaN(acc, it))

proc max*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  checkNonEmptyAxis(a, axis, "max")
  axisFold(a, axis, keepDims, low(T), maxKeepNaN(acc, it))

proc ptp*[T](a: NDArray[T]): T =
  ## Peak to peak: `max - min`, numpy's name for the range. NaN propagates,
  ## since both ends do.
  max(a) - min(a)

proc argmin*[T](a: NDArray[T]): int =
  ## Flat index of the smallest element, ties going to the first. A NaN has
  ## no position in the ordering, so — as numpy does — the first one wins
  ## outright rather than being skipped over.
  checkNonEmpty(a, "argmin")
  var best: T
  var i = 0
  for x in a:
    if isHole(x): return i
    if i == 0 or x < best:
      best = x
      result = i
    i.inc

proc argmax*[T](a: NDArray[T]): int =
  checkNonEmpty(a, "argmax")
  var best: T
  var i = 0
  for x in a:
    if isHole(x): return i
    if i == 0 or x > best:
      best = x
      result = i
    i.inc

proc argExtreme[T](a: NDArray[T], axis: int, keepDims: bool,
                   wantMax: bool, skipHoles = false): NDArray[int] =
  ## `argmin`/`argmax` along an axis. Not an `axisFold`: the accumulator is a
  ## pair (best value, its position) and only the position is returned.
  ## `holed` carries the third thing the accumulator needs — whether this
  ## lane has already met a NaN, which nothing later may displace.
  ##
  ## With `skipHoles` NaN is passed over instead, for `nanArgmin`/
  ## `nanArgmax`, and a lane that never saw a value raises: the answer is an
  ## index, so there is no NaN to give it the way `nanMin` does.
  checkNonEmptyAxis(a, axis, "arg reduction")
  let ax = normAxis(axis, a.ndim)
  var redShape = a.shape
  redShape.delete(ax)
  let rstr = contiguousStrides(redShape)
  var best = newSeq[T](prod(redShape))
  var seen = newSeq[bool](prod(redShape))
  var holed = newSeq[bool](prod(redShape))
  result = newNDArray[int](redShape)
  for idx, elem in a.pairs:
    var o = 0
    for k in 0 ..< a.ndim:
      if k < ax: o += idx[k] * rstr[k]
      elif k > ax: o += idx[k] * rstr[k - 1]
    if holed[o]: continue
    if skipHoles and isHole(elem): continue
    if isHole(elem):
      holed[o] = true
      result.buf[o] = idx[ax]
    elif not seen[o] or (if wantMax: elem > best[o] else: elem < best[o]):
      seen[o] = true
      best[o] = elem
      result.buf[o] = idx[ax]
  if skipHoles:
    for lane in 0 ..< seen.len:
      if not seen[lane]:
        raise newException(ValueError,
          "nan arg reduction along axis " & $axis &
          " meets a slice with no non-NaN values")
  if keepDims:
    var keepShape = a.shape
    keepShape[ax] = 1
    result = result.reshape(keepShape)

proc argmin*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[int] =
  argExtreme(a, axis, keepDims, false)
proc argmax*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[int] =
  argExtreme(a, axis, keepDims, true)

# ------------------------------------------------------------- moments ----

proc mean*[T](a: NDArray[T]): float =
  ## Always a float, whatever the element type — the same rule racoon's
  ## `mean` follows, and for the same reason: it is a fold of `/`.
  checkNonEmpty(a, "mean")
  var s = 0.0
  for x in a: s += float(x)
  s / float(a.size)

proc mean*[T](a: NDArray[T], axis: int, keepDims = false): NDArray[float] =
  ## The guard is on the axis, not on the array: reducing a (3, 0) along
  ## axis 0 has no lane to answer for and gives an empty array, where along
  ## axis 1 there are lanes and nothing in them, which raises. `variance`
  ## and `std` inherit both readings through this call.
  checkNonEmptyAxis(a, axis, "mean")
  let n = float(a.shape[normAxis(axis, a.ndim)])
  let totals = axisFold(a, axis, keepDims, 0.0, acc + float(it))
  for i in 0 ..< totals.buf[].len: totals.buf[i] = totals.buf[i] / n
  totals

proc variance*[T](a: NDArray[T], ddof: Natural = 0): float =
  ## Population variance by default; `ddof = 1` for the sample one. Two
  ## passes rather than the sum-of-squares shortcut, which loses most of its
  ## precision when the mean is large relative to the spread.
  ##
  ## `ddof` is a `Natural`, not an `int`, and that is what makes a bare
  ## second argument an axis, as in numpy: `variance(a, 1)` matches the axis
  ## form's `int` exactly and this one only through a subrange conversion,
  ## so Nim picks the axis form instead of calling the pair ambiguous. The
  ## same holds for `std`, `nanVariance` and `nanStd`.
  if a.size <= ddof:
    raise newException(ValueError, "variance needs more than " & $ddof & " elements")
  let m = mean(a)
  var s = 0.0
  for x in a:
    let d = float(x) - m
    s += d * d
  s / float(a.size - ddof)

proc std*[T](a: NDArray[T], ddof: Natural = 0): float =
  sqrt(variance(a, ddof = ddof))

proc variance*[T](a: NDArray[T], axis: int, ddof = 0, keepDims = false): NDArray[float] =
  let n = a.shape[normAxis(axis, a.ndim)]
  if n <= ddof:
    raise newException(ValueError, "variance needs more than " & $ddof & " elements")
  let m = mean(a, axis, keepDims = true)
  let mb = m.broadcastTo(a.shape)
  var sq = newNDArray[float](a.shape)
  var i = 0
  for oa, ob in offsets2(a, mb):
    let d = float(a.buf[oa]) - mb.buf[ob]
    sq.buf[i] = d * d
    i.inc
  result = sum(sq, axis, keepDims)
  for j in 0 ..< result.buf[].len:
    result.buf[j] = result.buf[j] / float(n - ddof)

proc std*[T](a: NDArray[T], axis: int, ddof = 0, keepDims = false): NDArray[float] =
  result = variance(a, axis, ddof, keepDims)
  for i in 0 ..< result.buf[].len: result.buf[i] = sqrt(result.buf[i])

# --------------------------------------------------------- NaN-aware ----

## An `NDArray` has no validity mask — holes belong to racoon's frame, and
## the bridge maps NA to NaN on the way over. These are what makes that
## survivable: the same folds with NaN skipped rather than propagated.
##
## Where there is nothing left to fold, the two forms differ deliberately.
## The whole-array form raises, like `mean` of an empty array does — there
## is no answer and a caller asking for one has a bug. The axis form returns
## NaN for that slice, because raising would throw away the answers for
## every other slice on account of one, and NaN is a float the result can
## hold. numpy does the same.
##
## Nim reads `nansum` and `nanSum` as one identifier, so numpy's spelling
## works unchanged. `nanVariance` follows `variance` in being spelled out.

proc nanCount*[T: SomeFloat](a: NDArray[T]): int =
  ## How many elements are not NaN — how much of a result is real.
  for x in a:
    if not isHole(x): result.inc

proc nanCount*[T: SomeFloat](a: NDArray[T], axis: int, keepDims = false): NDArray[int] =
  axisFold(a, axis, keepDims, 0, (if isHole(it): acc else: acc + 1))

proc nanSum*[T: SomeFloat](a: NDArray[T]): T =
  ## Sum of the non-NaN elements. All-NaN gives 0, the identity — as with
  ## `sum` of an empty array, and as numpy gives.
  result = T(0)
  for x in a:
    if not isHole(x): result = result + x

proc nanSum*[T: SomeFloat](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  axisFold(a, axis, keepDims, T(0), (if isHole(it): acc else: acc + it))

func checkAnyValid(n: int, op: string) =
  if n == 0:
    raise newException(ValueError, op & " of an array with no non-NaN values")

proc nanMin*[T: SomeFloat](a: NDArray[T]): T =
  checkAnyValid(a.nanCount, "nanMin")
  var first = true
  for x in a:
    if not isHole(x) and (first or x < result):
      result = x
      first = false

proc nanMax*[T: SomeFloat](a: NDArray[T]): T =
  checkAnyValid(a.nanCount, "nanMax")
  var first = true
  for x in a:
    if not isHole(x) and (first or x > result):
      result = x
      first = false

proc nanExtreme[T: SomeFloat](a: NDArray[T], axis: int, keepDims: bool,
                              wantMax: bool): NDArray[T] =
  ## The counts decide which slices are empty rather than a sentinel in the
  ## accumulator: an array whose values really are all `Inf` would be
  ## indistinguishable from an all-NaN slice otherwise.
  result =
    if wantMax: axisFold(a, axis, keepDims, T(NegInf),
                         (if isHole(it): acc else: system.max(acc, it)))
    else: axisFold(a, axis, keepDims, T(Inf),
                   (if isHole(it): acc else: system.min(acc, it)))
  let counts = nanCount(a, axis, keepDims)
  for i in 0 ..< result.buf[].len:
    if counts.buf[i] == 0: result.buf[i] = T(NaN)

proc nanMin*[T: SomeFloat](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  nanExtreme(a, axis, keepDims, false)

proc nanMax*[T: SomeFloat](a: NDArray[T], axis: int, keepDims = false): NDArray[T] =
  nanExtreme(a, axis, keepDims, true)

proc nanArgExtreme[T: SomeFloat](a: NDArray[T], wantMax: bool,
                                 op: string): int =
  ## Flat index of the smallest or largest non-NaN element, ties going to
  ## the first.
  checkAnyValid(a.nanCount, op)
  var best: T
  var first = true
  var i = 0
  for x in a:
    if not isHole(x) and
        (first or (if wantMax: x > best else: x < best)):
      best = x
      result = i
      first = false
    i.inc

proc nanArgmin*[T: SomeFloat](a: NDArray[T]): int =
  ## `argmin` with NaN skipped. Raises when every element is NaN.
  nanArgExtreme(a, false, "nanArgmin")

proc nanArgmax*[T: SomeFloat](a: NDArray[T]): int =
  ## `argmax` with NaN skipped. Raises when every element is NaN.
  nanArgExtreme(a, true, "nanArgmax")

proc nanArgmin*[T: SomeFloat](a: NDArray[T], axis: int,
                              keepDims = false): NDArray[int] =
  ## Along an axis this raises when any slice is all NaN, as numpy does,
  ## unlike `nanMin`, which gives that slice NaN: an index has no NaN.
  argExtreme(a, axis, keepDims, false, skipHoles = true)

proc nanArgmax*[T: SomeFloat](a: NDArray[T], axis: int,
                              keepDims = false): NDArray[int] =
  argExtreme(a, axis, keepDims, true, skipHoles = true)

proc nanMean*[T: SomeFloat](a: NDArray[T]): float =
  let n = a.nanCount
  checkAnyValid(n, "nanMean")
  var s = 0.0
  for x in a:
    if not isHole(x): s += float(x)
  s / float(n)

proc nanMean*[T: SomeFloat](a: NDArray[T], axis: int, keepDims = false): NDArray[float] =
  let totals = axisFold(a, axis, keepDims, 0.0,
                        (if isHole(it): acc else: acc + float(it)))
  let counts = nanCount(a, axis, keepDims)
  result = totals
  for i in 0 ..< result.buf[].len:
    result.buf[i] =
      if counts.buf[i] == 0: NaN else: result.buf[i] / float(counts.buf[i])

proc nanVariance*[T: SomeFloat](a: NDArray[T], ddof: Natural = 0): float =
  ## Two passes over the non-NaN elements, as `variance` is over all of them.
  let n = a.nanCount
  if n <= ddof:
    raise newException(ValueError,
      "nanVariance needs more than " & $ddof & " non-NaN elements")
  let m = nanMean(a)
  var s = 0.0
  for x in a:
    if not isHole(x):
      let d = float(x) - m
      s += d * d
  s / float(n - ddof)

proc nanStd*[T: SomeFloat](a: NDArray[T], ddof: Natural = 0): float =
  sqrt(nanVariance(a, ddof = ddof))

proc nanVariance*[T: SomeFloat](a: NDArray[T], axis: int, ddof = 0,
                                keepDims = false): NDArray[float] =
  ## A slice with no more than `ddof` real values gives NaN rather than
  ## raising, for the reason at the top of this section.
  let m = nanMean(a, axis, keepDims = true)
  let mb = m.broadcastTo(a.shape)
  var sq = newNDArray[float](a.shape)
  var i = 0
  for oa, ob in offsets2(a, mb):
    let x = a.buf[oa]
    sq.buf[i] = if isHole(x): NaN else: (float(x) - mb.buf[ob]) * (float(x) - mb.buf[ob])
    i.inc
  result = nanSum(sq, axis, keepDims)
  let counts = nanCount(a, axis, keepDims)
  for j in 0 ..< result.buf[].len:
    let n = counts.buf[j]
    result.buf[j] = if n <= ddof: NaN else: result.buf[j] / float(n - ddof)

proc nanStd*[T: SomeFloat](a: NDArray[T], axis: int, ddof = 0,
                           keepDims = false): NDArray[float] =
  ## A bare second argument is the axis, as for `std`; `ddof` must be named.
  result = nanVariance(a, axis, ddof, keepDims)
  for i in 0 ..< result.buf[].len: result.buf[i] = sqrt(result.buf[i])

# ------------------------------------------------------------ booleans ----

proc all*(a: NDArray[bool]): bool =
  for x in a:
    if not x: return false
  true

proc any*(a: NDArray[bool]): bool =
  for x in a:
    if x: return true
  false

proc all*(a: NDArray[bool], axis: int, keepDims = false): NDArray[bool] =
  axisFold(a, axis, keepDims, true, acc and it)

proc any*(a: NDArray[bool], axis: int, keepDims = false): NDArray[bool] =
  axisFold(a, axis, keepDims, false, acc or it)

proc countNonZero*(a: NDArray[bool]): int =
  for x in a:
    if x: result.inc

proc countNonZero*[T](a: NDArray[T]): int =
  for x in a:
    if x != T(0): result.inc

proc sum*(a: NDArray[bool]): int =
  ## Summing a mask counts its `true`s — `bool` has no `+`, and counting is
  ## the only thing the fold could mean. Same answer as `countNonZero`,
  ## under the name a numpy reader reaches for first.
  for x in a:
    if x: result.inc

proc sum*(a: NDArray[bool], axis: int, keepDims = false): NDArray[int] =
  ## Counting `true`s, which is what summing a mask means.
  axisFold(a, axis, keepDims, 0, acc + (if it: 1 else: 0))

# ----------------------------------------------------------- scans --------

proc cumsum*[T](a: NDArray[T]): NDArray[T] =
  ## Running total over the flattened array, as numpy's axis-less form does.
  result = newNDArray[T](a.size)
  var acc = T(0)
  var i = 0
  for x in a:
    acc = acc + x
    result.buf[i] = acc
    i.inc

proc cumprod*[T](a: NDArray[T]): NDArray[T] =
  result = newNDArray[T](a.size)
  var acc = T(1)
  var i = 0
  for x in a:
    acc = acc * x
    result.buf[i] = acc
    i.inc

proc cumsum*[T](a: NDArray[T], axis: int): NDArray[T] =
  ## Running total along one axis; the shape is unchanged.
  let ax = normAxis(axis, a.ndim)
  result = a.copy()
  var idx = newSeq[int](a.ndim)
  for off in result.offsets:
    if idx[ax] > 0:
      result.buf[off] = result.buf[off - result.strides[ax]] + result.buf[off]
    for k in countdown(a.ndim - 1, 0):
      idx[k] += 1
      if idx[k] < a.shape[k]: break
      idx[k] = 0

proc diff*[T](a: NDArray[T]): NDArray[T] =
  ## First differences of a 1-d array; one element shorter, like numpy.
  if a.ndim != 1:
    raise newException(ValueError, "diff takes a 1-d array")
  let n = max(0, a.size - 1)
  result = newNDArray[T](n)
  let xs = a.toSeq()
  for i in 0 ..< n: result.buf[i] = xs[i + 1] - xs[i]
