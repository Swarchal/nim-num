## Linear algebra, in plain Nim — no BLAS, no dependencies.
##
## `*` is elementwise (numpy's rule), so matrix multiplication is `matmul`,
## with `dot` covering numpy's four shape cases. Everything here works on
## `float` arrays; integer matrices go through `astype(float)` first, which
## is also where an ill-conditioned solve would want to be anyway.

import std/[algorithm, math, fenv]
import ./core
import ./shape
import ./creation
import ./slicing
import ./index
import ./ops

proc dot*[T](a, b: NDArray[T]): T =
  ## Inner product of two 1-d arrays of the same length.
  if a.ndim != 1 or b.ndim != 1:
    raise newException(ValueError, "dot(1-d, 1-d) expects two vectors")
  if a.size != b.size:
    raise newException(ValueError,
      "dot: lengths " & $a.size & " and " & $b.size & " differ")
  result = T(0)
  for oa, ob in offsets2(a, b):
    result = result + a.buf[oa] * b.buf[ob]

proc matmul*[T](a, b: NDArray[T]): NDArray[T] =
  ## Matrix product. 2-d x 2-d, 2-d x 1-d and 1-d x 2-d all work; the 1-d
  ## operand is treated as a row or column as position demands and the added
  ## axis is dropped again, exactly as numpy does.
  if a.ndim notin 1..2 or b.ndim notin 1..2:
    raise newException(ValueError, "matmul takes 1-d or 2-d arrays")
  if a.ndim == 1 and b.ndim == 1:
    return initNDArray[T](@[], @[dot(a, b)])
  let am = if a.ndim == 1: a.reshape(1, a.size) else: a
  let bm = if b.ndim == 1: b.reshape(b.size, 1) else: b
  if am.shape[1] != bm.shape[0]:
    raise newException(ValueError,
      "matmul: shapes " & $a.shape & " and " & $b.shape & " do not line up")
  let n = am.shape[0]
  let k = am.shape[1]
  let m = bm.shape[1]
  var res = newNDArray[T](n, m)
  # read both operands into contiguous buffers first: the inner loop then
  # walks memory in order instead of chasing strides
  let ac = am.copy()
  let bc = bm.copy()
  for i in 0 ..< n:
    for p in 0 ..< k:
      # no skipping a zero `av`: 0 * NaN and 0 * Inf are NaN, and skipping
      # dropped them, so the answer depended on where `a`'s zeros were
      let av = ac.buf[i * k + p]
      let brow = p * m
      let crow = i * m
      for j in 0 ..< m:
        res.buf[crow + j] = res.buf[crow + j] + av * bc.buf[brow + j]
  if a.ndim == 1 and b.ndim == 2: res.reshape(m)
  elif a.ndim == 2 and b.ndim == 1: res.reshape(n)
  else: res

proc outer*[T](a, b: NDArray[T]): NDArray[T] =
  ## Outer product of two vectors: `a` as a column times `b` as a row.
  matmul(a.reshape(a.size, 1), b.reshape(1, b.size))

type ConvolveMode* {.pure.} = enum
  ## How much of a 1-d convolution or correlation to keep, as numpy's `mode`:
  ## `full` is every position where the two overlap at all (`n + m - 1`),
  ## `same` the central `max(n, m)` of those, and `valid` only the positions
  ## where they overlap completely (`max(n, m) - min(n, m) + 1`).
  ##
  ## `same` and `valid` can be written bare, but `full` must be written
  ## `ConvolveMode.full`: a bare `full` is the array-creation proc.
  full
  same
  valid

func checkConvolvable[T](a, v: NDArray[T], who: string) =
  if a.ndim != 1 or v.ndim != 1:
    raise newException(ValueError, who & " takes two 1-d arrays")
  if a.size == 0 or v.size == 0:
    raise newException(ValueError, who & " of an empty array")

func convolveSeqs[T](a, v: seq[T], mode: ConvolveMode): seq[T] =
  ## The direct O(n·m) convolution, cut down to `mode`. Convolution is
  ## symmetric, so the longer input is made `longer` and the window is
  ## measured from the shorter one, which is how numpy places `same`.
  let longer = if a.len >= v.len: a else: v
  let shorter = if a.len >= v.len: v else: a
  var fullResult = newSeq[T](longer.len + shorter.len - 1)
  for i in 0 ..< longer.len:
    for j in 0 ..< shorter.len:
      fullResult[i + j] = fullResult[i + j] + longer[i] * shorter[j]
  let (start, length) =
    case mode
    of ConvolveMode.full: (0, fullResult.len)
    of ConvolveMode.same: ((shorter.len - 1) div 2, longer.len)
    of ConvolveMode.valid: (shorter.len - 1, longer.len - shorter.len + 1)
  fullResult[start ..< start + length]

proc convolve*[T](a, v: NDArray[T], mode = ConvolveMode.full): NDArray[T] =
  ## Discrete linear convolution of two 1-d arrays, numpy's `convolve`:
  ## `result[k] = sum(a[i] * v[k - i])` over the `i` where both exist.
  ## The order of the inputs does not matter.
  checkConvolvable(a, v, "convolve")
  let values = convolveSeqs(a.toSeq(), v.toSeq(), mode)
  initNDArray[T](@[values.len], values)

proc correlate*[T](a, v: NDArray[T], mode = ConvolveMode.valid): NDArray[T] =
  ## Cross-correlation of two 1-d arrays, numpy's `correlate`:
  ## `result[k] = sum(a[i + k] * v[i])`, which is `convolve` with `v`
  ## reversed. Unlike `convolve` the order matters: when `v` is the longer
  ## one, numpy correlates the other way round and reverses the result, so
  ## swapping the arguments reverses the answer, and so does this.
  checkConvolvable(a, v, "correlate")
  var values: seq[T]
  if v.size > a.size:
    var aReversed = a.toSeq()
    aReversed.reverse()
    values = convolveSeqs(v.toSeq(), aReversed, mode)
    values.reverse()
  else:
    var vReversed = v.toSeq()
    vReversed.reverse()
    values = convolveSeqs(a.toSeq(), vReversed, mode)
  initNDArray[T](@[values.len], values)

proc trace*[T](a: NDArray[T]): T =
  if a.ndim != 2: raise newException(ValueError, "trace takes a 2-d array")
  result = T(0)
  for i in 0 ..< min(a.shape[0], a.shape[1]): result = result + a[i, i]

proc diag*[T](a: NDArray[T]): NDArray[T] =
  ## Both of numpy's meanings, chosen by rank: the diagonal of a matrix as a
  ## vector, or a vector as the diagonal of a new matrix.
  if a.ndim == 2:
    let n = min(a.shape[0], a.shape[1])
    result = newNDArray[T](n)
    for i in 0 ..< n: result.buf[i] = a[i, i]
  elif a.ndim == 1:
    result = newNDArray[T](a.size, a.size)
    let xs = a.toSeq()
    for i in 0 ..< a.size: result[i, i] = xs[i]
  else:
    raise newException(ValueError, "diag takes a 1-d or 2-d array")

proc norm*[T: SomeFloat](a: NDArray[T], p = 2.0): T =
  ## Vector p-norm over every element (the Frobenius norm for a matrix at
  ## `p = 2`). The three numpy spells out are here too, since each is a
  ## limit of the formula rather than a value of it: `Inf` is the largest
  ## absolute value, `-Inf` the smallest, and **`0` counts the non-zeros**.
  ## `pow(s, 1/p)` answers none of them — at `p = 0` it returned `inf` for
  ## every input, which is a number, so nothing said it was wrong.
  ##
  ## A finite negative `p` is not one of those exceptions: `(Σ|x|^p)^(1/p)`
  ## is what numpy computes for it and the general branch already does, so
  ## it goes there. `-Inf` is the limit of exactly that family, and rejecting
  ## the family while accepting its limit would be the odd rule.
  if p == Inf:
    result = T(0)
    for x in a: result = maxKeepNaN(result, abs(x))   # not Nim's `max`
  elif p == NegInf:
    if a.size == 0:
      raise newException(ValueError, "norm: -Inf norm of an empty array")
    result = T(Inf)
    for x in a: result = minKeepNaN(result, abs(x))
  elif p == 0.0:
    result = T(0)
    for x in a:
      if x != T(0): result = result + T(1)
  elif p == 1.0:
    result = T(0)
    for x in a: result = result + abs(x)
  elif p == 2.0:
    var s = T(0)
    for x in a: s = s + x * x
    result = sqrt(s)
  else:
    var s = T(0)
    for x in a: s = s + pow(abs(x), T(p))
    result = pow(s, T(1.0 / p))

# ------------------------------------------------- LU-based solvers --------

type LU = object
  ## The factorisation `PA = LU`, both triangles packed into one matrix.
  ## `solve`, `inv` and `det` are all readings of the same decomposition, so
  ## it is computed once here rather than three times.
  ##
  ## `m` is a plain row-major `seq`, not an `NDArray`: the O(n³) loops below
  ## index it directly instead of paying `[]`'s bounds check and negative-
  ## index resolution on every access. Each proc reads it through a local
  ## `M(i, j)`, so the layout is spelled once per proc.
  m: seq[float]
  perm: seq[int]
  swaps: int
  singular: bool

proc luDecompose(a: NDArray[float]): LU =
  ## Checks the shape before anything reads it, so every LU reading — `inv`
  ## included — rejects a 0-d or non-square input with a `ValueError`.
  if a.ndim != 2 or a.shape[0] != a.shape[1]:
    raise newException(ValueError, "expected a square matrix, got " & $a.shape)
  let n = a.shape[0]
  template M(i, j: int): untyped = result.m[i * n + j]
  result.m = a.toSeq()
  result.perm = newSeq[int](n)
  for i in 0 ..< n: result.perm[i] = i
  for k in 0 ..< n:
    # partial pivoting: the largest available pivot, for numerical stability.
    # A hole wins the search, as it does in `max`: `v > best` is false for
    # NaN, so a NaN under a zero diagonal was never picked, the column read
    # as all zeros, and a matrix holding a hole was reported singular — `det`
    # answered 0.0 — instead of the NaN reaching the answer.
    var piv = k
    var best = abs(M(k, k))
    for i in k + 1 ..< n:
      if isHole(best): break
      let v = abs(M(i, k))
      if isHole(v) or v > best:
        best = v
        piv = i
    if best == 0.0:
      result.singular = true
      continue
    if piv != k:
      for j in 0 ..< n:
        let tmp = M(k, j)
        M(k, j) = M(piv, j)
        M(piv, j) = tmp
      swap(result.perm[k], result.perm[piv])
      result.swaps.inc
    let pivot = M(k, k)
    for i in k + 1 ..< n:
      let f = M(i, k) / pivot
      M(i, k) = f
      for j in k + 1 ..< n:
        M(i, j) = M(i, j) - f * M(k, j)

proc det*(a: NDArray[float]): float =
  ## Determinant, from the LU factorisation: the product of the pivots, with
  ## a sign from the row swaps.
  let lu = luDecompose(a)
  if lu.singular: return 0.0
  result = if lu.swaps mod 2 == 0: 1.0 else: -1.0
  let n = lu.perm.len
  template M(i, j: int): untyped = lu.m[i * n + j]
  for i in 0 ..< n: result *= M(i, i)

proc luSolveVec(lu: LU, b: seq[float]): seq[float] =
  let n = lu.perm.len
  template M(i, j: int): untyped = lu.m[i * n + j]
  var y = newSeq[float](n)
  for i in 0 ..< n:
    var s = b[lu.perm[i]]
    for j in 0 ..< i: s -= M(i, j) * y[j]
    y[i] = s
  result = newSeq[float](n)
  for i in countdown(n - 1, 0):
    var s = y[i]
    for j in i + 1 ..< n: s -= M(i, j) * result[j]
    result[i] = s / M(i, i)

proc luNonSingular(a: NDArray[float], who: string): LU =
  result = luDecompose(a)
  if result.singular:
    raise newException(ValueError, who & ": matrix is singular")

proc luSolve(lu: LU, b: NDArray[float], who: string): NDArray[float] =
  ## The right-hand sides `b` — a vector, or the columns of a matrix —
  ## solved against one factorisation. `solve` and `inv` are both this; the
  ## result has `b`'s shape.
  let n = lu.perm.len
  if b.ndim == 1:
    if b.size != n:
      raise newException(ValueError,
        who & ": A is " & $(@[n, n]) & " but b has length " & $b.size)
    return initNDArray[float](@[n], luSolveVec(lu, b.toSeq()))
  if b.ndim != 2 or b.shape[0] != n:
    raise newException(ValueError,
      who & ": A is " & $(@[n, n]) & " but B is " & $b.shape)
  let m = b.shape[1]
  result = newNDArray[float](n, m)
  for j in 0 ..< m:
    let x = luSolveVec(lu, b.select(All, j).toSeq())
    for i in 0 ..< n: result.buf[i * m + j] = x[i]

proc solve*(a: NDArray[float], b: NDArray[float]): NDArray[float] =
  ## Solve `A x = b` for a square `A`. `b` may be a vector or a matrix of
  ## several right-hand sides; the result has `b`'s shape.
  luSolve(luNonSingular(a, "solve"), b, "solve")

proc inv*(a: NDArray[float]): NDArray[float] =
  ## Matrix inverse, as the solve against the identity. Prefer `solve` when
  ## the inverse is only on its way to a product — it is both faster and
  ## better conditioned. The identity's size comes from the factorisation,
  ## so nothing here reads `a.shape` before `luDecompose` has checked it.
  let lu = luNonSingular(a, "inv")
  luSolve(lu, eye[float](lu.perm.len), "inv")

# ------------------------------------------------- Cholesky ----------------

proc cholesky*(a: NDArray[float]): NDArray[float] =
  ## The lower-triangular `L` with `A = L Lᵀ`, for a symmetric positive-
  ## definite `A`, as numpy's `linalg.cholesky`. Only `A`'s lower triangle is
  ## read — the upper is assumed to mirror it, and is not checked, as numpy
  ## does not. About half the work of `luDecompose`, and the factorisation
  ## failing is itself the test for positive-definiteness, which raises.
  ##
  ## A NaN is not a failed test: `d <= 0` is false for it, so it passes
  ## through to `L` as it does in numpy, instead of being reported as a
  ## matrix that is not positive-definite.
  if a.ndim != 2 or a.shape[0] != a.shape[1]:
    raise newException(ValueError,
      "cholesky: expected a square matrix, got " & $a.shape)
  let n = a.shape[0]
  let source = a.toSeq()
  var lower = newSeq[float](n * n)
  template A(i, j: int): untyped = source[i * n + j]
  template L(i, j: int): untyped = lower[i * n + j]
  for j in 0 ..< n:
    var d = A(j, j)
    for k in 0 ..< j: d -= L(j, k) * L(j, k)
    if d <= 0.0:
      raise newException(ValueError,
        "cholesky: matrix is not positive-definite")
    let pivot = sqrt(d)
    L(j, j) = pivot
    for i in j + 1 ..< n:
      var s = A(i, j)
      for k in 0 ..< j: s -= L(i, k) * L(j, k)
      L(i, j) = s / pivot
  initNDArray[float](@[n, n], lower)

proc choSolveVec(lower: seq[float], n: int, b: seq[float]): seq[float] =
  ## `L y = b` forwards, then `Lᵀ x = y` backwards — `Lᵀ` read from `L`
  ## with its indices swapped, never formed.
  template L(i, j: int): untyped = lower[i * n + j]
  var y = newSeq[float](n)
  for i in 0 ..< n:
    var s = b[i]
    for j in 0 ..< i: s -= L(i, j) * y[j]
    y[i] = s / L(i, i)
  result = newSeq[float](n)
  for i in countdown(n - 1, 0):
    var s = y[i]
    for j in i + 1 ..< n: s -= L(j, i) * result[j]
    result[i] = s / L(i, i)

proc choSolve*(l: NDArray[float], b: NDArray[float]): NDArray[float] =
  ## Solve `A x = b` given `l = cholesky(A)`, as scipy's `cho_solve`, so one
  ## factorisation serves many right-hand sides. `b` may be a vector or a
  ## matrix of several; the result has `b`'s shape. Only `l`'s lower
  ## triangle is read.
  if l.ndim != 2 or l.shape[0] != l.shape[1]:
    raise newException(ValueError,
      "choSolve: expected a square factor, got " & $l.shape)
  let n = l.shape[0]
  let lower = l.toSeq()
  for i in 0 ..< n:
    if lower[i * n + i] == 0.0:
      raise newException(ValueError,
        "choSolve: the factor has a zero on its diagonal")
  if b.ndim == 1:
    if b.size != n:
      raise newException(ValueError,
        "choSolve: L is " & $l.shape & " but b has length " & $b.size)
    return initNDArray[float](@[n], choSolveVec(lower, n, b.toSeq()))
  if b.ndim != 2 or b.shape[0] != n:
    raise newException(ValueError,
      "choSolve: L is " & $l.shape & " but B is " & $b.shape)
  let m = b.shape[1]
  result = newNDArray[float](n, m)
  for j in 0 ..< m:
    let x = choSolveVec(lower, n, b.select(All, j).toSeq())
    for i in 0 ..< n: result.buf[i * m + j] = x[i]

# ------------------------------------------------- SVD ---------------------

const maxSvdSweeps = 100

proc completeOrthonormalColumns(q: var seq[float], rows, cols: int,
                                filled: var seq[bool]) =
  ## Fill every column of the row-major `rows`×`cols` matrix `q` not marked
  ## `filled` so that all of them are orthonormal. The filled columns must
  ## already be. Each new column is the first unit vector, in order, with a
  ## good share of itself left over once the columns so far are projected
  ## out — twice, since one Gram-Schmidt pass leaves rounding a second
  ## removes. The leftovers' squares sum to the number of missing
  ## dimensions, so some unit vector has at least `1/rows` of one, and
  ## accepting `0.5/rows` means the normalising never divides by noise.
  ## A rejected candidate only loses more as columns are added, so the scan
  ## never goes back.
  template Q(i, j: int): untyped = q[i * cols + j]
  var candidate = 0
  for j in 0 ..< cols:
    if filled[j]: continue
    while true:
      if candidate >= rows:
        raise newException(ValueError, "svd: could not complete the basis")
      var residual = newSeq[float](rows)
      residual[candidate] = 1.0
      candidate.inc
      for pass in 0 ..< 2:
        for other in 0 ..< cols:
          if not filled[other]: continue
          var d = 0.0
          for i in 0 ..< rows: d += Q(i, other) * residual[i]
          for i in 0 ..< rows: residual[i] -= d * Q(i, other)
      var squared = 0.0
      for x in residual: squared += x * x
      if squared >= 0.5 / float(rows):
        let size = sqrt(squared)
        for i in 0 ..< rows: Q(i, j) = residual[i] / size
        filled[j] = true
        break

proc svd*(a: NDArray[float],
          fullMatrices = false): tuple[u, s, vt: NDArray[float]] =
  ## Singular value decomposition `A = U diag(s) Vᵀ`, as numpy's
  ## `linalg.svd`: `s` descending, `U`'s columns and `Vᵀ`'s rows
  ## orthonormal. For an m×n `A` with `k = min(m, n)`, `U` is m×k and `Vᵀ`
  ## k×n; with `fullMatrices` they are m×m and n×n, their extra columns and
  ## rows an orthonormal completion. A singular vector's sign is arbitrary
  ## and need not agree with numpy's.
  ##
  ## One-sided Jacobi: rotate pairs of `A`'s columns until every pair is
  ## orthogonal, at which point their lengths are the singular values.
  ## Orthogonality is asked relative to the two columns' own lengths, which
  ## is what gives even the tiny singular values full relative accuracy.
  ##
  ## A NaN or an infinity raises, as numpy's "SVD did not converge" does.
  if a.ndim != 2:
    raise newException(ValueError, "svd: A must be 2-d, got " & $a.shape)
  let rows = a.shape[0]
  let cols = a.shape[1]
  if rows < cols:
    # Jacobi wants the columns to be the shorter side: Aᵀ = V S Uᵀ
    let transposed = svd(a.t, fullMatrices)
    return (transposed.vt.t.copy(), transposed.s, transposed.u.t.copy())
  var work = a.toSeq()
  for x in work:
    if isHole(x) or abs(x) == Inf:
      raise newException(ValueError, "svd: A holds a NaN or an infinity")
  template W(i, j: int): untyped = work[i * cols + j]
  var v = newSeq[float](cols * cols)
  template V(i, j: int): untyped = v[i * cols + j]
  for i in 0 ..< cols: V(i, i) = 1.0
  # Rotations keep the Frobenius norm, so it is fixed from the start. A
  # column that cancels down to `eps` of it is rounding noise with no
  # direction: no rotation can make it orthogonal to anything, and the
  # sweeps would never end. It is left alone, its singular value read as
  # the noise it is, and its column of U completed like a zero one.
  var frobeniusSquared = 0.0
  for x in work: frobeniusSquared += x * x
  let negligible = epsilon(float) * sqrt(frobeniusSquared)
  # LAPACK's dgesvj asks for orthogonality to `sqrt(m) * eps`: a dot
  # product of m terms cannot be trusted further than that
  let orthogonalEnough = sqrt(float(max(rows, 1))) * epsilon(float)

  var converged = false
  for sweep in 0 ..< maxSvdSweeps:
    var rotated = false
    for p in 0 ..< cols:
      for q in p + 1 ..< cols:
        var alpha = 0.0
        var beta = 0.0
        var gamma = 0.0
        for i in 0 ..< rows:
          alpha += W(i, p) * W(i, p)
          beta += W(i, q) * W(i, q)
          gamma += W(i, p) * W(i, q)
        if sqrt(alpha) <= negligible or sqrt(beta) <= negligible: continue
        if abs(gamma) <= orthogonalEnough * sqrt(alpha * beta): continue
        rotated = true
        # the same rotation `eigh` uses, on the 2×2 block of AᵀA that
        # these three numbers are — but applied to A's columns, so AᵀA
        # and its squared condition number are never formed
        let zeta = (beta - alpha) / (2.0 * gamma)
        var t = 1.0 / (abs(zeta) + hypot(zeta, 1.0))
        if zeta < 0.0: t = -t
        let c = 1.0 / sqrt(t * t + 1.0)
        let s = t * c
        for i in 0 ..< rows:
          let wp = W(i, p)
          let wq = W(i, q)
          W(i, p) = c * wp - s * wq
          W(i, q) = s * wp + c * wq
        for i in 0 ..< cols:
          let vp = V(i, p)
          let vq = V(i, q)
          V(i, p) = c * vp - s * vq
          V(i, q) = s * vp + c * vq
    if not rotated:
      converged = true
      break
  if not converged:
    raise newException(ValueError, "svd: Jacobi iteration did not converge")

  # descending; the index breaks ties so the order is stable
  var ordered = newSeq[(float, int)](cols)
  for j in 0 ..< cols:
    var squared = 0.0
    for i in 0 ..< rows: squared += W(i, j) * W(i, j)
    ordered[j] = (-sqrt(squared), j)
  ordered.sort()

  result.s = newNDArray[float](cols)
  for j in 0 ..< cols: result.s.buf[j] = -ordered[j][0]
  result.vt = newNDArray[float](cols, cols)
  for i in 0 ..< cols:
    for j in 0 ..< cols: result.vt.buf[i * cols + j] = V(j, ordered[i][1])

  # U's columns are A's rotated columns over their lengths. A zero or
  # negligible one has no direction to give, so it is completed like
  # `fullMatrices`' extras.
  let uCols = if fullMatrices: rows else: cols
  var u = newSeq[float](rows * uCols)
  var filled = newSeq[bool](uCols)
  for j in 0 ..< cols:
    let sigma = -ordered[j][0]
    if sigma <= negligible: continue
    let source = ordered[j][1]
    for i in 0 ..< rows: u[i * uCols + j] = W(i, source) / sigma
    filled[j] = true
  completeOrthonormalColumns(u, rows, uCols, filled)
  result.u = initNDArray[float](@[rows, uCols], u)

proc pinv*(a: NDArray[float], rcond = 1e-15): NDArray[float] =
  ## Moore-Penrose pseudo-inverse, as numpy's `linalg.pinv`: `V S⁺ Uᵀ`,
  ## where `S⁺` inverts the singular values above `rcond` times the largest
  ## and zeroes the rest. An m×n `A` gives an n×m answer.
  let (u, s, vt) = svd(a)
  let rows = a.shape[0]
  let cols = a.shape[1]
  let k = s.size
  var largest = 0.0
  for x in s: largest = max(largest, x)
  let cutoff = rcond * largest
  result = newNDArray[float](cols, rows)
  for p in 0 ..< k:
    let sigma = s.buf[p]
    if sigma <= cutoff: continue
    # one rank-one term of V S⁺ Uᵀ: column p of V times row p of Uᵀ
    for i in 0 ..< cols:
      let scaled = vt.buf[p * cols + i] / sigma
      for j in 0 ..< rows:
        result.buf[i * rows + j] += scaled * u.buf[j * k + p]

proc matrixRank*(a: NDArray[float]): int =
  ## The number of singular values above numpy's default tolerance,
  ## `max(m, n) * eps * largest` — rounding leaves a dependent column a
  ## singular value near 1e-16, not zero, so counting non-zeros would not do.
  let s = svd(a).s
  if s.size == 0: return 0
  let tol = float(max(a.shape[0], a.shape[1])) * epsilon(float) * s.buf[0]
  for x in s:
    if x > tol: result.inc

proc cond*(a: NDArray[float]): float =
  ## The 2-norm condition number, largest singular value over smallest, as
  ## numpy's `linalg.cond`. A singular matrix answers `Inf`.
  let s = svd(a).s
  if s.size == 0:
    raise newException(ValueError, "cond: empty matrix")
  let smallest = s.buf[s.size - 1]
  if smallest == 0.0: Inf else: s.buf[0] / smallest

# ------------------------------------------------- QR-based solvers --------

type QR = object
  ## The Householder factorisation `A = QR`. `R` sits in the upper triangle
  ## of `m`; below it are the reflector vectors, scaled so their leading
  ## entry is an implicit 1, with their factors in `tau` — one per reflector,
  ## `min(rows, cols)` of them. `lstsq` only ever applies `Q`; `qr` is the
  ## one place it is formed.
  ##
  ## `m` is a plain row-major `seq`, read through `M(i, j)`, for the same
  ## reason as `LU`'s.
  m: seq[float]
  tau: seq[float]
  rankDeficient: bool

proc qrDecompose(a: NDArray[float]): QR =
  ## Householder QR. Reflecting `A` onto the axes one column at a time is
  ## backward stable, where forming `AᵀA` squares the condition number and
  ## throws away half the available precision before the solve begins.
  ##
  ## A wide `A` stops after its last row: there is nothing below the
  ## diagonal of the remaining columns to reflect away.
  let rows = a.shape[0]
  let cols = a.shape[1]
  let reflectors = min(rows, cols)
  template M(i, j: int): untyped = result.m[i * cols + j]
  result.m = a.toSeq()
  result.tau = newSeq[float](reflectors)
  for k in 0 ..< reflectors:
    # the reflector that maps column k, below the diagonal, onto e1
    var below = 0.0
    for i in k + 1 ..< rows: below += M(i, k) * M(i, k)
    # nothing below the diagonal: the column is already reduced, so the
    # reflector is the identity (tau = 0), as LAPACK's dlarfg has it. Flipping
    # it anyway is also valid, but gave the last row of R the opposite sign
    # to numpy's. A zero column lands here too; the pivot scan catches it.
    if below == 0.0: continue
    let xk = M(k, k)
    let nrm = sqrt(xk * xk + below)
    # the sign that moves xk away from zero: subtracting nearly equal
    # numbers here is the one cancellation this algorithm could suffer
    let beta = if xk >= 0.0: -nrm else: nrm
    result.tau[k] = (beta - xk) / beta
    let denom = xk - beta
    for i in k + 1 ..< rows: M(i, k) = M(i, k) / denom
    M(k, k) = beta
    for j in k + 1 ..< cols:
      var s = M(k, j)
      for i in k + 1 ..< rows: s += M(i, k) * M(i, j)
      s *= result.tau[k]
      M(k, j) = M(k, j) - s
      for i in k + 1 ..< rows:
        M(i, j) = M(i, j) - s * M(i, k)
  # Rank comes from `R`'s diagonal, but a dependent column leaves rounding
  # noise there rather than an exact zero — two equal columns give a pivot
  # of 1e-16, not 0 — so the cutoff is relative to the largest pivot, as
  # LAPACK's rcond is. Dividing by the noise instead would return a huge
  # answer with no digits in it.
  var maxPivot = 0.0
  for k in 0 ..< reflectors: maxPivot = max(maxPivot, abs(M(k, k)))
  let tol = float(max(rows, cols)) * epsilon(float) * maxPivot
  for k in 0 ..< reflectors:
    if abs(M(k, k)) <= tol: result.rankDeficient = true

proc applyReflector(qr: QR, rows, cols, k: int, y: var seq[float]) =
  ## `y = H_k y`, with `H_k = I - tau_k v_k v_kᵀ`. Each reflector is its own
  ## transpose, so `Qᵀy` and `Qy` are the same steps in opposite orders.
  template M(i, j: int): untyped = qr.m[i * cols + j]
  if qr.tau[k] == 0.0: return
  var s = y[k]
  for i in k + 1 ..< rows: s += M(i, k) * y[i]
  s *= qr.tau[k]
  y[k] = y[k] - s
  for i in k + 1 ..< rows: y[i] = y[i] - s * M(i, k)

proc qrSolveVec(qr: QR, rows, cols: int, b: seq[float]): seq[float] =
  ## `Qᵀb` by replaying the reflectors, then back-substitution through `R`.
  template M(i, j: int): untyped = qr.m[i * cols + j]
  var y = b
  for k in 0 ..< qr.tau.len: applyReflector(qr, rows, cols, k, y)
  result = newSeq[float](cols)
  for i in countdown(cols - 1, 0):
    var s = y[i]
    for j in i + 1 ..< cols: s -= M(i, j) * result[j]
    result[i] = s / M(i, i)

proc lstsq*(a, b: NDArray[float]): NDArray[float] =
  ## Least-squares solution of `A x = b`, as numpy's `linalg.lstsq`. `b`
  ## may be a vector or a matrix of several right-hand sides; the result
  ## has as many rows as `A` has columns.
  ##
  ## A tall `A` of full column rank — the usual regression — is solved by
  ## Householder QR. Anything else, a rank-deficient or an underdetermined
  ## `A`, has a space of solutions rather than one, and gets the shortest of
  ## them through the SVD, with numpy's default cutoff for the singular
  ## values that count as zero.
  if a.ndim != 2:
    raise newException(ValueError, "lstsq: A must be 2-d, got " & $a.shape)
  let rows = a.shape[0]
  let cols = a.shape[1]
  if b.shape.len == 0 or b.shape[0] != rows:
    raise newException(ValueError,
      "lstsq: A is " & $a.shape & " but b is " & $b.shape)
  if b.ndim > 2:
    raise newException(ValueError, "lstsq: b must be 1-d or 2-d, got " & $b.shape)
  if rows >= cols:
    let qr = qrDecompose(a)
    if not qr.rankDeficient:
      if b.ndim == 1:
        return initNDArray[float](@[cols], qrSolveVec(qr, rows, cols, b.toSeq()))
      let k = b.shape[1]
      result = newNDArray[float](cols, k)
      for j in 0 ..< k:
        let x = qrSolveVec(qr, rows, cols, b.select(All, j).toSeq())
        for i in 0 ..< cols: result.buf[i * k + j] = x[i]
      return
  let rcond = float(max(rows, cols)) * epsilon(float)
  matmul(pinv(a, rcond), b)

type QRMode* {.pure.} = enum
  ## numpy's `mode` for `qr`. With `k = min(m, n)` for an m×n `A`:
  ## `reduced` gives `Q` as m×k and `R` as k×n, `complete` gives `Q` as m×m
  ## and `R` as m×n, its extra rows zero.
  reduced
  complete

proc qr*(a: NDArray[float], mode = QRMode.reduced): tuple[q, r: NDArray[float]] =
  ## The Householder QR factorisation `A = QR`, as numpy's `linalg.qr`: `Q`
  ## has orthonormal columns and `R` is upper triangular. It is the same
  ## factorisation `lstsq` solves with, and the signs follow LAPACK's, so a
  ## diagonal entry of `R` may be negative, as in numpy.
  ##
  ## A rank-deficient `A` is not an error here — `R` simply has a (near)
  ## zero on its diagonal — and any shape works, wide ones included.
  if a.ndim != 2:
    raise newException(ValueError, "qr: A must be 2-d, got " & $a.shape)
  let rows = a.shape[0]
  let cols = a.shape[1]
  let fact = qrDecompose(a)
  template M(i, j: int): untyped = fact.m[i * cols + j]
  let qCols = if mode == QRMode.complete: rows else: min(rows, cols)
  # Q's columns are Q applied to the unit vectors: the reflectors replayed
  # last to first, the reverse of `qrSolveVec`'s Qᵀ
  result.q = newNDArray[float](rows, qCols)
  for j in 0 ..< qCols:
    var column = newSeq[float](rows)
    column[j] = 1.0
    for k in countdown(fact.tau.len - 1, 0):
      applyReflector(fact, rows, cols, k, column)
    for i in 0 ..< rows: result.q.buf[i * qCols + j] = column[i]
  # R is qCols×cols: the upper triangle, zero below — which is also where
  # the reflector vectors are stored, so they must not be copied across
  result.r = newNDArray[float](qCols, cols)
  for i in 0 ..< qCols:
    for j in i ..< cols: result.r.buf[i * cols + j] = M(i, j)

# ------------------------------------------------- symmetric eigen ---------

const maxJacobiSweeps = 100

proc jacobiEigen(a: NDArray[float], who: string,
                 wantVectors: bool): tuple[values, vectors: NDArray[float]] =
  ## Cyclic Jacobi: rotate away each off-diagonal pair in turn, sweep after
  ## sweep, until none is left. Slower than tridiagonalising first, but
  ## short, and accurate to the last digits even for tiny eigenvalues.
  ## `eigh` and `eigvalsh` are both this; the second skips accumulating `V`.
  if a.ndim != 2 or a.shape[0] != a.shape[1]:
    raise newException(ValueError,
      who & ": expected a square matrix, got " & $a.shape)
  let n = a.shape[0]
  # only the lower triangle is read, as numpy's default `UPLO='L'`
  let source = a.toSeq()
  var work = newSeq[float](n * n)
  for i in 0 ..< n:
    for j in 0 .. i:
      work[i * n + j] = source[i * n + j]
      work[j * n + i] = source[i * n + j]
  template A(i, j: int): untyped = work[i * n + j]
  var vecs = newSeq[float](if wantVectors: n * n else: 0)
  template V(i, j: int): untyped = vecs[i * n + j]
  if wantVectors:
    for i in 0 ..< n: V(i, i) = 1.0

  # A hole or an infinity makes every answer meaningless, and a NaN would
  # stall the convergence test, which compares false. numpy answers NaN
  # throughout, so this does too.
  var finite = true
  for x in work:
    if isHole(x) or abs(x) == Inf: finite = false
  if not finite:
    result.values = full[float]([n], NaN)
    if wantVectors: result.vectors = full[float]([n, n], NaN)
    return

  var converged = false
  for sweep in 0 ..< maxJacobiSweeps:
    var off = 0.0
    for p in 0 ..< n:
      for q in p + 1 ..< n: off += abs(A(p, q))
    if off == 0.0:
      converged = true
      break
    for p in 0 ..< n:
      for q in p + 1 ..< n:
        let apq = A(p, q)
        if apq == 0.0: continue
        # after a few sweeps, an entry too small to change either diagonal
        # it meets is set to zero outright: rotating it would only shuffle
        # rounding noise, and this is what lets `off` reach exactly zero
        let g = 100.0 * abs(apq)
        if sweep > 3 and abs(A(p, p)) + g == abs(A(p, p)) and
            abs(A(q, q)) + g == abs(A(q, q)):
          A(p, q) = 0.0
          A(q, p) = 0.0
          continue
        # the rotation angle that zeroes A(p, q): t = tan(angle) is the
        # smaller root of t² + 2θt - 1 = 0, which keeps the rotation under
        # 45° and so the convergence quadratic. `hypot` cannot overflow
        # where θ² would.
        let theta = (A(q, q) - A(p, p)) / (2.0 * apq)
        var t = 1.0 / (abs(theta) + hypot(theta, 1.0))
        if theta < 0.0: t = -t
        let c = 1.0 / sqrt(t * t + 1.0)
        let s = t * c
        # A ← Jᵀ A J. Away from the 2×2 block at p, q this mixes the two
        # columns, mirrored into the rows to keep A symmetric. The block's
        # diagonal is updated as `app - t apq` / `aqq + t apq`, which the
        # choice of t makes equal to the full rotation but with less
        # rounding: [[2, 1], [1, 2]] then gives exactly 1 and 3.
        for k in 0 ..< n:
          if k == p or k == q: continue
          let akp = A(k, p)
          let akq = A(k, q)
          A(k, p) = c * akp - s * akq
          A(p, k) = A(k, p)
          A(k, q) = s * akp + c * akq
          A(q, k) = A(k, q)
        A(p, p) = A(p, p) - t * apq
        A(q, q) = A(q, q) + t * apq
        A(p, q) = 0.0
        A(q, p) = 0.0
        if wantVectors:
          for k in 0 ..< n:
            let vkp = V(k, p)
            let vkq = V(k, q)
            V(k, p) = c * vkp - s * vkq
            V(k, q) = s * vkp + c * vkq
  if not converged:
    raise newException(ValueError, who & ": Jacobi iteration did not converge")

  # ascending, numpy's order. The values are finite here, so the default
  # comparison is a valid one; pairing each with its column keeps the
  # vectors in step, and the index breaks ties so the order is stable.
  var ordered = newSeq[(float, int)](n)
  for i in 0 ..< n: ordered[i] = (A(i, i), i)
  ordered.sort()
  result.values = newNDArray[float](n)
  for i in 0 ..< n: result.values.buf[i] = ordered[i][0]
  if wantVectors:
    result.vectors = newNDArray[float](n, n)
    for j in 0 ..< n:
      let column = ordered[j][1]
      for i in 0 ..< n: result.vectors.buf[i * n + j] = V(i, column)

proc eigh*(a: NDArray[float]): tuple[values, vectors: NDArray[float]] =
  ## Eigenvalues and eigenvectors of a symmetric matrix, as numpy's
  ## `linalg.eigh`: the values ascending, the vectors as the columns of
  ## `vectors`, orthonormal, so `A = V diag(w) Vᵀ`. Only `A`'s lower
  ## triangle is read; the upper is assumed to mirror it, and is not checked.
  ##
  ## An eigenvector's sign is arbitrary — `-v` is the same answer — and need
  ## not agree with numpy's. A matrix holding a NaN or an infinity gives NaN
  ## throughout, as numpy does.
  jacobiEigen(a, "eigh", wantVectors = true)

proc eigvalsh*(a: NDArray[float]): NDArray[float] =
  ## The eigenvalues alone of a symmetric matrix, ascending, as numpy's
  ## `linalg.eigvalsh`. Cheaper than `eigh`: the vectors are never built.
  jacobiEigen(a, "eigvalsh", wantVectors = false).values
