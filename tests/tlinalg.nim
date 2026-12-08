import std/[unittest, math]
import num

suite "products":
  test "dot is the vector inner product":
    check dot(toNDArray(@[1.0, 2.0, 3.0]), toNDArray(@[4.0, 5.0, 6.0])) == 32.0
    expect ValueError: discard dot(arange(3), arange(4))

  test "matmul of two matrices":
    let a = toNDArray(@[@[1.0, 2.0], @[3.0, 4.0]])
    let b = toNDArray(@[@[5.0, 6.0], @[7.0, 8.0]])
    check matmul(a, b).toSeq() == @[19.0, 22.0, 43.0, 50.0]
    check matmul(a, eye[float](2)) == a
    expect ValueError: discard matmul(a, zeros[float](3, 3))

  test "a 1-d operand becomes a row or a column and is dropped again":
    let a = toNDArray(@[@[1.0, 2.0], @[3.0, 4.0]])
    let v = toNDArray(@[1.0, 1.0])
    check matmul(a, v).shape == @[2]
    check matmul(a, v).toSeq() == @[3.0, 7.0]
    check matmul(v, a).toSeq() == @[4.0, 6.0]
    check matmul(v, v).ndim == 0

  test "matmul works on a transposed view":
    let a = arange(6).reshape(2, 3).astype(float)
    check matmul(a, a.t).shape == @[2, 2]
    check matmul(a, a.t).toSeq() == @[5.0, 14.0, 14.0, 50.0]

  test "matmul keeps a NaN or Inf that meets a zero":
    # 0 * NaN and 0 * Inf are both NaN; skipping the zero terms of `a` lost
    # them, so the answer depended on where the zeros were
    let a = toNDArray(@[@[0.0, 1.0]])
    check isNaN(matmul(a, toNDArray(@[@[NaN], @[2.0]])).item)
    check isNaN(matmul(a, toNDArray(@[@[Inf], @[2.0]])).item)
    check isNaN(matmul(toNDArray(@[0.0, 1.0]), toNDArray(@[NaN, 2.0])).item)

  test "outer, trace, diag":
    check outer(toNDArray(@[1.0, 2.0]), toNDArray(@[3.0, 4.0])).toSeq() ==
      @[3.0, 4.0, 6.0, 8.0]
    check trace(eye[float](3)) == 3.0
    check diag(arange(4).reshape(2, 2)).toSeq() == @[0, 3]
    check diag(toNDArray(@[1, 2])).toSeq() == @[1, 0, 0, 2]

  test "norm":
    check norm(toNDArray(@[3.0, 4.0])) == 5.0
    check norm(toNDArray(@[3.0, -4.0]), 1.0) == 7.0
    check norm(toNDArray(@[3.0, -4.0]), Inf) == 4.0
    check norm(toNDArray(@[3.0, -4.0]), NegInf) == 3.0
    # the three numpy spells out are limits of the formula, not values of
    # it: `pow(s, 1/p)` returned inf here whatever the input
    check norm(toNDArray(@[3.0, 0.0, -4.0]), 0.0) == 2.0
    check norm(zeros[float](3), 0.0) == 0.0
    # a finite negative p is the ordinary formula, as it is in numpy, and
    # -Inf above is its limit — accepting one and rejecting the other was
    # the odd rule
    check abs(norm(toNDArray(@[3.0, -4.0]), -1.0) - 12.0 / 7.0) < 1e-12
    check abs(norm(toNDArray(@[3.0, -4.0]), -2.0) - 2.4) < 1e-12
    check norm(toNDArray(@[3.0, 0.0, -4.0]), -1.0) == 0.0   # 1/0 dominates

  test "every norm propagates NaN, wherever it sits":
    for p in [Inf, NegInf, 0.5, 1.0, 2.0, 3.0]:
      check isNaN(norm(toNDArray(@[NaN, 1.0]), p))
      check isNaN(norm(toNDArray(@[1.0, NaN]), p))

suite "convolution":
  test "convolve matches numpy in every mode":
    let a = toNDArray(@[1.0, 2.0, 3.0])
    let v = toNDArray(@[0.0, 1.0, 0.5])
    check convolve(a, v).toSeq() == @[0.0, 1.0, 2.5, 4.0, 1.5]
    check convolve(a, v, same).toSeq() == @[1.0, 2.5, 4.0]
    check convolve(a, v, valid).toSeq() == @[2.5]

  test "convolve centres same on the shorter input, and ignores order":
    let a = toNDArray(@[1, 2, 3, 4, 5])
    let v = toNDArray(@[1, 1, 1, 1])
    check convolve(a, v, ConvolveMode.same).toSeq() == @[3, 6, 10, 14, 12]
    let short = toNDArray(@[1, 2])
    let long = toNDArray(@[1, 10, 100, 1000])
    check convolve(short, long, same).toSeq() == @[1, 12, 120, 1200]
    for mode in ConvolveMode:
      check convolve(short, long, mode) == convolve(long, short, mode)

  test "convolve of two pmfs is the pmf of the sum":
    let coin = toNDArray(@[0.5, 0.5])
    let biased = toNDArray(@[0.25, 0.75])
    check convolve(coin, biased).toSeq() == @[0.125, 0.5, 0.375]

  test "a moving average is a valid convolution":
    let x = toNDArray(@[1.0, 2.0, 3.0, 4.0, 5.0])
    let window = full[float]([3], 1.0 / 3.0)
    check allclose(convolve(x, window, valid), toNDArray(@[2.0, 3.0, 4.0]))

  test "correlate matches numpy, including the reversal when v is longer":
    let a = toNDArray(@[1.0, 2.0, 3.0])
    let v = toNDArray(@[0.0, 1.0, 0.5])
    check correlate(a, v, ConvolveMode.full).toSeq() == @[0.5, 2.0, 3.5, 3.0, 0.0]
    check correlate(a, v, same).toSeq() == @[2.0, 3.5, 3.0]
    check correlate(toNDArray(@[1.0, 2.0, 3.0, 4.0]),
                    toNDArray(@[1.0, 1.0])).toSeq() == @[3.0, 5.0, 7.0]
    let short = toNDArray(@[1, 2])
    let long = toNDArray(@[1, 10, 100])
    check correlate(short, long, ConvolveMode.full).toSeq() == @[100, 210, 21, 2]
    check correlate(short, long, same).toSeq() == @[210, 21, 2]
    check correlate(short, long).toSeq() == @[210, 21]

  test "convolve and correlate reject what they cannot use":
    let a = toNDArray(@[1.0, 2.0])
    expect ValueError: discard convolve(a, zeros[float](0))
    expect ValueError: discard correlate(zeros[float](0), a)
    expect ValueError: discard convolve(a, zeros[float](1, 2))

suite "solving":
  let a = toNDArray(@[@[2.0, 1.0], @[1.0, 3.0]])

  test "solve recovers the right-hand side":
    let x = solve(a, toNDArray(@[5.0, 10.0]))
    check allclose(matmul(a, x), toNDArray(@[5.0, 10.0]))

  test "solve handles several right-hand sides at once":
    let b = toNDArray(@[@[5.0, 1.0], @[10.0, 0.0]])
    let x = solve(a, b)
    check x.shape == @[2, 2]
    check allclose(matmul(a, x), b)

  test "inv and det":
    check allclose(matmul(a, inv(a)), eye[float](2))
    check abs(det(a) - 5.0) < 1e-12
    check det(zeros[float](2, 2)) == 0.0

  test "pivoting keeps a zero-pivot matrix solvable":
    let m = toNDArray(@[@[0.0, 1.0], @[1.0, 0.0]])
    check allclose(solve(m, toNDArray(@[1.0, 2.0])), toNDArray(@[2.0, 1.0]))

  test "a singular matrix raises":
    expect ValueError: discard solve(toNDArray(@[@[1.0, 2.0], @[2.0, 4.0]]),
                                     toNDArray(@[1.0, 2.0]))
    expect ValueError: discard solve(zeros[float](2, 3), toNDArray(@[1.0, 2.0]))

  test "a NaN under a zero pivot propagates instead of reading as singular":
    let m = toNDArray(@[@[0.0, 1.0], @[NaN, 1.0]])
    check isNaN(det(m))
    check isNaN(det(toNDArray(@[@[NaN, 1.0], @[0.0, 1.0]])))
    check all(isNaN(solve(m, toNDArray(@[1.0, 2.0]))))
    check all(isNaN(inv(m)))

  test "a non-square input raises ValueError, a 0-d one included":
    # `inv` used to read shape[0] before the shape was checked, so a 0-d
    # array raised IndexDefect, which `except ValueError` does not catch.
    for bad in [scalarArray(2.0), toNDArray(@[1.0, 2.0]), zeros[float](2, 3)]:
      expect ValueError: discard inv(bad)
      expect ValueError: discard det(bad)
      expect ValueError: discard solve(bad, toNDArray(@[1.0, 2.0]))

  test "lstsq fits a line":
    # y = 2x + 1 exactly, so the least-squares fit is the line itself
    let x = toNDArray(@[0.0, 1.0, 2.0, 3.0])
    let design = hstack(@[x.reshape(4, 1), ones[float](4, 1)])
    let y = x * 2.0 + 1.0
    check allclose(lstsq(design, y), toNDArray(@[2.0, 1.0]))

  test "lstsq minimises the residual on an inexact fit":
    # the four points are not collinear, so this is a real projection: the
    # residual must be orthogonal to both columns of the design matrix
    let x = toNDArray(@[0.0, 1.0, 2.0, 3.0])
    let design = hstack(@[x.reshape(4, 1), ones[float](4, 1)])
    let y = toNDArray(@[1.0, 3.0, 2.0, 5.0])
    let coef = lstsq(design, y)
    check allclose(coef, toNDArray(@[1.1, 1.1]))
    let resid = y - matmul(design, coef)
    check allclose(matmul(design.t, resid), zeros[float](2), atol = 1e-12)

  test "lstsq survives a design matrix the normal equations cannot":
    # Lauchli: A'A is [[1+eps^2, 1], [1, 1+eps^2]], and 1 + 1e-16 is exactly
    # 1.0 in float64 — so forming A'A makes an invertible problem singular.
    # QR never forms it. The exact answer is 1/(2 + eps^2).
    const eps = 1e-8
    let a = toNDArray(@[@[1.0, 1.0], @[eps, 0.0], @[0.0, eps]])
    let b = toNDArray(@[1.0, 0.0, 0.0])
    check 1.0 + eps * eps == 1.0                 # the precision that is lost
    expect ValueError:                           # the old normal-equations route
      discard solve(matmul(a.t, a), matmul(a.t, b))
    check allclose(lstsq(a, b), toNDArray(@[0.5, 0.5]))

  test "lstsq takes several right-hand sides at once":
    let x = toNDArray(@[0.0, 1.0, 2.0, 3.0])
    let design = hstack(@[x.reshape(4, 1), ones[float](4, 1)])
    let ys = hstack(@[(x * 2.0 + 1.0).reshape(4, 1),
                      (x * -1.0 + 4.0).reshape(4, 1)])
    let coef = lstsq(design, ys)
    check coef.shape == @[2, 2]
    check allclose(coef, toNDArray(@[@[2.0, -1.0], @[1.0, 4.0]]))
    check allclose(lstsq(design, ys[All, 0..0]), toNDArray(@[@[2.0], @[1.0]]))

  test "lstsq rejects mismatched shapes":
    let design = ones[float](4, 2)
    expect ValueError: discard lstsq(design, toNDArray(@[1.0, 2.0]))
    expect ValueError: discard lstsq(design, scalarArray(1.0))
    expect ValueError: discard lstsq(toNDArray(@[1.0, 2.0]), toNDArray(@[1.0, 2.0]))

  test "lstsq gives the minimum-norm solution where there are many":
    # numpy's answers. A repeated column is rank-deficient: every x with
    # x0 + x1 = 1 fits exactly, and the shortest is the middle one
    let dup = toNDArray(@[@[1.0, 1.0], @[2.0, 2.0], @[3.0, 3.0]])
    check allclose(lstsq(dup, toNDArray(@[1.0, 2.0, 3.0])), toNDArray(@[0.5, 0.5]))
    check allclose(lstsq(ones[float](1, 2), toNDArray(@[2.0])), toNDArray(@[1.0, 1.0]))
    let wide = toNDArray(@[@[1.0, 2.0, 3.0], @[4.0, 5.0, 6.0]])
    let x = lstsq(wide, toNDArray(@[1.0, 2.0]))
    check allclose(x, toNDArray(@[-0.0555555556, 0.1111111111, 0.2777777778]))
    check allclose(matmul(wide, x), toNDArray(@[1.0, 2.0]))
    # several right-hand sides take the same route
    let xs = lstsq(wide, toNDArray(@[@[1.0, 0.0], @[2.0, 1.0]]))
    check xs.shape == @[3, 2]
    check allclose(xs[All, 0], x)

suite "qr":
  proc isUpperTriangular(r: NDArray[float]): bool =
    for i in 0 ..< r.shape[0]:
      for j in 0 ..< min(i, r.shape[1]):
        if r[i, j] != 0.0: return false
    true

  proc hasOrthonormalColumns(q: NDArray[float]): bool =
    allclose(matmul(q.t, q), eye[float](q.shape[1]), atol = 1e-12)

  test "reduced qr of a tall matrix":
    let a = toNDArray(@[@[1.0, 2.0], @[3.0, 4.0], @[5.0, 6.0]])
    let (q, r) = qr(a)
    check q.shape == @[3, 2]
    check r.shape == @[2, 2]
    check hasOrthonormalColumns(q)
    check isUpperTriangular(r)
    check allclose(matmul(q, r), a, atol = 1e-12)

  test "matches numpy's signs":
    # np.linalg.qr([[1, 2], [3, 4], [5, 6]]) — LAPACK's sign convention
    let a = toNDArray(@[@[1.0, 2.0], @[3.0, 4.0], @[5.0, 6.0]])
    let (q, r) = qr(a)
    check allclose(r, toNDArray(@[@[-5.91607978, -7.43735744],
                                  @[0.0, 0.82807867]]))
    check allclose(q, toNDArray(@[@[-0.16903085, 0.89708523],
                                  @[-0.50709255, 0.27602622],
                                  @[-0.84515425, -0.34503278]]))
    # a wide matrix's last column below the diagonal is empty, and LAPACK
    # leaves it unreflected: R[1, 1] keeps its sign
    let wide = qr(toNDArray(@[@[1.0, 2.0, 3.0], @[4.0, 5.0, 6.0]]))
    check allclose(wide.r, toNDArray(@[@[-4.12310563, -5.33578375, -6.54846188],
                                       @[0.0, -0.72760688, -1.45521375]]))
    check allclose(wide.q, toNDArray(@[@[-0.24253563, -0.9701425],
                                       @[-0.9701425, 0.24253563]]))

  test "complete qr gives a square Q and a padded R":
    let a = toNDArray(@[@[1.0, 2.0], @[3.0, 4.0], @[5.0, 6.0]])
    let (q, r) = qr(a, QRMode.complete)
    check q.shape == @[3, 3]
    check r.shape == @[3, 2]
    check hasOrthonormalColumns(q)
    check allclose(matmul(q, q.t), eye[float](3), atol = 1e-12)
    check r[2, All].toSeq() == @[0.0, 0.0]
    check allclose(matmul(q, r), a, atol = 1e-12)
    # the unqualified spelling, as numpy writes it
    check qr(a, complete).q.shape == @[3, 3]

  test "a wide matrix factorises too":
    let a = toNDArray(@[@[1.0, 2.0, 3.0], @[4.0, 5.0, 6.0]])
    for mode in [QRMode.reduced, QRMode.complete]:
      let (q, r) = qr(a, mode)
      check q.shape == @[2, 2]
      check r.shape == @[2, 3]
      check hasOrthonormalColumns(q)
      check isUpperTriangular(r)
      check allclose(matmul(q, r), a, atol = 1e-12)

  test "a square matrix, read from a view":
    let a = arange(9).reshape(3, 3).astype(float).t + eye[float](3)
    let (q, r) = qr(a)
    check q.shape == @[3, 3]
    check allclose(matmul(q, r), a, atol = 1e-12)
    # |det A| is the product of R's diagonal
    check abs(abs(r[0, 0] * r[1, 1] * r[2, 2]) - abs(det(a))) < 1e-9

  test "rank deficiency is not an error":
    let dup = toNDArray(@[@[1.0, 1.0], @[2.0, 2.0], @[3.0, 3.0]])
    let (q, r) = qr(dup)
    check abs(r[1, 1]) < 1e-12
    check allclose(matmul(q, r), dup, atol = 1e-12)

  test "R gives the coefficient covariance without forming XᵀX":
    # (XᵀX)⁻¹ = R⁻¹R⁻ᵀ, the reason the factorisation is public
    let x = toNDArray(@[0.0, 1.0, 2.0, 3.0, 5.0])
    let design = hstack(@[x.reshape(5, 1), ones[float](5, 1)])
    let rInv = inv(qr(design).r)
    check allclose(matmul(rInv, rInv.t), inv(matmul(design.t, design)))

  test "empty matrices":
    let tallEmpty = zeros[float](3, 0)
    check qr(tallEmpty).q.shape == @[3, 0]
    check qr(tallEmpty).r.shape == @[0, 0]
    check qr(tallEmpty, complete).q == eye[float](3)
    check qr(tallEmpty, complete).r.shape == @[3, 0]
    check qr(zeros[float](0, 2)).r.shape == @[0, 2]

  test "qr rejects what is not a matrix":
    expect ValueError: discard qr(toNDArray(@[1.0, 2.0]))
    expect ValueError: discard qr(scalarArray(1.0))

suite "cholesky":
  let spd = toNDArray(@[@[4.0, 12.0, -16.0],
                        @[12.0, 37.0, -43.0],
                        @[-16.0, -43.0, 98.0]])

  test "cholesky matches numpy and reconstructs A":
    let l = cholesky(spd)
    check l == toNDArray(@[@[2.0, 0.0, 0.0],
                           @[6.0, 1.0, 0.0],
                           @[-8.0, 5.0, 3.0]])
    check allclose(matmul(l, l.t), spd)

  test "only the lower triangle is read":
    var lowerOnly = spd.copy()
    lowerOnly[0, 1] = 999.0
    lowerOnly[1, 2] = -999.0
    check cholesky(lowerOnly) == cholesky(spd)

  test "log-det is twice the sum of the log diagonal":
    let l = cholesky(spd)
    check abs(2.0 * sum(ln(diag(l))) - ln(det(spd))) < 1e-12

  test "cholesky works on a view":
    let a = arange(6).reshape(2, 3).astype(float)
    let gram = matmul(a, a.t) + eye[float](2)
    let l = cholesky(gram.t)                 # transposed: strides reversed
    check allclose(matmul(l, l.t), gram)

  test "an empty matrix factorises to an empty one":
    check cholesky(zeros[float](0, 0)).shape == @[0, 0]

  test "cholesky rejects a non-square or non-positive-definite matrix":
    expect ValueError: discard cholesky(toNDArray(@[@[1.0, 2.0], @[2.0, 1.0]]))
    expect ValueError: discard cholesky(zeros[float](2, 2))
    expect ValueError: discard cholesky(toNDArray(@[@[-1.0]]))
    for bad in [scalarArray(2.0), toNDArray(@[1.0, 2.0]), zeros[float](2, 3)]:
      expect ValueError: discard cholesky(bad)

  test "a NaN propagates rather than reading as not positive-definite":
    let l = cholesky(toNDArray(@[@[1.0, NaN], @[NaN, 1.0]]))
    check l[0, 0] == 1.0
    check l[1, 0].isNaN and l[1, 1].isNaN

  test "choSolve agrees with solve":
    let l = cholesky(spd)
    let b = toNDArray(@[1.0, 2.0, 3.0])
    let x = choSolve(l, b)
    check x.shape == @[3]
    check allclose(x, toNDArray(@[28.58333333, -7.66666667, 1.33333333]))
    check allclose(x, solve(spd, b))

  test "choSolve takes several right-hand sides at once":
    let l = cholesky(spd)
    let bs = toNDArray(@[@[1.0, 0.0], @[2.0, 1.0], @[3.0, 0.0]])
    let xs = choSolve(l, bs)
    check xs.shape == @[3, 2]
    check allclose(matmul(spd, xs), bs)
    check allclose(choSolve(l, eye[float](3)), inv(spd))

  test "choSolve rejects mismatched shapes and a singular factor":
    let l = cholesky(spd)
    expect ValueError: discard choSolve(l, toNDArray(@[1.0, 2.0]))
    expect ValueError: discard choSolve(l, zeros[float](2, 2))
    expect ValueError: discard choSolve(zeros[float](2, 3), toNDArray(@[1.0, 2.0]))
    expect ValueError: discard choSolve(zeros[float](2, 2), toNDArray(@[1.0, 2.0]))

suite "symmetric eigen":
  let sym = toNDArray(@[@[4.0, 1.0, 2.0],
                        @[1.0, 3.0, 0.0],
                        @[2.0, 0.0, 5.0]])

  proc sameUpToSign(a, b: NDArray[float]): bool =
    ## eigenvectors are only defined up to sign, column by column
    for j in 0 ..< a.shape[1]:
      let x = a[All, j]
      let y = b[All, j]
      if not (allclose(x, y) or allclose(x, y * -1.0)): return false
    true

  test "eigh matches numpy":
    let (values, vectors) = eigh(sym)
    check allclose(values, toNDArray(@[1.8548973088, 3.4760236029, 6.6690790883]))
    check sameUpToSign(vectors, toNDArray(@[
      @[-0.679313062, -0.3743619548, -0.6311789688],
      @[0.5932333119, -0.7864356988, -0.1720265368],
      @[0.4319814828, 0.4912962635, -0.7563200249]]))

  test "the decomposition reconstructs A, with orthonormal vectors":
    let (values, vectors) = eigh(sym)
    check allclose(matmul(vectors.t, vectors), eye[float](3), atol = 1e-12)
    check allclose(matmul(matmul(vectors, diag(values)), vectors.t), sym)
    for j in 0 ..< 3:
      check allclose(matmul(sym, vectors[All, j]), vectors[All, j] * values[j])

  test "values come out ascending":
    let a = toNDArray(@[@[9.0, 0.0, 0.0], @[0.0, -2.0, 0.0], @[0.0, 0.0, 5.0]])
    let (values, vectors) = eigh(a)
    check values.toSeq() == @[-2.0, 5.0, 9.0]
    check vectors == toNDArray(@[@[0.0, 0.0, 1.0],
                                 @[1.0, 0.0, 0.0],
                                 @[0.0, 1.0, 0.0]])

  test "eigvalsh is eigh's values":
    check eigvalsh(toNDArray(@[@[2.0, 1.0], @[1.0, 2.0]])).toSeq() == @[1.0, 3.0]
    check allclose(eigvalsh(sym), eigh(sym).values)

  test "only the lower triangle is read":
    var lowerOnly = sym.copy()
    lowerOnly[0, 2] = 999.0
    check allclose(eigvalsh(lowerOnly), eigvalsh(sym))

  test "a repeated eigenvalue and a singular matrix":
    check allclose(eigvalsh(eye[float](4) * 3.0), full[float]([4], 3.0))
    let (values, vectors) = eigh(ones[float](3, 3))   # rank one
    check allclose(values, toNDArray(@[0.0, 0.0, 3.0]), atol = 1e-12)
    check allclose(matmul(vectors.t, vectors), eye[float](3), atol = 1e-12)

  test "a larger matrix: a covariance, positive semi-definite":
    let x = arange(40).reshape(8, 5).astype(float)
    let noisy = sin(x * 1.7) + x * 0.01
    let centred = noisy - mean(noisy, 0).reshape(1, 5)
    let gram = matmul(centred.t, centred)
    let (values, vectors) = eigh(gram)
    check allclose(matmul(matmul(vectors, diag(values)), vectors.t), gram, atol = 1e-10)
    check min(values) > -1e-10
    check abs(sum(values) - trace(gram)) < 1e-9

  test "a NaN or an infinity gives NaN throughout, as numpy":
    for bad in [NaN, Inf]:
      let (values, vectors) = eigh(toNDArray(@[@[1.0, bad], @[bad, 1.0]]))
      check isNaN(values[0]) and isNaN(values[1])
      check vectors.shape == @[2, 2]
      check isNaN(vectors[1, 1])
    check isNaN(eigvalsh(toNDArray(@[@[NaN]]))[0])

  test "empty and malformed input":
    check eigh(zeros[float](0, 0)).values.shape == @[0]
    check eigh(zeros[float](0, 0)).vectors.shape == @[0, 0]
    for bad in [scalarArray(2.0), toNDArray(@[1.0, 2.0]), zeros[float](2, 3)]:
      expect ValueError: discard eigh(bad)
      expect ValueError: discard eigvalsh(bad)

suite "svd":
  let tall = toNDArray(@[@[1.0, 2.0], @[3.0, 4.0], @[5.0, 6.0]])

  proc hasOrthonormalColumns(q: NDArray[float]): bool =
    allclose(matmul(q.t, q), eye[float](q.shape[1]), atol = 1e-12)

  proc reconstructs(a: NDArray[float], fullMatrices: bool): bool =
    let (u, s, vt) = svd(a, fullMatrices)
    var sigma = zeros[float](u.shape[1], vt.shape[0])
    for i in 0 ..< s.size: sigma[i, i] = s[i]
    allclose(matmul(matmul(u, sigma), vt), a, atol = 1e-12)

  proc sameUpToSign(a, b: NDArray[float]): bool =
    for j in 0 ..< a.shape[1]:
      if not (allclose(a[All, j], b[All, j]) or
              allclose(a[All, j], b[All, j] * -1.0)): return false
    true

  test "svd matches numpy":
    let (u, s, vt) = svd(tall)
    check allclose(s, toNDArray(@[9.5255180916, 0.5143005807]))
    check sameUpToSign(u, toNDArray(@[@[-0.2298476964, 0.8834610177],
                                      @[-0.5247448188, 0.2407824921],
                                      @[-0.8196419411, -0.4018960334]]))
    check sameUpToSign(vt.t, toNDArray(@[@[-0.6196294838, -0.7848944533],
                                         @[-0.7848944533, 0.6196294838]]).t)

  test "shapes, reduced and full, tall and wide":
    for a in [tall, tall.t]:
      let m = a.shape[0]
      let n = a.shape[1]
      let k = min(m, n)
      let reduced = svd(a)
      check reduced.u.shape == @[m, k]
      check reduced.s.shape == @[k]
      check reduced.vt.shape == @[k, n]
      let full = svd(a, fullMatrices = true)
      check full.u.shape == @[m, m]
      check full.vt.shape == @[n, n]
      for r in [reduced, full]:
        check hasOrthonormalColumns(r.u)
        check hasOrthonormalColumns(r.vt.t)
      check reconstructs(a, false)
      check reconstructs(a, true)

  test "values are descending and non-negative":
    let a = toNDArray(@[@[0.0, 0.0, 3.0], @[0.0, -7.0, 0.0], @[1.0, 0.0, 0.0]])
    check svd(a).s.toSeq() == @[7.0, 3.0, 1.0]
    check reconstructs(a, false)

  test "a rank-deficient matrix keeps orthonormal singular vectors":
    let dup = toNDArray(@[@[1.0, 1.0], @[2.0, 2.0], @[3.0, 3.0]])
    let (u, s, _) = svd(dup)
    check abs(s[1]) < 1e-14
    check hasOrthonormalColumns(u)
    check reconstructs(dup, false)
    let zero = zeros[float](3, 2)                 # every column completed
    check svd(zero).s.toSeq() == @[0.0, 0.0]
    check hasOrthonormalColumns(svd(zero, fullMatrices = true).u)

  test "a larger random matrix":
    let a = randn(30, 12)
    check reconstructs(a, false)
    check reconstructs(a.t, true)
    check allclose(svd(a).s * svd(a).s, eigvalsh(matmul(a.t, a)).flip(0))

  test "tiny singular values keep their relative accuracy":
    # diag(1, 1e-12, 1e-24) rotated: going through AᵀA would square the
    # smallest to 1e-48, far below the largest's rounding, and lose it
    let rotation = qr(randn(3, 3)).q
    let a = matmul(matmul(rotation, diag(toNDArray(@[1.0, 1e-12, 1e-24]))), rotation.t)
    let s = svd(a).s
    check abs(s[0] - 1.0) < 1e-13
    check abs(s[1] / 1e-12 - 1.0) < 1e-3

  test "empty matrices":
    check svd(zeros[float](3, 0)).u.shape == @[3, 0]
    check svd(zeros[float](3, 0)).s.shape == @[0]
    check svd(zeros[float](3, 0), fullMatrices = true).u == eye[float](3)
    check svd(zeros[float](0, 2), fullMatrices = true).vt == eye[float](2)

  test "svd rejects malformed or non-finite input":
    for bad in [scalarArray(2.0), toNDArray(@[1.0, 2.0])]:
      expect ValueError: discard svd(bad)
    for hole in [NaN, Inf]:
      expect ValueError: discard svd(toNDArray(@[@[1.0, hole], @[0.0, 1.0]]))

  test "pinv matches numpy and is a generalised inverse":
    let p = pinv(tall)
    check p.shape == @[2, 3]
    check allclose(p, toNDArray(@[@[-1.3333333333, -0.3333333333, 0.6666666667],
                                  @[1.0833333333, 0.3333333333, -0.4166666667]]))
    check allclose(matmul(matmul(tall, p), tall), tall)
    let square = toNDArray(@[@[2.0, 1.0], @[1.0, 3.0]])
    check allclose(pinv(square), inv(square))
    let dup = toNDArray(@[@[1.0, 1.0], @[2.0, 2.0], @[3.0, 3.0]])
    check allclose(matmul(matmul(dup, pinv(dup)), dup), dup)
    check pinv(zeros[float](2, 3)) == zeros[float](3, 2)

  test "matrixRank":
    check matrixRank(tall) == 2
    check matrixRank(toNDArray(@[@[1.0, 1.0], @[2.0, 2.0], @[3.0, 3.0]])) == 1
    check matrixRank(eye[float](4)) == 4
    check matrixRank(zeros[float](3, 3)) == 0
    check matrixRank(zeros[float](0, 3)) == 0
    # a dummy-coded design with its intercept: the dummies sum to it
    let design = toNDArray(@[@[1.0, 1.0, 0.0], @[1.0, 0.0, 1.0],
                             @[1.0, 1.0, 0.0], @[1.0, 0.0, 1.0]])
    check matrixRank(design) == 2

  test "cond":
    check abs(cond(tall) - 18.521305341258135) < 1e-10
    check cond(eye[float](3)) == 1.0
    check cond(ones[float](2, 2)) > 1e15 or cond(ones[float](2, 2)) == Inf
    check cond(zeros[float](2, 2)) == Inf
    expect ValueError: discard cond(zeros[float](0, 0))
