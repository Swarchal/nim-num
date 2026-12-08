import std/[unittest, math, options, random]
import num

suite "order statistics":
  test "sortedArray and argsort":
    let a = toNDArray(@[3, 1, 2])
    check sortedArray(a).toSeq() == @[1, 2, 3]
    check sortedArray(a, ascending = false).toSeq() == @[3, 2, 1]
    check argsort(a).toSeq() == @[1, 2, 0]
    check a.take(argsort(a).toSeq()).toSeq() == @[1, 2, 3]

  test "argsort is stable in both directions":
    let a = toNDArray(@[1, 1, 0])
    check argsort(a).toSeq() == @[2, 0, 1]
    check argsort(a, ascending = false).toSeq() == @[0, 1, 2]

  test "median averages the two middles":
    check median(toNDArray(@[3, 1, 2])) == 2.0
    check median(toNDArray(@[4, 1, 2, 3])) == 2.5
    expect ValueError: discard median(zeros[int](0))

  test "quantile interpolates, and agrees with median at 0.5":
    let a = toNDArray(@[0.0, 1.0, 2.0, 3.0])
    check quantile(a, 0.0) == 0.0
    check quantile(a, 1.0) == 3.0
    check quantile(a, 0.5) == median(a)
    check abs(quantile(a, 0.25) - 0.75) < 1e-12
    check percentile(a, 50.0) == 1.5
    check iqr(a) == 1.5
    expect ValueError: discard quantile(a, 1.5)

  test "quantiles reads every q from one sort and agrees with quantile":
    let a = toNDArray(@[3.0, 0.0, 2.0, 1.0, 7.0])
    let qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    let got = quantiles(a, qs)
    check got.shape == @[qs.len]
    for i in 0 ..< qs.len: check got[i] == quantile(a, qs[i])
    check quantiles(toNDArray(@[1, 5, 2]), [0.5])[0] == 2.0
    check quantiles(a, newSeq[float]()).size == 0
    expect ValueError: discard quantiles(a, [0.5, 1.5])   # one bad q fails the call
    expect ValueError: discard quantiles(a, [0.5, NaN])
    expect ValueError: discard quantiles(zeros[float](0), [0.5])
    expect ValueError: discard iqr(zeros[float](0))

  test "a NaN q is rejected, not used as an index":
    let a = toNDArray(@[1.0, 2.0, 3.0])
    expect ValueError: discard quantile(a, NaN)
    expect ValueError: discard nanQuantile(a, NaN)
    expect ValueError: discard percentile(a, NaN)

  test "unique is sorted and distinct":
    check unique(toNDArray(@[3, 1, 3, 1, 2])).toSeq() == @[1, 2, 3]

suite "order statistics with NaN in them":
  # A racoon column with holes arrives here as NaN. Nim's `cmp` is not a
  # valid comparator for floats, so before `nanLast` the answer depended on
  # where in the input the hole sat: these two used to give `nan` and `4.0`.
  let a = toNDArray(@[5.0, NaN, 1.0, 3.0])
  let b = toNDArray(@[NaN, 5.0, 1.0, 3.0])

  test "the ordering does not depend on where the hole was":
    check sortedArray(a).toSeq()[0 .. 2] == @[1.0, 3.0, 5.0]
    check sortedArray(b).toSeq()[0 .. 2] == @[1.0, 3.0, 5.0]
    check isNaN(sortedArray(a).toSeq()[3])
    check isNaN(sortedArray(b).toSeq()[3])

  test "NaN sorts last, and descending reverses the whole ordering":
    check isNaN(sortedArray(a, ascending = false).toSeq()[0])
    check sortedArray(a, ascending = false).toSeq()[1 .. 3] == @[5.0, 3.0, 1.0]
    check argsort(a).toSeq() == @[2, 3, 0, 1]      # the hole's index goes last

  test "the order statistics propagate":
    check isNaN(median(a))
    check isNaN(median(b))                          # the one that used to lie
    check isNaN(quantile(a, 0.25))
    check isNaN(percentile(a, 90.0))
    check isNaN(iqr(a))
    check isNaN(quantiles(a, @[0.0, 1.0])[0])

  test "the nan forms answer over what is there":
    check nanMedian(a) == 3.0
    check nanMedian(b) == 3.0
    check nanQuantile(a, 0.5) == median(toNDArray(@[1.0, 3.0, 5.0]))
    check nanQuantile(a, 0.0) == 1.0
    expect ValueError: discard nanMedian(full(@[3], NaN))
    expect ValueError: discard nanQuantile(full(@[3], NaN), 0.5)
    expect ValueError: discard nanQuantile(a, 1.5)

  test "a clean array is untouched by any of it":
    let clean = toNDArray(@[3.0, 1.0, 2.0])
    check sortedArray(clean).toSeq() == @[1.0, 2.0, 3.0]
    check nanMedian(clean) == median(clean)
    check nanQuantile(clean, 0.25) == quantile(clean, 0.25)
    check median(toNDArray(@[3, 1, 2])) == 2.0     # ints never see the branch

  test "uniqueCounts pairs each distinct value with its count":
    let (values, counts) = uniqueCounts(toNDArray(@[3, 1, 3, 1, 2, 3]))
    check values.toSeq() == @[1, 2, 3]
    check counts.toSeq() == @[2, 1, 3]
    let empty = uniqueCounts(newNDArray[int](0))
    check empty.values.size == 0 and empty.counts.size == 0
    let m = toNDArray(@[@[2, 1], @[2, 2]])    # flattened, as unique is
    check uniqueCounts(m).counts.toSeq() == @[1, 3]

  test "uniqueCounts counts every NaN into the one entry":
    let (values, counts) = uniqueCounts(toNDArray(@[3.0, NaN, 1.0, NaN, 3.0]))
    check values.size == 3 and values.toSeq()[2].isNaN
    check counts.toSeq() == @[1, 2, 2]

  test "unique keeps one NaN, at the end":
    let u = unique(toNDArray(@[3.0, NaN, 1.0, NaN, 3.0]))
    check u.size == 3
    check u.toSeq()[0 .. 1] == @[1.0, 3.0]
    check isNaN(u[2])
    check unique(full(@[4], NaN)).size == 1

suite "distributions of values":
  test "bincount":
    check bincount(toNDArray(@[0, 1, 1, 3])).toSeq() == @[1, 2, 0, 1]
    check bincount(toNDArray(@[0]), minLength = 3).size == 3
    expect ValueError: discard bincount(toNDArray(@[-1]))

  test "histogram counts every point exactly once":
    let a = toNDArray(@[0.0, 1.0, 2.0, 3.0, 4.0])
    let (counts, edges) = histogram(a, bins = 2)
    check counts.toSeq() == @[2, 3]        # the right edge is in the last bin
    check sum(counts) == a.size
    check edges.toSeq() == @[0.0, 2.0, 4.0]

  test "histogram of a constant array still has a bin":
    let (counts, _) = histogram(toNDArray(@[2.0, 2.0]), bins = 2)
    check sum(counts) == 2

  test "an explicit range drops what falls outside":
    let (counts, _) = histogram(toNDArray(@[0.0, 5.0, 10.0]), bins = 2,
                                range = some((0.0, 6.0)))
    check sum(counts) == 2

  test "a range is asked for, never inferred from a sentinel":
    # `(0.0, 0.0)` used to mean "no range given", so this interval was
    # unaskable: the call quietly binned over the data's own span instead
    let a = toNDArray(@[-1.0, 0.0, 1.0])
    let (counts, edges) = histogram(a, bins = 2, range = some((0.0, 0.0001)))
    check counts.toSeq() == @[1, 0]
    check edges[0] == 0.0
    expect ValueError: discard histogram(a, bins = 2, range = some((5.0, 0.0)))
    expect ValueError: discard histogram(a, bins = 2, range = some((3.0, 3.0)))

  test "a hole is not a value and lands in no bin":
    let a = toNDArray(@[1.0, NaN, 2.0, NaN, 3.0])
    let (counts, edges) = histogram(a, bins = 2)
    check sum(counts) == nanCount(a)           # the NaNs are not counted
    check edges.toSeq() == @[1.0, 2.0, 3.0]    # nor do they reach the range
    check not hasNaN(edges)
    let (byRange, _) = histogram(a, bins = 2, range = some((0.0, 4.0)))
    check sum(byRange) == 3
    expect ValueError: discard histogram(full(@[3], NaN), bins = 2)

  test "an infinity is a value but never a bin edge":
    # a derived `hi` of Inf makes width infinite and `lo + 0.0 * Inf` a NaN,
    # so every edge was unusable and every point landed in bin 0
    let a = toNDArray(@[0.0, 1.0, Inf])
    let (counts, edges) = histogram(a, bins = 2)
    check not hasNaN(edges)
    check edges.toSeq() == @[0.0, 0.5, 1.0]    # Inf stays out of the range
    check counts.toSeq() == @[1, 1]            # and then falls outside it
    let b = toNDArray(@[NegInf, 0.0, 1.0, Inf])
    check histogram(b, bins = 2)[1].toSeq() == @[0.0, 0.5, 1.0]
    # nothing finite to bin over, and a given range has to be finite too
    expect ValueError: discard histogram(toNDArray(@[Inf, NegInf]), bins = 2)
    expect ValueError: discard histogram(a, bins = 2, range = some((0.0, Inf)))
    expect ValueError: discard histogram(a, bins = 2, range = some((NegInf, 1.0)))

  test "a value on an edge lands in the bin that edge opens":
    # `floor((v - lo) / width)` and `lo + k * width` round differently, so
    # the bin index has to be checked against the edges it is reported with
    for i in 0 ..< 20:
      for bins in [3, 7, 10, 34]:
        let lo = 31.028874605464296 + 0.37 * float(i)
        let hi = lo + 9.128413426640564 + 0.11 * float(i)
        let r = some((lo, hi))
        let edges = histogram(toNDArray(@[lo]), bins = bins, range = r)[1]
        for k in 0 .. bins:
          let counts = histogram(toNDArray(@[edges[k]]), bins = bins, range = r)[0]
          check counts[min(k, bins - 1)] == 1

suite "searchsorted and interp":
  test "searchsorted matches numpy on both sides":
    let sortedValues = toNDArray(@[1.0, 2.0, 2.0, 3.0, NaN])
    let values = toNDArray(@[0.0, 2.0, 2.5, 3.0, 4.0, NaN])
    check searchsorted(sortedValues, values).toSeq() == @[0, 1, 3, 3, 4, 4]
    check searchsorted(sortedValues, values, Side.right).toSeq() ==
      @[0, 3, 3, 4, 4, 5]
    check searchsorted(sortedValues, 2.0) == 1
    check searchsorted(sortedValues, 2.0, right) == 3

  test "searchsorted keeps the shape of the values":
    let positions = searchsorted(toNDArray(@[1, 3, 5]),
                                 toNDArray(@[@[0, 3], @[4, 6]]))
    check positions.shape == @[2, 2]
    check positions.toSeq() == @[0, 1, 2, 3]

  test "searchsorted into nothing, and rejects a 2-d table":
    check searchsorted(zeros[float](0), 1.0) == 0
    expect ValueError: discard searchsorted(zeros[float](2, 2), 1.0)

  test "interp matches numpy":
    let xp = toNDArray(@[1.0, 2.0, 2.0, 3.0])
    let fp = toNDArray(@[10.0, 20.0, 30.0, 40.0])
    let x = toNDArray(@[0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    check interp(x, xp, fp).toSeq() ==
      @[10.0, 10.0, 15.0, 30.0, 35.0, 40.0, 40.0]
    check interp(toNDArray(@[NaN]), xp, fp)[0].isNaN

  test "interp takes left and right when given, NaN included":
    let xp = toNDArray(@[1.0, 2.0])
    let fp = toNDArray(@[10.0, 20.0])
    let ends = interp(toNDArray(@[0.0, 3.0]), xp, fp, left = some(NaN),
                      right = some(-1.0))
    check ends[0].isNaN
    check ends[1] == -1.0

  test "interp keeps the shape of x, and copes with one point and Inf":
    let x = toNDArray(@[@[0.5, 1.5]])
    let single = interp(x, toNDArray(@[1.0]), toNDArray(@[7.0]))
    check single.shape == @[1, 2]
    check single.toSeq() == @[7.0, 7.0]
    let infinite = interp(toNDArray(@[1.25, 2.75]), toNDArray(@[1.0, 2.0, 3.0]),
                          toNDArray(@[0.0, Inf, 1.0]))
    check infinite.toSeq() == @[Inf, Inf]

  test "interp rejects what it cannot use":
    let xp = toNDArray(@[1.0, 2.0])
    expect ValueError: discard interp(xp, xp, toNDArray(@[1.0]))
    expect ValueError: discard interp(xp, zeros[float](0), zeros[float](0))
    expect ValueError: discard interp(xp, toNDArray(@[2.0, 1.0]), xp)
    expect ValueError: discard interp(xp, toNDArray(@[NaN]), toNDArray(@[1.0]))
    expect ValueError: discard interp(xp, zeros[float](1, 2), zeros[float](1, 2))

suite "two-variable summaries":
  let x = toNDArray(@[1.0, 2.0, 3.0, 4.0])

  test "cov and corr":
    check abs(cov(x, x) - variance(x, ddof = 1)) < 1e-12
    check abs(corr(x, x) - 1.0) < 1e-12
    check abs(corr(x, x * -1.0) + 1.0) < 1e-12
    check corr(x, ones[float](4)).isNaN
    check corr(ones[float](4), x).isNaN
    check corr(x, toNDArray(@[1.0, NaN, 3.0, 4.0])).isNaN

  test "corr stays within [-1, 1] when rounding would carry it past":
    # Unclamped, this search reached 1.0000000000000009 (issue #2).
    randomize(1)
    for trial in 0 ..< 20000:
      let n = 3 + rand(50)
      var xs = newSeq[float](n)
      for i in 0 ..< n:
        xs[i] = rand(1000.0)
      let a = xs.toNDArray
      check corr(a, a * 3.0 + 1.0) <= 1.0
      check corr(a, a * -3.0 + 1.0) >= -1.0

  test "normalize and zscore":
    check normalize(x).toSeq() == @[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    check abs(mean(zscore(x))) < 1e-12
    check abs(std(zscore(x)) - 1.0) < 1e-12
    check normalize(ones[float](3)).toSeq() == @[0.0, 0.0, 0.0]
