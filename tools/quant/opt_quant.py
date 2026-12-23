"""Least-squares affine scale and bias, MLX affine gs64 format (3/4/5/6/8 bits).

MLX min-max pins the grid to the extremes of the group. Here, q and (s, b)
are refitted alternately, then each group keeps the better of the two
solutions: the squared error cannot increase, and the kernels do not change.
The scale s can be negative: only zero is degenerate.

Measured result: perplexity +1.7 % versus +2.9 % for min-max relative
to BF16, mlx-lm forward, 8160 tokens. This result describes the evaluated checkpoint,
not a guarantee for other weights. Conversion: convert_ls.py --help.
With no argument, stdlib self-test of the shared scalar fit; no MLX import.
"""
import math
import struct

BITS, GROUP = 4, 64
LEVELS = 2**BITS - 1

def _codes(mx, w, s, b, levels=LEVELS):
    safe = mx.where(s != 0, s, mx.array(1.0, mx.float32))
    return mx.where(s != 0, mx.clip(mx.round((w - b) / safe), 0, levels), mx.zeros_like(w))

def _bf16(mx, x):
    return x.astype(mx.bfloat16).astype(mx.float32)

def validate_weight(weight, columns):
    """Stdlib validation of a per-column importance; zero means the channel is ignored."""
    try:
        valid = len(weight) == columns and all(math.isfinite(v) and v >= 0 for v in weight)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError("importance: wrong length, negative or non-finite value")
    if not any(weight):
        raise ValueError("importance is entirely zero")


def pack_codes(mx, q, shape, bits):
    """MLX little-endian stream; 32 codes of 3/5 bits or 16 codes of 6 bits per block."""
    rows = math.prod(shape[:-1])
    if bits in (3, 5, 6):
        count = 32 // math.gcd(bits, 32)
        words_per_block = count * bits // 32
        q = q.astype(mx.uint32).reshape(rows, -1, count)
        words = []
        for word in range(words_per_block):
            value = mx.zeros(q.shape[:-1], mx.uint32)
            for i, shift in pack_terms(word, bits):
                value = value | (q[..., i] << shift if shift >= 0 else q[..., i] >> -shift)
            words.append(value)
        return mx.stack(words, axis=-1).reshape(*shape[:-1], shape[-1] * bits // 32)
    # Original 4/8-bit path kept, operations and order unchanged.
    per = 32 // bits
    q = q.astype(mx.uint32).reshape(rows, shape[-1] // per, per)
    shifts = mx.array([bits * i for i in range(per)], mx.uint32)
    return (q << shifts).sum(-1).astype(mx.uint32).reshape(*shape[:-1], shape[-1] // per)


def pack_terms(word, bits):
    count = 32 // math.gcd(bits, 32)
    return [(i, bits * i - 32 * word) for i in range(count)
            if -bits < bits * i - 32 * word < 32]


def blend_importance(mx, w, importance):
    """w: [rows, groups, 64]; sigma² covers the whole row."""
    sigma2 = (w * w).mean(axis=(-2, -1), keepdims=True)
    return importance * mx.sqrt(sigma2 + w * w)


def error_mass(x, weight=None, imatrix_blend=False):
    """Unnormalized mass to convert RMSE² back into the total fit error."""
    if weight is None:
        if imatrix_blend:
            raise ValueError("imatrix_blend requires a per-column importance")
        return x.size
    values = weight.tolist() if hasattr(weight, "tolist") else list(weight)
    validate_weight(values, x.shape[-1])
    if not imatrix_blend:
        return sum(values) * (x.size // x.shape[-1])
    import mlx.core as mx
    w = x.astype(mx.float32).reshape(-1, x.shape[-1] // GROUP, GROUP)
    importance = mx.array(values, mx.float32).reshape(1, -1, GROUP)
    return blend_importance(mx, w, importance).sum().item()


def fit(x, iters=8, bits=BITS, weight=None, imatrix_blend=False):
    """x: BF16 [..., cols]. Returns (packed u32 weights, bf16 scales, bf16 biases, rmse0, rmse1).

    weight: E[x²] per column, shared across rows and experts. The RMSEs are
    weighted and normalized by the sum of the importances if weight is given.
    imatrix_blend: multiplies the importance by sqrt(row_mean(w²) + w_ij²).
    The RMSEs then use the sum of the importances per element.
    rmse1 is recomputed by mx.dequantize on the packed output: it also validates the packing."""
    import mlx.core as mx

    shape = x.shape
    if not shape or shape[-1] % GROUP:
        raise ValueError("the last dimension must be a multiple of 64")
    rows = x.size // shape[-1]
    groups = shape[-1] // GROUP
    w = x.astype(mx.float32).reshape(rows, groups, GROUP)
    if bits not in (3, 4, 5, 6, 8):
        raise ValueError(f"unsupported width: {bits} bits (3, 4, 5, 6 or 8)")
    if imatrix_blend and weight is None:
        raise ValueError("imatrix_blend requires a per-column importance")
    importance = None
    if weight is not None:
        values = weight.tolist() if hasattr(weight, "tolist") else list(weight)
        validate_weight(values, shape[-1])
        # A global normalization improves conditioning without changing the norm.
        peak = max(values)
        importance = mx.array([v / peak for v in values], mx.float32).reshape(1, groups, GROUP)
        if imatrix_blend:
            importance = blend_importance(mx, w, importance)
    levels = 2**bits - 1
    w0, s0, b0 = mx.quantize(x, group_size=GROUP, bits=bits, mode="affine")
    s0f, b0f = s0.astype(mx.float32).reshape(rows, groups, 1), b0.astype(mx.float32).reshape(rows, groups, 1)
    s, b = s0f, b0f
    for _ in range(iters):
        q = _codes(mx, w, s, b, levels)
        if importance is None:
            n = float(GROUP)
            sq, sqq = q.sum(-1, keepdims=True), (q * q).sum(-1, keepdims=True)
            sw, sqw = w.sum(-1, keepdims=True), (q * w).sum(-1, keepdims=True)
        else:
            n = mx.maximum(importance.sum(-1, keepdims=True), 1e-30)
            sq = (importance * q).sum(-1, keepdims=True)
            sqq = (importance * q * q).sum(-1, keepdims=True)
            sw = (importance * w).sum(-1, keepdims=True)
            sqw = (importance * q * w).sum(-1, keepdims=True)
        det = n * sqq - sq * sq
        safe = mx.where(det > 0, det, mx.array(1.0, mx.float32))
        s1, b1 = least_squares(n, sq, sqq, sw, sqw, safe)
        ok = (det > 0) & (s1 != 0)
        s, b = mx.where(ok, s1, s), mx.where(ok, b1, b)
        mx.eval(s, b)
    s, b = _bf16(mx, s), _bf16(mx, b)
    q = _codes(mx, w, s, b, levels)
    q_ref = _codes(mx, w, s0f, b0f, levels)
    if importance is None:
        e1 = ((s * q + b - w) ** 2).sum(-1, keepdims=True)
        e0 = ((s0f * q_ref + b0f - w) ** 2).sum(-1, keepdims=True)
    else:
        e1 = (importance * (s * q + b - w) ** 2).sum(-1, keepdims=True)
        e0 = (importance * (s0f * q_ref + b0f - w) ** 2).sum(-1, keepdims=True)
    use = e1 < e0
    s, b, q = mx.where(use, s, s0f), mx.where(use, b, b0f), mx.where(use, q, q_ref)
    packed = pack_codes(mx, q, shape, bits)
    scales, biases = s.astype(mx.bfloat16).reshape(*s0.shape), b.astype(mx.bfloat16).reshape(*b0.shape)
    rmse0 = mx.sqrt(e0.mean() / GROUP)
    # Scales in f32: a bf16 result would add its own rounding to the measured error.
    back = mx.dequantize(packed, scales.astype(mx.float32), biases.astype(mx.float32),
                         group_size=GROUP, bits=bits, mode="affine")
    rmse1 = mx.sqrt(((back.reshape(w.shape) - w) ** 2).mean())
    if importance is not None:
        # The blend already covers all rows; zero rows have
        # zero mass and zero error, including for a zero tensor.
        denominator = mx.maximum(importance.sum() * (1 if imatrix_blend else rows), 1e-30)
        rmse0 = mx.sqrt(e0.sum() / denominator)
        rmse1 = mx.sqrt((importance * (back.reshape(w.shape) - w) ** 2).sum() / denominator)
    # The best group cannot do worse than min-max: otherwise the packing is wrong.
    if rmse1.item() > rmse0.item() * (1 + 1e-3):
        raise ValueError(f"inconsistent {bits}-bit packing : rmse {rmse1.item()} > {rmse0.item()}")
    return packed, scales, biases, rmse0, rmse1


def least_squares(n, sq, sqq, sw, sqw, denominator=None):
    """Scalar or MLX normal equations; the sign of the scale is kept."""
    det = n * sqq - sq * sq if denominator is None else denominator
    if denominator is None and det == 0:
        return None, None
    scale = (n * sqw - sq * sw) / det
    return scale, (sw - scale * sq) / n


def fit_group(weights, scale, bias, iters=8, weight=None, bits=BITS, imatrix_blend=False):
    """Stdlib scalar oracle for one group, starting from its initial affine grid.

    The tensor fit uses the same normal equations. This oracle also tests
    negative scales, the BF16 round trip and the fallback to min-max.
    """
    def codes(s, b):
        return [min(2**bits - 1, max(0, round((w - b) / s))) if s else 0 for w in weights]

    def bf16(value):
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    if weight is not None:
        validate_weight(weight, len(weights))
    importance = [1.0] * len(weights) if weight is None else weight
    if imatrix_blend:
        if weight is None:
            raise ValueError("imatrix_blend requires a per-column importance")
        sigma2 = sum(w*w for w in weights) / len(weights)
        importance = [a * math.sqrt(sigma2 + w*w) for a, w in zip(importance, weights)]
    s, b = scale, bias
    for _ in range(iters):
        q = codes(s, b)
        candidate, offset = least_squares(sum(importance),
            sum(a*v for a, v in zip(importance, q)),
            sum(a*v*v for a, v in zip(importance, q)),
            sum(a*w for a, w in zip(importance, weights)),
            sum(a*v*w for a, v, w in zip(importance, q, weights)))
        if candidate is not None and candidate != 0:
            s, b = candidate, offset
    s, b = bf16(s), bf16(b)
    q, q0 = codes(s, b), codes(scale, bias)
    e1 = sum(a*(s*v + b - w)**2 for a, v, w in zip(importance, q, weights))
    e0 = sum(a*(scale*v + bias - w)**2 for a, v, w in zip(importance, q0, weights))
    if e1 >= e0:
        s, b, q, e1 = scale, bias, q0, e0
    stream = sum(int(v) << (bits*i) for i, v in enumerate(q))
    packed = [(stream >> offset) & 0xffffffff for offset in range(0, len(q)*bits, 32)]
    mass = sum(importance) or 1.0
    return packed, s, b, math.sqrt(e0/mass), math.sqrt(e1/mass)


def _self_check():
    # Six-bit codes 5 and 10 straddle the two internal u32 boundaries.
    assert pack_terms(1, 6) == [(5, -2), (6, 4), (7, 10), (8, 16), (9, 22), (10, 28)]
    # Independent oracle: LE serialization, including codes straddling u32 words.
    for bits, count in ((3, 32), (5, 32), (6, 16)):
        maximum = (1 << bits) - 1
        for values in ([maximum]*count, [i & maximum for i in range(count)],
                       [(i*37+11) & maximum for i in range(count)]):
            nwords = bits * count // 32
            blob = sum(v << (bits*i) for i, v in enumerate(values)).to_bytes(4*nwords, "little")
            expected = struct.unpack("<" + "I"*nwords, blob)
            actual = []
            for word in range(nwords):
                value = 0
                for i, shift in pack_terms(word, bits):
                    value |= values[i] << shift if shift >= 0 else values[i] >> -shift
                actual.append(value & 0xffffffff)
            assert tuple(actual) == expected
    q = list(range(16)) * 4
    weights = [-0.5 * v + 4 for v in q]
    assert least_squares(64, sum(q), sum(v*v for v in q), sum(weights),
                         sum(v*w for v, w in zip(q, weights))) == (-0.5, 4)
    assert least_squares(64, 0, 0, 64, 0) == (None, None)
    packed, scale, bias, old, new = fit_group(weights, -0.52, 4.05)
    assert scale == -0.5 and bias == 4 and new == 0 and old > 0
    assert packed == [0x76543210, 0xfedcba98] * 4
    assert fit_group(weights, -0.5, 4)[1:] == (-0.5, 4, 0, 0)
    assert fit_group([2.0]*64, 0, 2) == ([0]*8, 0, 2, 0, 0)
    assert fit_group(weights, -0.5, 4, iters=0)[-1] == 0
    assert fit_group(weights, -0.52, 4.05) == fit_group(weights, -0.52, 4.05, weight=[1]*64)
    noisy = [math.sin(i) * 3 for i in range(63)] + [20]
    importance = [1]*63 + [0.0001]
    weighted = fit_group(noisy, 1.5, -3, weight=importance)
    assert weighted[-1] < weighted[-2]
    assert weighted[:3] != fit_group(noisy, 1.5, -3)[:3]
    assert fit_group([2.0]*64, 0, 2, weight=[1]+[0]*63)[-1] == 0
    for bits in (3, 4, 5, 6, 8):
        blended = fit_group(noisy, 23 / (2**bits - 1), -3, weight=importance,
                            bits=bits, imatrix_blend=True)
        sigma2 = sum(w*w for w in noisy) / 64
        expected_weight = [a * math.sqrt(sigma2 + w*w) for a, w in zip(importance, noisy)]
        assert blended == fit_group(noisy, 23 / (2**bits - 1), -3,
                                    weight=expected_weight, bits=bits)
        assert blended[-1] <= blended[-2]
    assert fit_group([0.0]*64, 0, 0, weight=[1]*64, imatrix_blend=True)[-1] == 0
    for bad in ([], [0]*64, [-1]*64, [math.nan]*64, [math.inf]*64, [[1]]*64):
        try:
            validate_weight(bad, 64)
            raise AssertionError("invalid importance accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    import pathlib
    import sys

    if len(sys.argv) == 1:
        _self_check()
        print("opt_quant: scalar self-test ok (MLX fit not run)")
    else:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from convert_ls import main
        main()
