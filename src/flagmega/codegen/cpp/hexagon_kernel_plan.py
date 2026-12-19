# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The kernel and layout of every Hexagon call, chosen when the program is generated.

Shapes, encodings and index expressions are all known here: one kernel is named per matrix product, and the layout of
every other call is evaluated once (``LAYOUTS``), so the template emits that kernel alone with its constants. A call no kernel covers keeps the portable scalar loops and is listed in ``hexagon_scalar_calls``:
a slow path is a property of the generated program, never of a run.
"""

from __future__ import annotations

import ast
import json
import operator
from functools import lru_cache

import numpy as np

PANEL_ROWS = 32
_ONE_SHARD = {"shard_x": 0, "shard_y": 0, "shard_index": 0}
# Up to this many rows a decode step runs its stateful and routed kernels row by row: the results of as many one-row
# steps, bit for bit. More rows are a prompt chunk, whose kernels take them together.
STEP_ROWS = 4
ENCODINGS = {"Q8_0": ("q8_0_", "", 34), "Q4_K": ("kq_", "ftt::quantized::encoding::q4_k, ", None),
             "Q5_K": ("kq_", "ftt::quantized::encoding::q5_k, ", None),
             "Q6_K": ("kq_", "ftt::quantized::encoding::q6_k, ", None)}

# (name, activation, tokens, whether the weight rows fill panels, entry of one matrix, entry of a GLU's two)
KERNELS = (
    ("hvx_row", "int16_block32", lambda m: m == 1, True, "rows", "rows_pair"),
    ("hvx_row_small", "int16_block32", lambda m: m == 1, False, "rows", None),
    ("hvx_rows", "int16_block32", lambda m: 2 <= m <= 64, True, "rows_m", "rows_pair_m"),
    ("hvx_rows_small", "int16_block32", lambda m: 2 <= m <= 64, False, "rows_m", None),
    ("hmx_rows", "fp16_hmx", lambda m: m > 1, True, "hmx_rows", "hmx_rows_glu"),
    ("hmx_rows_small", "fp16_hmx", lambda m: m > 1, False, "hmx_rows", None),
)


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
           ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_, ast.Invert: operator.invert}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
            ast.GtE: operator.ge}


def _reader(node):
    """A function of the names that computes ``node``: numbers, names, operators and ``tl.where``, nothing else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float)):
        return lambda names, value=node.value: value
    if isinstance(node, ast.Name):
        def read(names, name=node.id):
            try:
                return names[name]
            except KeyError:
                raise NameError(f"name '{name}' is not defined") from None
        return read
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        apply, left, right = _BINARY[type(node.op)], _reader(node.left), _reader(node.right)
        return lambda names: apply(left(names), right(names))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        apply, operand = _UNARY[type(node.op)], _reader(node.operand)
        return lambda names: apply(operand(names))
    if isinstance(node, ast.BoolOp):
        first, *rest = map(_reader, node.values)
        stop = isinstance(node.op, ast.Or)  # the truth value that ends the chain

        def chain(names):
            value = first(names)
            for part in rest:
                if bool(value) is stop:
                    return value
                value = part(names)
            return value
        return chain
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        first, rest = _reader(node.left), [(_COMPARE[type(op)], _reader(part)) for op, part in zip(node.ops, node.comparators)]

        def compare(names):
            left, result = first(names), True
            for at, (apply, part) in enumerate(rest):
                right = part(names)
                result = apply(left, right)
                if at + 1 < len(rest) and not result:
                    break
                left = right
            return result
        return compare
    if isinstance(node, ast.IfExp):
        test, then, other = _reader(node.test), _reader(node.body), _reader(node.orelse)
        return lambda names: then(names) if test(names) else other(names)
    if (isinstance(node, ast.Call) and not node.keywords and len(node.args) == 3 and isinstance(node.func, ast.Attribute)
            and node.func.attr == "where" and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl"):
        test, then, other = map(_reader, node.args)
        return lambda names: np.where(test(names), then(names), other(names))
    raise SyntaxError(f"'{ast.unparse(node)}' in an index expression")


@lru_cache(maxsize=1024)
def _index(expression: str):
    """The compiler's own index expression as a function of its names."""
    return _reader(ast.parse(expression, mode="eval").body)


def _value(expression, row: int, column: int) -> int:
    names = {"linear_row": row, "native_m": row, "local_n_offsets": column, "interleaved_m": row,
             "interleaved_offsets": column, **_ONE_SHARD}
    return int(_index(str(expression))(names))


def _dense(expression, rows: int, columns: int, row_stride=None, step: int = 1):
    """The (base, row stride) of ``base + row * stride + column * step``, or None when the expression is anything else."""
    base = _value(expression, 0, 0)
    stride = _value(expression, 1, 0) - base if rows > 1 else (row_stride or columns * step)
    for row in {0, rows - 1}:
        if any(_value(expression, row, column) != base + row * stride + column * step for column in range(columns)):
            return None
    return base, stride


def plan_product(call) -> tuple[dict | None, str]:
    """(plan, "") of a product, or (None, the reason it has no kernel)."""
    glu = call["family"] == "matmul_glu"
    encoding = ENCODINGS.get(call.get("weight_encoding"))
    tokens, rows, width = call.get("local_m", 1), call.get("local_n_capacity"), call.get("k")
    if encoding is None:
        return None, f"weights of encoding {call.get('weight_encoding')}"
    if not all(isinstance(value, int) and value > 0 for value in (tokens, rows, width)):
        return None, "a shape that is not constant"
    prefix, argument, block_bytes = encoding
    try:
        active = f"local_n_offsets < ({call['active_n']})" if glu else call["n_mask"]
        if not all(_value(active, row, column) for row in {0, tokens - 1} for column in range(rows)):
            return None, "rows that are not all active"
        destination = _dense(call["destination_offset"], tokens, rows)
        if destination is None:
            return None, "results that are not dense rows"
        if tokens == 1 and destination[0] != 0:
            return None, "results with an offset"
        offsets = [call["weight_row_offset"]] + ([call["up_weight_row_offset"]] if glu else [])
        if block_bytes and any(_dense(offset, 1, rows, step=width // 32 * block_bytes) is None for offset in offsets):
            return None, "weight rows that are not one matrix"
    except (KeyError, NameError, SyntaxError, TypeError, ZeroDivisionError) as error:
        return None, f"an index expression the plan cannot evaluate ({error})"
    panels = rows % PANEL_ROWS == 0
    for name, activation, takes, whole_panels, single, pair in KERNELS:
        entry = pair if glu else single
        if (entry is None or activation != call.get("activation_quantization") or not takes(tokens)
                or panels != whole_panels):
            continue
        if width % (64 if panels else 128) or (not panels and (rows > PANEL_ROWS or not block_bytes)):
            return None, f"a width of {width} for {rows} rows"
        if glu and activation == "int16_block32" and destination[1] != rows:
            return None, "a GLU whose result rows have gaps"
        return {"name": name, "entry": f"{prefix}{entry}", "arguments": f"{argument}{width}" + (f", {tokens}" if tokens > 1 else ""),
                "base": destination[0], "stride": destination[1]}, ""
    return None, f"{tokens} rows of {call.get('activation_quantization')} activations by {rows} weight rows"


def plan_interleaved(call) -> tuple[dict | None, str]:
    """As plan_product, for a projection whose 32-column blocks go to one of two results.

    ``blocks`` names each block's (result, offset in row 0); every later row lies ``stride`` further.
    """
    encoding = ENCODINGS.get(call.get("weight_encoding"))
    tokens, rows, width = call.get("local_m", 1), call.get("local_n_capacity"), call.get("k")
    if encoding is None:
        return None, f"weights of encoding {call.get('weight_encoding')}"
    if not all(isinstance(value, int) and value > 0 for value in (tokens, rows, width)):
        return None, "a shape that is not constant"
    if rows % PANEL_ROWS or width % 64:
        return None, f"a width of {width} for {rows} rows"
    activation = call.get("activation_quantization")
    entry = {"int16_block32": "rows" if tokens == 1 else "rows_m" if tokens <= 64 else None,
             "fp16_hmx": "hmx_rows" if tokens > 1 else None}.get(activation)
    if entry is None:
        return None, f"{tokens} rows of {activation} activations by {rows} weight rows"

    def at(row, column):
        field = 0 if _value(call["field"], row, column) == 0 else 1
        return field, _value(call[f"destination_{field}_offset"], row, column)

    try:
        blocks = [at(0, column) for column in range(0, rows, PANEL_ROWS)]
        stride = at(1, 0)[1] - blocks[0][1] if tokens > 1 else 0
        for row in {0, tokens - 1}:
            for column in range(rows):
                field, offset = blocks[column // PANEL_ROWS]
                if (not _value(call["n_mask"], row, column)
                        or at(row, column) != (field, offset + row * stride + column % PANEL_ROWS)):
                    return None, "results that are not dense blocks"
    except (KeyError, NameError, SyntaxError, TypeError, ZeroDivisionError) as error:
        return None, f"an index expression the plan cannot evaluate ({error})"
    prefix, argument, _ = encoding
    return {"name": f"{'hmx' if activation == 'fp16_hmx' else 'hvx'}_interleaved", "entry": f"{prefix}{entry}",
            "arguments": f"{argument}{width}" + (f", {tokens}" if tokens > 1 else ""),
            "blocks": blocks, "stride": stride}, ""


@lru_cache(maxsize=1024)
def _runs_from(expression: str, name: str, count: int) -> bool:
    """Whether ``expression`` is its value at 0 plus ``name``, for every ``name`` below ``count``."""
    if expression == name:
        return True
    index = np.arange(count, dtype=np.int64)
    values = _index(expression)({name: index, **_ONE_SHARD})
    return bool(np.array_equal(values, index + int(np.broadcast_to(values, count)[0])))


@lru_cache(maxsize=1024)
def _always(expression: str, name: str, count: int) -> bool:
    """Whether ``expression`` holds for every ``name`` below ``count``."""
    if expression == "True":
        return True
    index = np.arange(count, dtype=np.int64)
    return bool(np.all(_index(expression)({name: index, **_ONE_SHARD})))


def plan_elementwise(call) -> str:
    """"" when every element is active and each operand is one run of values, or the reason it is not."""
    name, count = "local_offsets", call.get("local_capacity")
    if not isinstance(count, int) or count <= 0:
        return "a shape that is not constant"
    binary = call.get("variant") in ("add", "mul", "div")
    try:
        for field in ("active", "lhs_read_active") + (("rhs_read_active",) if binary else ()):
            if not _always(str(call.get(field, "True")), name, count):
                return f"elements that are not all active ({field})"
        for field in ("lhs_offset", "result_offset") + (("rhs_offset",) if binary else ()):
            if not _runs_from(str(call[field]), name, count):
                return f"values that are not one run ({field})"
    except (KeyError, NameError, SyntaxError, TypeError, ValueError, ZeroDivisionError) as error:
        return f"an index expression the plan cannot evaluate ({error})"
    return ""


class _ZeroWhenUnknown(dict):
    """Names known only when the program runs (cache block, layer) count as 0: the distances do not depend on them."""

    def __missing__(self, name):
        return 0


def _over(expression, count: int, **names):
    """``expression`` for ``count`` index tuples (arrays or numbers), as an array."""
    value = _index(str(expression))({**names, **_ONE_SHARD})
    return np.broadcast_to(np.asarray(value), count)


def _plan_norm_stats(call):
    rows, columns = call["outer_capacity"], call["reduction_capacity"]
    if "norm_outer_index" in str(call["source"]):
        return None, "rows of more than one buffer"
    row = np.arange(rows, dtype=np.int64)
    source = [int(_over(call["source_offset"], 1, norm_outer_index=at, norm_reduction_offsets=0)[0]) for at in (0, min(1, rows - 1))]
    base, stride = source[0], source[1] - source[0] if rows > 1 else columns
    if not all(_over(call[field], rows, norm_outer_index=row).all() for field in ("outer_active", "writer_active")):
        return None, "rows that are not all active"
    grid_row, grid_column = np.repeat(row, columns), np.tile(np.arange(columns, dtype=np.int64), rows)
    names = {"norm_outer_index": grid_row, "norm_reduction_offsets": grid_column}
    if not _over(call["source_active"], rows * columns, **names).all():
        return None, "elements that are not all active"
    if not np.array_equal(_over(call["source_offset"], rows * columns, **names), base + grid_row * stride + grid_column):
        return None, "rows that are not dense"
    results = []
    for offset in call["result_offsets"][:2 if call.get("use_mean") else 1]:
        at = _over(offset, rows, norm_outer_index=row)
        step = int(at[1] - at[0]) if rows > 1 else 1
        if not np.array_equal(at, at[0] + row * step):
            return None, "results at no fixed distance"
        results.append((int(at[0]), step))
    return {"base": base, "stride": stride, "results": results}, ""


def _plan_norm_apply(call):
    count, columns = call["local_capacity"], call["normalization_size"]
    if count % columns or call.get("round_before_scale"):
        return None, "rows that are not whole"
    at = np.arange(count, dtype=np.int64)
    names = {"norm_apply_local_offsets": at}
    if not all(_over(call[field], count, **names).all() for field in ("active", "writer_active")):
        return None, "elements that are not all active"
    for field, expected in (("source_offset", at), ("result_offset", at), ("scale_offset", at % columns),
                            ("bias_offset", at % columns)):
        if not np.array_equal(_over(call[field], count, **names), expected):
            return None, f"values that are not dense rows ({field})"
    linear = True
    for field in ("stats_square_sum_offset",) + (("stats_sum_offset",) if call.get("use_mean") else ()):
        values = _over(call[field], count, **names)
        if not np.array_equal(values, values[at // columns * columns]):
            return None, "statistics that change within a row"
        linear = linear and np.array_equal(values[::columns], np.arange(count // columns))
    return {"stats_by_row": bool(linear)}, ""


def _run_length(steps) -> int:
    """How many leading entries of ``steps`` hold."""
    return len(steps) if steps.all() else int(np.argmin(steps))


def _plan_broadcast(call):
    count = call["capacity"]
    at = np.arange(count, dtype=np.int64)
    if not all(_over(call[field], count, _fm_offsets=at).all() for field in ("active", "writer_active")):
        return None, "elements that are not all active"
    target, source = (_over(call[field], count, _fm_offsets=at) for field in ("result_offset", "source_offset"))
    if not np.array_equal(target, target[0] + at):
        return None, "results that are not one run"
    plan = {"source": int(source[0]), "result": int(target[0])}
    splat = _run_length(source == source[0])
    if splat % 32 == 0 and count % splat == 0 and np.array_equal(source, source[0] + at // splat):
        return {**plan, "mode": 1, "width": splat, "repeats": 1, "stride": 0}, ""
    width = _run_length(source == source[0] + at)
    if width % 32 == 0 and count % width == 0:
        starts = source[::width]
        repeats = _run_length(starts == starts[0])
        if len(starts) % repeats == 0:
            stride = int(starts[repeats] - starts[0]) if len(starts) > repeats else 0
            if np.array_equal(source, source[0] + at // width // repeats * stride + at % width):
                return {**plan, "mode": 2, "width": width, "repeats": repeats, "stride": stride}, ""
    return None, "a source that neither splats nor repeats whole vectors"


def _plan_row_sums(call, row, base):
    """Sums along dense rows: 32 rows at a time, one lane each."""
    rows, terms = call["rows"], call["capacity"]
    if terms % 32:
        return None, "a shape that is not whole vectors"
    stride = int(_over(call["source_offset"], 1, _fm_row=1, _fm_offsets=0)[0]) - base if rows > 1 else terms
    target = _over(call["result_offset"], rows, _fm_row=row)
    if (not np.array_equal(target, target[0] + row)
            or not all(_over(call[field], rows, _fm_row=row).all() for field in ("outer_active", "writer_active"))):
        return None, "results that are not one run"
    grid_row, grid_term = np.repeat(row, terms), np.tile(np.arange(terms, dtype=np.int64), rows)
    names = {"_fm_row": grid_row, "_fm_offsets": grid_term}
    if (not _over(call["active"], rows * terms, **names).all()
            or not np.array_equal(_over(call["source_offset"], rows * terms, **names), base + grid_row * stride + grid_term)):
        return None, "terms that are not dense rows"
    return {"source": base, "result": int(target[0]), "stride": stride, "mode": 2}, ""


def _plan_reduce_sum(call):
    rows, terms = call["rows"], call["capacity"]
    row = np.arange(rows, dtype=np.int64)
    base, step = (int(_over(call["source_offset"], 1, _fm_row=0, _fm_offsets=term)[0]) for term in (0, 1))
    step -= base
    if step == 1:
        return _plan_row_sums(call, row, base)
    if step < 32 or step % 32 or rows % step:
        return None, "terms that are not whole vectors apart"
    target = _over(call["result_offset"], rows, _fm_row=row)
    if (not np.array_equal(target, target[0] + row)
            or not all(_over(call[field], rows, _fm_row=row).all() for field in ("outer_active", "writer_active"))):
        return None, "results that are not one run"
    for term in range(terms):
        names = {"_fm_row": row, "_fm_offsets": term}
        if (not _over(call["active"], rows, **names).all()
                or not np.array_equal(_over(call["source_offset"], rows, **names),
                                      base + row // step * (terms * step) + term * step + row % step)):
            return None, "terms that are not dense rows"
    return {"source": base, "result": int(target[0]), "step": step, "mode": 1}, ""


def _plan_combine(call):
    count, columns = call["local_capacity"], call["head_dim"]
    if count % columns:
        return None, "rows that are not whole"
    at = np.arange(count, dtype=np.int64)
    names = {"attention_output_offsets": at, "attention_part": 0}
    if not all(_over(call[field], count, **names).all() for field in ("active", "writer_active")):
        return None, "elements that are not all active"
    result = _over(call["result_offset"], count, **names)
    total, values = (_over(call[f"{field}_owner"], count, **names) * call[f"{field}_owner_stride"]
                     + _over(call[f"{field}_offset"], count, **names) for field in ("partial_sum", "partial_accumulator"))
    if not (np.array_equal(result, result[0] + at) and np.array_equal(values, values[0] + at)
            and np.array_equal(total, total[0] + at // columns)):
        return None, "values that are not dense rows"
    return {"result": int(result[0]), "sum": int(total[0]), "accumulator": int(values[0])}, ""


def _plan_attention(call):
    count, heads = call["local_capacity"], call["num_query_heads"]
    state = np.arange(count, dtype=np.int64)
    names = {"attention_state_offsets": state}
    if (not _over(call["active"], count, **names).all()
            or not np.array_equal(_over(call["head"], count, **names), state % heads)
            or not np.array_equal(_over(call["query_token"], count, **names), state // heads)):
        return None, "query rows that are not token by token, head by head"
    return {}, ""


def _plan_rotary(call):
    count, columns = call["local_capacity"], call["head_dim"]
    at = np.arange(count, dtype=np.int64)
    names = {"rotary_offsets": at}
    if count % columns or not all(_over(call[field], count, **names).all()
                                  for field in ("active", "cosine_writer_active", "sine_writer_active")):
        return None, "a table that is not whole"
    for field, expected in (("dimension_coordinate", at % columns), ("token_coordinate", at // columns),
                            ("cosine_offset", at), ("sine_offset", at)):
        if not np.array_equal(_over(call[field], count, **names), expected):
            return None, f"a table that is not dense ({field})"
    return {}, ""


def _token_rows(expression, tokens: int, columns: int, token: tuple[str, ...], column: tuple[str, ...]):
    """(value at 0, distance of two token rows) when every row is dense, or None."""
    grid_token, grid_column = np.repeat(np.arange(tokens), columns), np.tile(np.arange(columns), tokens)
    at = _over(expression, tokens * columns, **dict.fromkeys(token, grid_token), **dict.fromkeys(column, grid_column))
    stride = int(at[columns] - at[0]) if tokens > 1 else columns
    return (int(at[0]), stride) if np.array_equal(at, at[0] + grid_token * stride + grid_column) else None


def _plan_gdn(call):
    tokens, count = call.get("tokens", 1), call["local_capacity"]
    value = np.arange(count, dtype=np.int64)
    names = {"local_values": value}
    if (count != call["value_heads"] * call["value_dim"] or not _over(call["writer_active"], count, **names).all()
            or not (value < _over(call["active_values"], count, **names)).all()
            or not np.array_equal(_over(call["global_value"], count, **names), value)):
        return None, "a state that is not whole"
    z, result = (_token_rows(call[field], tokens, count, ("gdn_token", "recurrent_token"), ("local_values", "global_value"))
                 for field in ("z_offset", "result_offset"))
    if z is None or result is None or z[1] != result[1] or result[0] or (tokens == 1 and z[0]):
        return None, "output rows that are not dense"
    if tokens > 1:
        token = np.arange(tokens, dtype=np.int64)
        qkv, core = (_over(call[field], tokens, gdn_token=token) for field in ("qkv_token_offset", "result_token_offset"))
        if not np.array_equal(qkv, token * int(qkv[1])) or qkv[0] or not np.array_equal(core, token * result[1]):
            return None, "token rows at no fixed distance"
    return {"stride": result[1]}, ""


def _plan_convolution(call):
    tokens, count = call["tokens"], call["local_capacity"]
    channel = np.arange(count, dtype=np.int64)
    names = {"local_channels": channel, "token_index": 0}
    weight = _over(call["weight_offset"], count, **names)
    if (not _over(call["writer_active"], count, **names).all()
            or not (channel < _over(call["active_channels"], count, **names)).all()
            or not np.array_equal(_over(call["global_channel"], count, **names), channel)
            or not np.array_equal(weight, weight[0] + channel * int(weight[1] - weight[0]))):
        return None, "channels that are not all computed in order"
    for field in ("source_offset", "result_offset"):
        rows = _token_rows(call[field], tokens, count, ("token_index",), ("local_channels",))
        if rows is None or rows[0]:
            return None, f"rows that are not dense ({field})"
    return {}, ""


def _plan_experts(call):
    token = np.arange(call["tokens"], dtype=np.int64)
    for field in ("value_row", "shared_row"):
        if not np.array_equal(_over(call[field], len(token), ftt_token=token), token * call["hidden"]):
            return None, f"rows that are not dense ({field})"
    return {}, ""


def _plan_qkv_head(call, head, prefix: str, tokens: int):
    """Query or key rows: dense, normalized and rotated the same way in every row."""
    rows, columns, rotary = head["outer_capacity"], head["head_dim"], head.get("rotary_dim") or head["head_dim"]
    if head.get("use_mean") or head.get("round_before_scale") or head["apply_capacity"] != columns or rows % tokens:
        return None, "a normalization without a vector kernel"
    row = np.arange(rows, dtype=np.int64)
    grid_row, at = np.repeat(row, columns), np.tile(np.arange(columns, dtype=np.int64), rows)
    size, per_token = rows * columns, rows // tokens
    partner = np.where(at >= rotary, at, np.where(at < rotary // 2, at + rotary // 2, at - rotary // 2))

    def over(field, **known):
        return _over(head[field], size, **{f"{prefix}_outer_index": grid_row, f"{prefix}_element_offsets": at}, **known)

    for field in ("compute_active", "stats_active"):
        if not _over(head[field], rows, **{f"{prefix}_outer_index": row}).all():
            return None, f"rows that are not all active ({field})"
    for field in ("apply_active", "writer_active") + (("output_active",) if "output_offset" in head else ()):
        if not over(field).all():
            return None, f"elements that are not all active ({field})"
    source, cosine = over("input_offset"), over("cosine_offset")
    stats = _over(head["stats_square_sum_offset"], rows, **{f"{prefix}_outer_index": row})
    step = int(cosine[per_token * columns] - cosine[0]) if tokens > 1 else 0
    rotated = at < rotary
    angle = cosine[0] + grid_row // per_token * step + at
    expected = [("input_offset", source, source[0] + grid_row * columns + at), ("dimension", over("dimension"), at),
                ("partner_offset", over("partner_offset"), source[0] + grid_row * columns + partner),
                ("scale_offset", over("scale_offset"), at), ("bias_offset", over("bias_offset"), at),
                ("partner_scale_offset", over("partner_scale_offset"), partner),
                ("partner_bias_offset", over("partner_bias_offset"), partner),
                ("cosine_offset", cosine[rotated], angle[rotated]),
                ("sine_offset", over("sine_offset")[rotated], angle[rotated]),
                ("stats_square_sum_offset", stats, stats[0] + row)]
    plan = {"input": int(source[0]), "stats": int(stats[0]), "cosine": int(cosine[0]), "cosine_rows": per_token,
            "cosine_step": step, "output": 0}
    if "output_offset" in head:
        output = over("output_offset")
        plan["output"] = int(output[0])
        expected.append(("output_offset", output, output[0] + grid_row * columns + at))
    else:
        heads = call["num_kv_heads"]
        cache = _over_cache(head["cache_offset"], size, **{f"{prefix}_outer_index": grid_row, f"{prefix}_element_offsets": at})
        names = {f"{prefix}_outer_index": row}
        expected += [("cache_offset", cache, cache[grid_row * columns] + at),
                     ("cache_token", _over(head["cache_token"], rows, **names), row // heads),
                     ("k_cache_head", _over(call["k_cache_head"], rows, **names), row % heads)]
    for field, values, dense in expected:
        if not np.array_equal(values, dense):
            return None, f"rows that are not dense ({field})"
    return plan, ""


def _over_cache(expression, count: int, **names):
    value = _index(str(expression))(_ZeroWhenUnknown(names, **_ONE_SHARD))
    return np.broadcast_to(np.asarray(value), count)


def _plan_qkv(call):
    tokens, heads, columns, value = call["num_tokens"], call["num_kv_heads"], call["v_head_dim"], call["v"]
    plan = {}
    for name in ("q", "k"):
        plan[name], reason = _plan_qkv_head(call, call[name], f"qkv_{name}", tokens)
        if reason:
            return None, f"{name}: {reason}"
    if any(plan["q"][field] != plan["k"][field] for field in ("cosine", "cosine_step")):
        return None, "query and key rows that rotate differently"
    count = value["capacity"]
    at = np.arange(count, dtype=np.int64)
    names = {"qkv_v_offsets": at}
    if columns % 64 or count != tokens * heads * columns:
        return None, "v: a shape that is not whole vectors"
    if not all(_over(value[field], count, **names).all() for field in ("active", "compute_active", "writer_active")):
        return None, "v: elements that are not all active"
    source, cache = _over(value["input_offset"], count, **names), _over_cache(value["cache_offset"], count, **names)
    if not (np.array_equal(source, source[0] + at) and np.array_equal(cache, cache[at // 64 * 64] + at % 64)
            and np.array_equal(_over(value["cache_token"], count, **names), at // (heads * columns))
            and np.array_equal(_over(call["v_cache_head"], count, **names), at // columns % heads)
            and np.array_equal(_over(call["v_cache_dim"], count, **names), at % columns)):
        return None, "v: rows that are not dense"
    return {**plan, "v": {"input": int(source[0])}}, ""


# family: (variant or None for all, planner, whether the template has a vector kernel for the call)
LAYOUTS = {
    "norm_stats": ("local", _plan_norm_stats, lambda call: call["reduction_capacity"] % 32 == 0),
    "norm_apply": ("local", _plan_norm_apply, lambda call: True),
    "broadcast_to": ("local", _plan_broadcast, lambda call: call.get("source") is not None and call["capacity"] % 32 == 0),
    "reduce_sum": ("local", _plan_reduce_sum, lambda call: (call.get("source") is not None and not call.get("identity")
                                                          and call["capacity"] >= 2)),
    "paged_attention_combine": (None, _plan_combine, lambda call: call["context_shards"] == 1),
    "paged_attention_partial": (None, _plan_attention, lambda call: call["context_shards"] == 1),
    "rotary_embedding": (None, _plan_rotary, lambda call: not call.get("cache_table")),
    "gdn_recurrent": ("persistent", _plan_gdn, lambda call: True),
    "gdn_convolution": ("persistent", _plan_convolution, lambda call: call["history"] > 0),
    "qkv_rope_with_cache": ("decode", _plan_qkv, lambda call: True),
    "routed_experts": ("hvx", _plan_experts, lambda call: True),
}


_LAYOUT_SUFFIXES = ("_offset", "_offsets", "active", "capacity", "_size", "_coordinate", "_owner", "_stride", "_row", "_dim")
_LAYOUT_FIELDS = ("rows", "use_mean", "round_before_scale", "identity", "tokens", "hidden", "history", "context_shards", "head",
                  "query_token", "num_query_heads", "value_heads", "active_values", "global_value", "active_channels",
                  "global_channel", "cache_table",
                  "dimension", "cache_token", "k_cache_head", "v_cache_head", "num_tokens", "num_kv_heads")


def plan_layout(call) -> tuple[dict | None, str]:
    """(the constants of the call's vector kernel, "") or (None, the reason it runs the scalar loop)."""
    # The layers of a model repeat the same shapes: one evaluation each.
    def relevant(mapping):
        return {key: value for key, value in mapping.items() if key.endswith(_LAYOUT_SUFFIXES) or key in _LAYOUT_FIELDS}

    fields = {**relevant(call), **{name: relevant(call[name]) for name in "qkv" if isinstance(call.get(name), dict)}}
    moving = "norm_outer_index" in str(call.get("source"))
    return _layout_of(call["family"], json.dumps({**fields, "source": None if call.get("source") is None
                                                  else "norm_outer_index" if moving else "buffer"}, sort_keys=True))


@lru_cache(maxsize=1024)
def _layout_of(family: str, fields: str) -> tuple[dict | None, str]:
    call = json.loads(fields)
    _, planner, vector = LAYOUTS[family]
    try:
        return planner(call) if vector(call) else (None, "a shape that is not whole vectors")
    except (KeyError, NameError, SyntaxError, TypeError, ValueError, ZeroDivisionError) as error:
        return None, f"an index expression the plan cannot evaluate ({error})"


def plan_hexagon_kernels(descriptor: dict) -> None:
    """Name the kernel of every product in ``hexagon_kernel``, mark the elementwise calls over plain runs of values
    ``hexagon_dense`` and give the calls of LAYOUTS their constants in ``hexagon_layout``; list the calls left without."""
    scalar, calls = [], []
    stepped = ("gdn_convolution", "gdn_recurrent", "paged_attention_partial", "routed_experts")
    for call in descriptor.get("render_calls", ()):
        if call.get("family") in ("block_fp8", "matmul_glu", "interleaved_projection") and call.get("variant") == "simt":
            plan, reason = (plan_interleaved if call["family"] == "interleaved_projection" else plan_product)(call)
            call = {**call, "hexagon_kernel": plan} if plan else call
            if plan is None:
                scalar.append({"call": call.get("symbol"), "reason": reason})
        if call.get("family") == "elementwise":
            reason = plan_elementwise(call)
            if reason:
                scalar.append({"call": call.get("symbol"), "reason": reason})
            else:
                call = {**call, "hexagon_dense": True}
        if call.get("family") in LAYOUTS and LAYOUTS[call["family"]][0] in (None, call.get("variant")):
            plan, reason = plan_layout(call)
            if plan is None:
                scalar.append({"call": call.get("symbol"), "reason": reason})
            else:
                call = {**call, "hexagon_layout": plan}
        rows = call.get("tokens", 1)
        if call.get("family") == "paged_attention_partial" and call.get("context_shards") == 1:
            rows = call["local_capacity"] // call["num_query_heads"]
        if call.get("family") in stepped and 1 < rows <= STEP_ROWS:
            call = {**call, "row_steps": True}
        calls.append(call)
    descriptor["render_calls"] = calls
    descriptor["hexagon_scalar_calls"] = scalar


__all__ = ["plan_elementwise", "plan_hexagon_kernels", "plan_interleaved", "plan_layout", "plan_product"]
