"""A small stand-in for MongoDB that runs read-only queries on the local copies
in database/mongodb/. For studying practice questions without Atlas; published
scores still come from Atlas.

Check it against saved Atlas results:

    python -m nl2mongo.evaluation.offline_mongo reference
    python -m nl2mongo.evaluation.offline_mongo <..._execution_results.json>

It raises Unsupported instead of guessing when it meets something it does not know.
"""

import contextlib
import functools
import io
import json
import re
import sys
from datetime import datetime

from nl2mongo.paths import ROOT

DUMPS = ROOT / "database" / "mongodb"


class Unsupported(Exception):
    pass


class QueryError(Exception):
    """MongoDB itself would refuse this query."""


class Missing:
    def __repr__(self):
        return "MISSING"


MISSING = Missing()


@functools.lru_cache(maxsize=4)
def _load(database: str) -> dict:
    folder = DUMPS / database
    out = {}
    for f in folder.glob("*.json"):
        rows = json.loads(f.read_text(encoding="utf-8"))
        # car_1 has a collection really called "model_list.json"
        name = f.name if f.name == "model_list.json" else f.name.removesuffix(".json")
        out[name] = [{"_id": r.pop("_id", f"oid{i:08d}"), **r} for i, r in enumerate(rows)]
    return out


# ------------------------------------------------------------- values

def _rank(v):
    if v is MISSING:
        return 0
    if v is None:
        return 1
    if isinstance(v, bool):
        return 6
    if isinstance(v, (int, float)):
        return 2
    if isinstance(v, str):
        return 3
    if isinstance(v, dict):
        return 4
    if isinstance(v, (list, tuple)):
        return 5
    if isinstance(v, datetime):
        return 7
    raise Unsupported(type(v).__name__)


def _key(v):
    """Sort key following MongoDB's order of types."""
    r = _rank(v)
    if r in (0, 1):
        return (r,)
    if r == 4:
        return (r, tuple((_rank(x), k, _key(x)) for k, x in v.items()))
    if r == 5:
        return (r, tuple(_key(x) for x in v))
    return (r, v)


def _get(doc, path):
    """Value at a dotted path, with arrays spread the way expressions do."""
    head, _, rest = path.partition(".")
    if isinstance(doc, list):
        vals = [_get(d, path) for d in doc if isinstance(d, dict)]
        return [v for v in vals if v is not MISSING]
    if not isinstance(doc, dict) or head not in doc:
        return MISSING
    return _get(doc[head], rest) if rest else doc[head]


def _candidates(doc, path):
    """Every value a filter on this path looks at."""
    head, _, rest = path.partition(".")
    if isinstance(doc, list):
        out = [v for d in doc if isinstance(d, dict) for v in _candidates(d, path)]
        if head.isdigit() and int(head) < len(doc):
            out += _candidates(doc[int(head)], rest) if rest else [doc[int(head)]]
        return out
    if not isinstance(doc, dict) or head not in doc:
        return [MISSING]
    if rest:
        return _candidates(doc[head], rest)
    v = doc[head]
    return [v, *v] if isinstance(v, list) else [v]


# ------------------------------------------------------------- filters

def _same(a, b):
    if b is None:
        return a is None or a is MISSING
    return a is not MISSING and _key(a) == _key(b)


def _regex(pattern, options=""):
    flags = sum({"i": re.I, "m": re.M, "s": re.S, "x": re.X}.get(o, 0) for o in options or "")
    return re.compile(pattern, flags)


def _test(vals, op, arg, spec):
    if op == "$eq":
        return any(_same(v, arg) for v in vals)
    if op == "$ne":
        return not _test(vals, "$eq", arg, spec)
    if op in ("$gt", "$gte", "$lt", "$lte"):
        cmp = {"$gt": lambda a, b: a > b, "$gte": lambda a, b: a >= b,
               "$lt": lambda a, b: a < b, "$lte": lambda a, b: a <= b}[op]
        return any(v is not MISSING and _rank(v) == _rank(arg) and cmp(_key(v), _key(arg)) for v in vals)
    if op == "$in":
        if not isinstance(arg, list):
            raise QueryError("$in needs an array")
        return any(_same(v, a) for v in vals for a in arg)
    if op == "$nin":
        return not _test(vals, "$in", arg, spec)
    if op == "$regex":
        rx = _regex(arg, spec.get("$options"))
        return any(isinstance(v, str) and rx.search(v) for v in vals)
    if op == "$options":
        return True
    if op == "$exists":
        return any(v is not MISSING for v in vals) == bool(arg)
    if op == "$not":
        if not isinstance(arg, dict):
            raise QueryError("$not needs a document")
        return not all(_test(vals, o, a, arg) for o, a in arg.items())
    if op == "$size":
        if not isinstance(arg, int):
            raise QueryError("$size must be a whole number")
        return any(isinstance(v, list) and len(v) == arg for v in vals[:1])
    if op == "$all":
        return all(any(_same(v, a) for v in vals) for a in arg)
    if op == "$elemMatch":
        arrays = [v for v in vals if isinstance(v, list)]
        if any(k.startswith("$") for k in arg):
            return any(all(_test([x], o, a, arg) for o, a in arg.items()) for v in arrays for x in v)
        return any(matches(x, arg) for v in arrays for x in v if isinstance(x, dict))
    if op == "$type":
        raise Unsupported("$type filter")
    raise QueryError(f"unknown operator: {op}")


def matches(doc, flt, variables=None):
    if not isinstance(flt, dict):
        raise QueryError("filter must be a document")
    for k, cond in flt.items():
        if k == "$and":
            ok = all(matches(doc, f, variables) for f in cond)
        elif k == "$or":
            ok = any(matches(doc, f, variables) for f in cond)
        elif k == "$nor":
            ok = not any(matches(doc, f, variables) for f in cond)
        elif k == "$expr":
            ok = _truthy(expr(cond, doc, variables or {}))
        elif k.startswith("$"):
            raise QueryError(f"unknown top level operator: {k}")
        else:
            vals = _candidates(doc, k)
            if isinstance(cond, dict) and cond and next(iter(cond)).startswith("$"):
                ok = all([_test(vals, o, a, cond) for o, a in cond.items()])
            else:
                ok = _test(vals, "$eq", cond, {})
        if not ok:
            return False
    return True


# ------------------------------------------------------------- expressions

def _truthy(v):
    return v is not MISSING and v is not None and v is not False and not (
        isinstance(v, (int, float)) and v == 0)


def _nullish(*vals):
    return any(v is None or v is MISSING for v in vals)


def _number(v, op):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise QueryError(f"{op} only supports numeric types, not {type(v).__name__}")
    return v


def _convert(v, to):
    if _nullish(v):
        return None
    try:
        if to == "$toString":
            return str(v).lower() if isinstance(v, bool) else str(v)
        if to in ("$toInt", "$toLong"):
            if isinstance(v, str):
                if not re.fullmatch(r"[+-]?\d+", v):
                    raise ValueError
                return int(v)
            return int(v)
        if to in ("$toDouble", "$toDecimal"):
            if isinstance(v, str) and (v != v.strip() or not v or "_" in v):
                raise ValueError
            return float(v)
        if to == "$toDate":
            return datetime.fromisoformat(v)
        if to == "$toBool":
            return True if isinstance(v, str) else bool(v)
    except (ValueError, TypeError):
        raise QueryError(f"Failed to parse {v!r} in {to}") from None
    raise Unsupported(to)


CONVERT_NAMES = {"int": "$toInt", "long": "$toLong", "double": "$toDouble", "decimal": "$toDecimal",
                 "string": "$toString", "date": "$toDate", "bool": "$toBool"}
CONVERSIONS = set(CONVERT_NAMES.values())
COMPARE = {"$eq": lambda a, b: a == b, "$ne": lambda a, b: a != b, "$gt": lambda a, b: a > b,
           "$gte": lambda a, b: a >= b, "$lt": lambda a, b: a < b, "$lte": lambda a, b: a <= b}
ACCUMULATORS = {"$sum", "$avg", "$min", "$max", "$first", "$last", "$push", "$addToSet", "$count",
                "$stdDevPop", "$stdDevSamp", "$mergeObjects"}


def _uniq(items):
    seen, out = set(), []
    for x in items:
        k = repr(_key(x))
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def _fold(op, vals):
    nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if op == "$sum":
        return sum(nums)
    if op == "$avg":
        return sum(nums) / len(nums) if nums else None
    real = [v for v in vals if not _nullish(v)]
    if not real:
        return None
    return (min if op == "$min" else max)(real, key=_key)


def expr(e, doc, variables):
    ev = lambda x: expr(x, doc, variables)  # noqa: E731
    if isinstance(e, str):
        if e.startswith("$$"):
            name, _, rest = e[2:].partition(".")
            if name in ("ROOT", "CURRENT"):
                base = doc
            elif name == "REMOVE":
                return MISSING
            elif name in variables:
                base = variables[name]
            else:
                raise QueryError(f"Use of undefined variable: {name}")
            return _get(base, rest) if rest else base
        if e.startswith("$"):
            if e == "$" or ".." in e or e.endswith("."):
                raise QueryError("bad field path")
            return _get(doc, e[1:])
        return e
    if isinstance(e, list):
        return [None if (v := ev(x)) is MISSING else v for x in e]
    if not isinstance(e, dict):
        return e
    if not e or not next(iter(e)).startswith("$"):
        out = {}
        for k, x in e.items():
            if (v := ev(x)) is not MISSING:
                out[k] = v
        return out
    if len(e) != 1:
        raise QueryError("an expression must have exactly one field")
    op, a = next(iter(e.items()))
    if op == "$literal":
        return a
    if op == "$cond":
        c, t, f = (a["if"], a["then"], a["else"]) if isinstance(a, dict) else a
        return ev(t) if _truthy(ev(c)) else ev(f)
    if op == "$switch":
        for b in a["branches"]:
            if _truthy(ev(b["case"])):
                return ev(b["then"])
        if "default" not in a:
            raise QueryError("$switch had no match and no default")
        return ev(a["default"])
    if op == "$let":
        return expr(a["in"], doc, {**variables, **{k: ev(v) for k, v in a["vars"].items()}})
    if op in ("$filter", "$map"):
        items = ev(a["input"])
        if _nullish(items):
            return None
        if not isinstance(items, list):
            raise QueryError(f"input to {op} must be an array")
        name = a.get("as", "this")
        if op == "$map":
            return [None if (v := expr(a["in"], doc, {**variables, name: x})) is MISSING else v for x in items]
        return [x for x in items if _truthy(expr(a["cond"], doc, {**variables, name: x}))]
    if op == "$reduce":
        acc = ev(a["initialValue"])
        for x in ev(a["input"]) or []:
            acc = expr(a["in"], doc, {**variables, "value": acc, "this": x})
        return acc
    if op == "$convert":
        v = ev(a["input"])
        if _nullish(v):
            return ev(a.get("onNull"))
        try:
            return _convert(v, CONVERT_NAMES[a["to"]])
        except QueryError:
            if "onError" in a:
                return ev(a["onError"])
            raise
    if op in ("$and", "$or"):
        return (all if op == "$and" else any)(_truthy(ev(x)) for x in (a if isinstance(a, list) else [a]))
    if op == "$ifNull":
        *vals, default = a
        for x in vals:
            if not _nullish(v := ev(x)):
                return v
        return ev(default)

    args = [ev(x) for x in a] if isinstance(a, list) else [ev(a)]
    one = args[0] if args else MISSING
    if op in COMPARE:
        if len(args) != 2:
            raise QueryError(f"{op} takes exactly 2 arguments")
        return COMPARE[op](_key(args[0]), _key(args[1]))
    if op == "$not":
        return not _truthy(one)
    if op in ("$sum", "$avg", "$min", "$max"):
        return _fold(op, one if len(args) == 1 and isinstance(one, list) else args)
    if op in CONVERSIONS:
        return _convert(one, op)
    if op in ("$add", "$multiply"):
        if _nullish(*args):
            return None
        total = 0 if op == "$add" else 1
        for v in args:
            total = total + _number(v, op) if op == "$add" else total * _number(v, op)
        return total
    if op in ("$subtract", "$divide", "$mod", "$pow"):
        if len(args) != 2:
            raise QueryError(f"{op} takes exactly 2 arguments")
        if _nullish(*args):
            return None
        x, y = args
        if isinstance(x, datetime) and isinstance(y, datetime) and op == "$subtract":
            return int((x - y).total_seconds() * 1000)
        _number(x, op), _number(y, op)
        if op == "$subtract":
            return x - y
        if op == "$pow":
            return x ** y
        if y == 0:
            raise QueryError("can't divide by zero")
        return x / y if op == "$divide" else x % y
    if op in ("$abs", "$ceil", "$floor", "$round", "$trunc", "$sqrt"):
        if _nullish(one):
            return None
        _number(one, op)
        import math
        if op == "$round":
            return round(one, args[1] if len(args) > 1 else 0)
        return {"$abs": abs, "$ceil": math.ceil, "$floor": math.floor, "$trunc": math.trunc, "$sqrt": math.sqrt}[op](one)
    if op == "$size":
        if not isinstance(one, list):
            raise QueryError("The argument to $size must be an array")
        return len(one)
    if op == "$isArray":
        return isinstance(one, list)
    if op in ("$setIntersection", "$setUnion", "$setDifference", "$concatArrays", "$setIsSubset", "$setEquals"):
        if _nullish(*args):
            return None
        if not all(isinstance(x, list) for x in args):
            raise QueryError(f"{op} needs arrays")
        if op == "$concatArrays":
            return [x for arr in args for x in arr]
        keys = [{repr(_key(x)) for x in arr} for arr in args]
        if op == "$setUnion":
            return sorted(_uniq([x for arr in args for x in arr]), key=_key)
        if op == "$setIsSubset":
            return keys[0] <= keys[1]
        if op == "$setEquals":
            return all(k == keys[0] for k in keys)
        if op == "$setDifference":
            return [x for x in _uniq(args[0]) if repr(_key(x)) not in keys[1]]
        return sorted([x for x in _uniq(args[0]) if all(repr(_key(x)) in k for k in keys)], key=_key)
    if op == "$in":
        if not isinstance(args[1], list):
            raise QueryError("$in requires an array as a second argument")
        return any(_key(x) == _key(args[0]) for x in args[1])
    if op in ("$arrayElemAt", "$first", "$last"):
        i = args[1] if op == "$arrayElemAt" else (0 if op == "$first" else -1)
        if _nullish(one, i):
            return None
        if not isinstance(one, list):
            raise QueryError(f"{op}'s first argument must be an array")
        return one[i] if -len(one) <= i < len(one) else MISSING
    if op == "$slice":
        if _nullish(*args):
            return None
        return one[:args[1]] if args[1] >= 0 else one[args[1]:]
    if op == "$concat":
        if _nullish(*args):
            return None
        if not all(isinstance(x, str) for x in args):
            raise QueryError("$concat only supports strings")
        return "".join(args)
    if op in ("$toLower", "$toUpper"):
        return "" if _nullish(one) else (str(one).lower() if op == "$toLower" else str(one).upper())
    if op == "$strLenCP":
        if not isinstance(one, str):
            raise QueryError("$strLenCP requires a string")
        return len(one)
    if op in ("$substr", "$substrCP", "$substrBytes"):
        return "" if _nullish(one) else str(one)[args[1]:None if args[2] < 0 else args[1] + args[2]]
    if op == "$split":
        return None if _nullish(*args) else one.split(args[1])
    if op == "$regexMatch":
        v = ev(a["input"])
        return False if _nullish(v) else bool(_regex(ev(a["regex"]), a.get("options")).search(v))
    if op == "$mergeObjects":
        out = {}
        for x in args:
            out.update({} if _nullish(x) else x)
        return out
    if op == "$dateFromString":
        v = ev(a["dateString"])
        fmt = a.get("format")
        try:
            return None if _nullish(v) else (datetime.strptime(v, fmt) if fmt else datetime.fromisoformat(v))
        except ValueError:
            raise QueryError("bad date") from None
    if op in ("$year", "$month", "$dayOfMonth"):
        if _nullish(one):
            return None
        if not isinstance(one, datetime):
            raise QueryError(f"can't convert to Date in {op}")
        return {"$year": one.year, "$month": one.month, "$dayOfMonth": one.day}[op]
    raise Unsupported(f"expression {op}")


# ------------------------------------------------------------- stages

def _set(doc, path, value):
    head, _, rest = path.partition(".")
    if not rest:
        if value is MISSING:
            doc.pop(head, None)
        else:
            doc[head] = value
        return
    child = doc.get(head)
    if isinstance(child, list):
        new = []
        for x in child:
            x = dict(x) if isinstance(x, dict) else {}
            _set(x, rest, value)
            new.append(x)
        doc[head] = new
        return
    child = dict(child) if isinstance(child, dict) else {}
    _set(child, rest, value)
    doc[head] = child


def _tree(paths):
    tree = {}
    for p in paths:
        node = tree
        parts = p.split(".")
        for x in parts[:-1]:
            node = node.setdefault(x, {})
            if node is True:
                raise QueryError("path collision")
        if parts[-1] in node:
            raise QueryError("path collision")
        node[parts[-1]] = True
    return tree


def _include(v, tree):
    if isinstance(v, list):
        return [_include(x, tree) for x in v if isinstance(x, (dict, list))]
    out = {}
    for k, x in v.items():
        if k in tree:
            if tree[k] is True:
                out[k] = x
            elif isinstance(x, (dict, list)):
                out[k] = _include(x, tree[k])
    return out


def _exclude(v, tree):
    if isinstance(v, list):
        return [_exclude(x, tree) for x in v]
    if not isinstance(v, dict):
        return v
    return {k: (x if k not in tree else _exclude(x, tree[k])) for k, x in v.items() if tree.get(k) is not True}


def _flatten(spec, prefix=""):
    for k, v in spec.items():
        if isinstance(v, dict) and v and not next(iter(v)).startswith("$"):
            yield from _flatten(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def project(doc, spec, variables=None):
    if not spec:
        raise QueryError("projection must have at least one field")
    flat = dict(_flatten(spec))
    plain = {k: v for k, v in flat.items() if isinstance(v, (bool, int, float))}
    computed = {k: v for k, v in flat.items() if k not in plain}
    keep = [k for k, v in plain.items() if v and k != "_id"]
    drop = [k for k, v in plain.items() if not v and k != "_id"]
    show_id = plain.get("_id", True)
    if drop and (keep or computed):
        raise QueryError("cannot mix inclusion and exclusion in a projection")
    if drop or (not keep and not computed and not show_id):
        return _exclude(doc, _tree(drop + ([] if show_id else ["_id"])))
    out = {"_id": doc["_id"]} if show_id and "_id" in doc and "_id" not in computed else {}
    out.update(_include(doc, _tree(keep)))
    _tree(keep + list(computed))
    for k, e in computed.items():
        _set(out, k, expr(e, doc, variables or {}))
    return out


def sort_docs(docs, spec):
    if not isinstance(spec, dict) or not spec:
        raise QueryError("$sort needs a document with at least one key")
    docs = list(docs)
    for field, direction in reversed(spec.items()):
        if direction not in (1, -1):
            raise QueryError("$sort order must be 1 or -1")

        def k(d, field=field, direction=direction):
            v = _get(d, field)
            if isinstance(v, list):
                v = (min if direction == 1 else max)(v, key=_key) if v else MISSING
            return _key(None if v is MISSING else v)
        docs.sort(key=k, reverse=direction == -1)
    return docs


def _group(docs, spec, variables):
    if "_id" not in spec:
        raise QueryError("a group specification must include an _id")
    for k, acc in spec.items():
        if k == "_id":
            continue
        if not isinstance(acc, dict) or len(acc) != 1:
            raise QueryError(f"The field '{k}' must be an accumulator object")
        if next(iter(acc)) not in ACCUMULATORS:
            raise QueryError(f"unknown group operator {next(iter(acc))}")
        if "." in k:
            raise QueryError("group field names cannot contain '.'")
    groups = {}
    for d in docs:
        gid = expr(spec["_id"], d, variables)
        gid = None if gid is MISSING else gid
        groups.setdefault(repr(_key(gid)), (gid, []))[1].append(d)
    out = []
    for gid, members in groups.values():
        row = {"_id": gid}
        for k, acc in spec.items():
            if k == "_id":
                continue
            op, e = next(iter(acc.items()))
            if op == "$count":
                row[k] = len(members)
                continue
            vals = [expr(e, d, variables) for d in members]
            if op in ("$sum", "$avg", "$min", "$max"):
                row[k] = _fold(op, vals)
            elif op in ("$first", "$last"):
                v = vals[0 if op == "$first" else -1]
                row[k] = None if v is MISSING else v
            elif op == "$push":
                row[k] = [v for v in vals if v is not MISSING]
            elif op == "$addToSet":
                row[k] = _uniq([v for v in vals if v is not MISSING])
            else:
                raise Unsupported(f"accumulator {op}")
        out.append(row)
    return out


def _lookup(docs, a, db, variables):
    foreign = db.rows(a["from"])
    for need in ("from", "as"):
        if need not in a:
            raise QueryError(f"$lookup needs {need}")
    if ("localField" in a) != ("foreignField" in a) or ("localField" not in a and "pipeline" not in a):
        raise QueryError("$lookup needs localField and foreignField, or a pipeline")
    index = None
    if "localField" in a:
        index = {}
        for i, f in enumerate(foreign):
            for v in _candidates(f, a["foreignField"]) or [None]:
                index.setdefault(repr(_key(None if v is MISSING else v)), {})[i] = f
    cache = {}
    for d in docs:
        found = foreign
        if index is not None:
            vals = _candidates(d, a["localField"]) or [None]
            if len(vals) > 1 and isinstance(vals[0], list):
                vals = vals[1:]
            hits = {}
            for v in vals:
                hits.update(index.get(repr(_key(None if v is MISSING else v)), {}))
            found = [hits[i] for i in sorted(hits)]
        if "pipeline" in a:
            let = {k: expr(v, d, variables) for k, v in a.get("let", {}).items()}
            k = repr((let, [f["_id"] for f in found] if index is not None else None))
            if k not in cache:
                cache[k] = run_pipeline(found, a["pipeline"], db, {**variables, **let})
            found = cache[k]
        d = dict(d)
        _set(d, a["as"], list(found))
        yield d


def run_pipeline(docs, pipeline, db, variables=None):
    variables = variables or {}
    if not isinstance(pipeline, list):
        raise QueryError("pipeline must be a list")
    for stage in pipeline:
        if not isinstance(stage, dict) or len(stage) != 1:
            raise QueryError("a pipeline stage must contain exactly one field")
        op, a = next(iter(stage.items()))
        if op == "$match":
            docs = [d for d in docs if matches(d, a, variables)]
        elif op == "$project":
            docs = [project(d, a, variables) for d in docs]
        elif op in ("$addFields", "$set"):
            new = []
            for d in docs:
                out = dict(d)
                for k, e in _flatten(a):
                    _set(out, k, expr(e, d, variables))
                new.append(out)
            docs = new
        elif op == "$unset":
            docs = [_exclude(d, _tree([a] if isinstance(a, str) else a)) for d in docs]
        elif op == "$group":
            docs = _group(docs, a, variables)
        elif op == "$sort":
            docs = sort_docs(docs, a)
        elif op in ("$limit", "$skip"):
            if not isinstance(a, int) or (op == "$limit" and a <= 0):
                raise QueryError(f"bad {op}")
            docs = docs[:a] if op == "$limit" else docs[a:]
        elif op == "$count":
            docs = [{a: len(docs)}] if docs else []
        elif op == "$sortByCount":
            docs = sort_docs(_group(docs, {"_id": a, "count": {"$sum": 1}}, variables), {"count": -1})
        elif op == "$unwind":
            path, keep = (a, False) if isinstance(a, str) else (a["path"], a.get("preserveNullAndEmptyArrays"))
            if not path.startswith("$"):
                raise QueryError("path option to $unwind should be prefixed with a '$'")
            new = []
            for d in docs:
                v = _get(d, path[1:])
                if isinstance(v, list) and v:
                    for x in v:
                        out = dict(d)
                        _set(out, path[1:], x)
                        new.append(out)
                elif _nullish(v) or v == []:
                    if keep:
                        new.append(d)
                else:
                    new.append(d)
            docs = new
        elif op == "$lookup":
            docs = list(_lookup(docs, a, db, variables))
        elif op in ("$replaceRoot", "$replaceWith"):
            docs = [expr(a["newRoot"] if op == "$replaceRoot" else a, d, variables) for d in docs]
            if not all(isinstance(d, dict) for d in docs):
                raise QueryError("newRoot must be an object")
        elif op == "$facet":
            docs = [{k: run_pipeline(docs, p, db, variables) for k, p in a.items()}]
        elif op == "$unionWith":
            name, sub = (a, []) if isinstance(a, str) else (a["coll"], a.get("pipeline", []))
            docs = list(docs) + run_pipeline(db.rows(name), sub, db)
        elif op.startswith("$"):
            raise Unsupported(f"stage {op}")
        else:
            raise QueryError(f"Unrecognized pipeline stage name: {op!r}")
    return docs


# ------------------------------------------------------------- the db object

class Cursor:
    def __init__(self, docs, projection=None):
        self.docs, self.projection = docs, projection

    def sort(self, key, direction=1):
        spec = {key: direction} if isinstance(key, str) else dict(key.items() if isinstance(key, dict) else key)
        self.docs = sort_docs(self.docs, spec)
        return self

    def limit(self, n):
        self.docs = self.docs[:n] if n else self.docs
        return self

    def skip(self, n):
        self.docs = self.docs[n:]
        return self

    def __iter__(self):
        return iter([project(d, self.projection) if self.projection else d for d in self.docs])


class Collection:
    def __init__(self, db, name):
        self._db, self._name = db, name

    def __getattr__(self, name):
        return Collection(self._db, f"{self._name}.{name}")

    def __call__(self, *_, **__):
        raise TypeError("'Collection' object is not callable")

    def find(self, filter=None, projection=None):  # noqa: A002  pymongo's own name
        if isinstance(projection, list):
            projection = dict.fromkeys(projection, 1)
        return Cursor([d for d in self._db.rows(self._name) if matches(d, filter or {})], projection)

    def find_one(self, filter=None, projection=None):  # noqa: A002
        return next(iter(self.find(filter, projection).limit(1)), None)

    def count_documents(self, filter):  # noqa: A002
        return len(self.find(filter).docs)

    def distinct(self, key, filter=None):  # noqa: A002
        docs = self.find(filter).docs
        vals = [v for d in docs for v in _candidates(d, key) if v is not MISSING and not isinstance(v, list)]
        return sorted(_uniq(vals), key=_key)

    def aggregate(self, pipeline):
        return run_pipeline(self._db.rows(self._name), pipeline, self._db)


class Database:
    def __init__(self, name):
        self._name = name

    def rows(self, collection):
        return _load(self._name).get(collection, [])

    def __getattr__(self, name):
        return Collection(self, name)

    __getitem__ = __getattr__


def run(query: str, database: str) -> tuple[str, object]:
    """('ok', rows), ('error', message) or ('unsupported', message), using the
    benchmark's own safety check and row reader."""
    from nl2mongo.evaluation.execute_queries import materialize_result, safe_eval_query, to_json_safe
    try:
        return "ok", to_json_safe(materialize_result(safe_eval_query(query, Database(database))))
    except Unsupported as e:
        return "unsupported", str(e)
    except Exception as e:  # noqa: BLE001  any failure of a generated query is a wrong answer
        return "error", f"{type(e).__name__}: {e}"


def judge(query: str, database: str, reference_query: str) -> tuple[str, object, object]:
    """'right', 'wrong', 'error' or 'unsupported', the rows, and the reference rows.

    Both queries run on the same local copy. The saved Atlas answers cannot be
    used: 31 large collections are cut to 5,000 documents here."""
    from nl2mongo.evaluation.execute_queries import results_match
    with contextlib.redirect_stdout(io.StringIO()):
        state, rows = run(query, database)
        ref_state, reference = run(reference_query, database)
        if ref_state != "ok":
            return "unsupported", rows, reference
        if state != "ok":
            return state, rows, reference
        return ("right" if results_match(rows, reference) else "wrong"), rows, reference


def main():
    """How often the local verdict equals the saved Atlas verdict, for whole runs.

    Prints totals only: this checks the tool, it is not a look at the test answers."""
    from nl2mongo.evaluation.execute_queries import load_gold
    from nl2mongo.paths import QUESTIONS, result_file
    cases = {str(c["id"]): c for c in json.loads((QUESTIONS / "reference_queries.json").read_text(encoding="utf-8"))}
    if sys.argv[1] == "reference":
        gold = load_gold("offline_mongo")
        pool = json.loads((QUESTIONS / "rag_fewshot_pool.json").read_text(encoding="utf-8"))
        rows = [(c["id"], c["normalized_query"], True) for c in pool]
    else:
        rows = [(r["id"], r["query"], r["execution_accuracy"]) for r in
                json.loads(result_file(sys.argv[1]).read_text(encoding="utf-8"))]
    from collections import Counter
    tally = Counter()
    for case_id, query, atlas in sorted(rows, key=lambda r: cases[str(r[0])]["database"]):
        case = cases[str(case_id)]
        if sys.argv[1] == "reference":
            with contextlib.redirect_stdout(io.StringIO()):
                from nl2mongo.evaluation.execute_queries import results_match
                state, got = run(query, case["database"])
                same = state == "ok" and results_match(got, gold[str(case_id)]["result"])
            capped = any(len(v) >= 5000 for v in _load(case["database"]).values())
            tally[("cut-down database" if capped else "full database", "same rows" if same else "different")] += 1
            if not same and not capped:
                print("  different:", case_id, state, str(got)[:90])
        else:
            tally[("Atlas right" if atlas else "Atlas wrong", "local " + judge(query, case["database"], case["normalized_query"])[0])] += 1
    print(sys.argv[1], dict(tally))


if __name__ == "__main__":
    main()
