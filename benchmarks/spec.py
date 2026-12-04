"""Model specs, JSON descriptions which models are built from.

A spec is one of

    {"class": "module.Name", "args": {name: value, ...}}   an instance of the class
    {"import": "module.Name"}                               the object itself, e.g. a class
    {"ref": "name.attribute"}                               an object built earlier in
                                                            the spec, e.g. "counter.root"
    a JSON scalar or a list of values

Models are always built from their spec with build(resolve(spec)), and the
resolved spec is what gets recorded, so a record can't disagree with the
model which produced it and every record can be rebuilt exactly. resolve
fills in the default of every argument which was not given, so a change of
a default in the code shows up as a change of the spec (and its hash).

Arguments are built in the order of the class's signature, and a ref can
name any argument built before it at the same or an enclosing level.
"""
import hashlib
import importlib
import inspect
import json


class SpecError(ValueError):
    pass


def import_object(path):
    module_name, _, name = path.rpartition(".")
    if not module_name:
        raise SpecError("expected a dotted path, got {!r}".format(path))
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        #a nested attribute such as module.Class.attribute
        return getattr(import_object(module_name), name)
    try:
        return getattr(module, name)
    except AttributeError:
        raise SpecError("{} has no attribute {}".format(module_name, name)) from None


def qualified_name(obj):
    return "{}.{}".format(obj.__module__, obj.__qualname__)


def _is_spec_dict(value):
    return isinstance(value, dict) and len(value.keys() & {"class", "import", "ref"}) == 1


def default_to_spec(value, where):
    """Express a default argument value as a spec."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [default_to_spec(v, where) for v in value]
    if inspect.isclass(value) or inspect.isfunction(value):
        return {"import": qualified_name(value)}
    raise SpecError("the default of {} ({!r}) can't be written as a spec".format(where, value))


def resolve(spec):
    """Return a copy of spec with the default of every argument filled in."""
    if isinstance(spec, list):
        return [resolve(v) for v in spec]
    if isinstance(spec, dict):
        if not _is_spec_dict(spec):
            raise SpecError("dicts in a spec must have exactly one of class, import or ref: {!r}".format(spec))
        if "ref" in spec:
            return {"ref": spec["ref"]}
        if "import" in spec:
            import_object(spec["import"])
            return {"import": spec["import"]}
        return _resolve_class(spec)
    if spec is None or isinstance(spec, (bool, int, float, str)):
        return spec
    raise SpecError("can't use {!r} in a spec".format(spec))


def _resolve_class(spec):
    unknown_keys = set(spec) - {"class", "args"}
    if unknown_keys:
        raise SpecError("unexpected keys {} in {!r}".format(sorted(unknown_keys), spec))
    cls = import_object(spec["class"])
    args = dict(spec.get("args", {}))
    resolved = {}
    for name, param in inspect.signature(cls).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        where = "{}({})".format(spec["class"], name)
        if name in args:
            resolved[name] = resolve(args.pop(name))
        elif param.default is param.empty:
            raise SpecError("missing required argument {}".format(where))
        else:
            resolved[name] = default_to_spec(param.default, where)
    if args:
        raise SpecError("{} has no arguments {}".format(spec["class"], sorted(args)))
    return {"class": spec["class"], "args": resolved}


def build(spec, scope=None):
    """Build the object described by a (resolved) spec."""
    scope = {} if scope is None else scope
    if isinstance(spec, list):
        return [build(v, scope) for v in spec]
    if not isinstance(spec, dict):
        return spec
    if "ref" in spec:
        first, *attributes = spec["ref"].split(".")
        if first not in scope:
            raise SpecError("ref {!r} names nothing built before it".format(spec["ref"]))
        obj = scope[first]
        for attribute in attributes:
            obj = getattr(obj, attribute)
        return obj
    if "import" in spec:
        return import_object(spec["import"])
    cls = import_object(spec["class"])
    local_scope = dict(scope)
    kwargs = {}
    for name, value in spec.get("args", {}).items():
        kwargs[name] = build(value, local_scope)
        local_scope[name] = kwargs[name]
    return cls(**kwargs)


def canonical_json(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def spec_hash(spec):
    """A hash identifying a resolved spec."""
    return hashlib.sha256(canonical_json(spec).encode()).hexdigest()
