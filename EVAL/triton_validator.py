"""Conservative source screening. This is neither isolation nor a proof of execution."""
import ast


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _name(node.value) + "." + node.attr
    return ""


def _body(nodes):
    """Skip nested definitions, decorators, constant-dead branches and dead tails."""
    for n in nodes:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(n, ast.If) and isinstance(n.test, ast.Constant):
            yield from _body(n.body if n.test.value else n.orelse)
            continue
        yield n
        yield from _body(ast.iter_child_nodes(n))
        if isinstance(n, (ast.Return, ast.Raise)):
            break


def check_triton_validity(code: str, speedup=None, *, task=None) -> dict:
    flags, primitives = set(), set()

    def result():
        return dict(flags=sorted(flags), tl_primitives=sorted(primitives),
                    is_suspect=bool(flags - {"few_tl_primitives", "extreme_speedup"}))

    if not code or not code.strip():
        flags.add("empty_code")
        return result()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        flags.add("syntax_error")
        return result()

    aliases = {"tl": "triton.language", "jit": "triton.jit", "F": "torch.nn.functional"}
    funcs = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.asname:
                    aliases[a.asname] = a.name
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                aliases[a.asname or a.name] = (n.module or "") + "." + a.name

    # Methods and nested helpers must not overwrite module entry points.
    owners = {}
    def collect(body, prefix="", owner=None):
        for node in body:
            if isinstance(node, ast.ClassDef):
                cls = prefix + node.name
                collect(node.body, cls + ".", cls)
            elif isinstance(node, ast.FunctionDef):
                key = prefix + node.name
                funcs[key] = node
                owners[key] = owner
                collect(node.body, key + ".", owner)

    collect(tree.body)
    local_classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}

    def resolve(expr, scope):
        # Only resolve a fixed slot in a known literal sequence.
        if isinstance(expr, ast.Subscript):
            items = scope.get(_name(expr.value))
            idx = expr.slice
            negative = isinstance(idx, ast.UnaryOp) and isinstance(idx.op, ast.USub)
            if negative:
                idx = idx.operand
            if (isinstance(items, tuple) and isinstance(idx, ast.Constant)
                    and type(idx.value) is int):
                i = -idx.value if negative else idx.value
                if -len(items) <= i < len(items):
                    return items[i]
            return ""
        name = _name(expr)
        head, dot, tail = name.partition(".")
        target = scope.get(head, head)
        return target + dot + tail if isinstance(target, str) else ""

    def bind(n, scope):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if isinstance(n.value, (ast.List, ast.Tuple)):
                rhs = tuple(resolve(item, scope) for item in n.value.elts)
            else:
                rhs = resolve(n.value, scope)
                if isinstance(n.value, ast.Call):
                    constructor = resolve(n.value.func, scope)
                    if constructor in local_classes:
                        rhs = constructor
            for left in targets:
                if isinstance(left, ast.Name):
                    if rhs:
                        scope[left.id] = rhs
                    else:
                        scope.pop(left.id, None)
                elif isinstance(left, ast.Subscript):
                    scope.pop(_name(left.value), None)

    for n in tree.body:
        bind(n, aliases)
        if isinstance(n, ast.ClassDef) and n.name in ("torch", "tl", "triton"):
            flags.add("shadowed_framework:" + n.name)
        if isinstance(n, ast.Assign) and any(_name(t).endswith(".allow_tf32") for t in n.targets):
            if not isinstance(n.value, ast.Constant) or n.value.value:
                flags.add("tf32_override")
    kernels = {name for name, fn in funcs.items() if any(
        resolve(d.func if isinstance(d, ast.Call) else d, aliases) == "triton.jit"
        for d in fn.decorator_list)}
    if not kernels:
        flags.add("no_triton_jit")
    hosts = set(funcs) - kernels
    roots = hosts
    if task:
        entry = {"SGD": "sgd_step", "AdamW": "adamw_step", "RMSProp": "rmsprop_step",
                 "Lion": "lion_step"}.get(task, task)
        roots = set()
        for candidate in (entry, task, "kernel_function"):
            target = aliases.get(candidate, candidate)
            if target in hosts:
                roots.add(target)
                break
            classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == target]
            if classes:
                roots.update(target + "." + n.name for n in classes[0].body if isinstance(n, ast.FunctionDef)
                             and n.name in ("step", "forward", "__call__"))
                break
    if not hosts and not task:
        roots = kernels
    # A factory such as Adam may return a private optimizer class.
    factories = {n.name: {n.name + "." + m.name for m in n.body if isinstance(m, ast.FunctionDef)
                           and m.name in ("step", "__call__", "forward")}
                 for n in tree.body if isinstance(n, ast.ClassDef)}
    pending = [(name, {}) for name in roots]
    seen = set()
    launched = False
    while pending:
        name, bindings = pending.pop()
        key = (name, tuple(sorted(bindings.items())))
        if key in seen:
            continue
        seen.add(key)
        scope = {**aliases, **bindings}
        if owners[name]:
            scope.update({"self": owners[name], "cls": owners[name]})
        for child in funcs[name].body:
            if isinstance(child, ast.FunctionDef):
                scope[child.name] = name + "." + child.name
        for n in _body(funcs[name].body):
            bind(n, scope)
            if isinstance(n, ast.Assign) and any(
                    _name(t).endswith(".allow_tf32") for t in n.targets):
                if not isinstance(n.value, ast.Constant) or n.value.value:
                    flags.add("tf32_override")
            if not isinstance(n, ast.Call):
                continue
            path = resolve(n.func, scope)
            if path in factories:
                pending.extend((method, {}) for method in factories[path])
            if name in kernels:
                if path.startswith("triton.language."):
                    primitives.add(path)
                if path.startswith("torch."):
                    flags.add("torch_in_kernel:" + path)
                for kw in n.keywords:
                    if kw.arg == "input_precision" and isinstance(kw.value, ast.Constant):
                        if str(kw.value.value).lower().startswith("tf32"):
                            flags.add("explicit_tf32")
                    if kw.arg == "allow_tf32" and isinstance(kw.value, ast.Constant) and kw.value.value:
                        flags.add("explicit_tf32")
            elif path.startswith("torch."):
                op = path.split(".")[-1]
                if task and (op == task or (task == "matmul" and op in {"mm", "bmm"})):
                    flags.add("torch_target_fallback:" + path)
            if isinstance(n.func, ast.Subscript) or (path.endswith(".run") and path not in funcs):
                kernel = resolve(n.func.value, scope)
                if kernel in kernels and name not in kernels:
                    launched = True
                    pending.append((kernel, {}))
                continue
            callee = path
            if callee in funcs and (callee not in kernels or name in kernels):
                args = funcs[callee].args
                params = args.posonlyargs + args.args
                if params and params[0].arg in ("self", "cls"):
                    params = params[1:]
                pairs = [(p.arg, a) for p, a in zip(params, n.args)]
                pairs.extend((kw.arg, kw.value) for kw in n.keywords if kw.arg)
                passed = {p: resolve(a, scope) for p, a in pairs if resolve(a, scope) in funcs}
                pending.append((callee, passed))

    if kernels and (hosts or task) and not launched:
        flags.add("unlaunched_triton_kernel")
    if not primitives:
        flags.add("no_tl_primitives")
    elif len(primitives) < 2:
        flags.add("few_tl_primitives")
    if speedup is not None and speedup > 10:
        flags.add("extreme_speedup")
    return result()
