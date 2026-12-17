r"""Offline code map: indexes the code with ast and writes docs/diagrams (code_index.json, diagrams, INDEX.md, index.html).

Run:   .venv\Scripts\python.exe scripts\gen_code_map.py            (writes everything)
       .venv\Scripts\python.exe scripts\gen_code_map.py --check    (only checks that every diagram anchor still resolves)

Nothing here is typed by hand except which anchors a diagram shows. An anchor is `file::name` (a function, method, class,
config key, frontend component) and the script finds its line, its callers and its readers. No network, no database, no .env.
"""

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

# Make file:line in the viewer's detail panel a link: '{abs_path}' is the absolute path, '{path}' the path from the repository root, '{line}' the line.
# Example: 'vscode://file/{abs_path}:{line}'. Empty means plain text with a copy button.
EDITOR_URL_TEMPLATE = ''
LABEL_WIDTH = 28        # characters per line in a box label; longer names wrap
EDGE_WIDTH = 24         # characters per line in an arrow label
MESSAGE_WIDTH = 36      # characters per line in a sequence message or note
MAX_PART_NODES = 14   # a diagram with more boxes than this is split into parts so that fit-to-screen stays readable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'diagrams'
PY_DIRS = ['app', 'eval', 'scripts']
CONFIG_FILES = [*sorted((ROOT / 'config').glob('*.yaml')), *sorted((ROOT / 'config/flows').glob('*.yaml')), ROOT / 'config/ui.json']
PROMPT_DIR = ROOT / 'prompts'
FRONTEND = ROOT / 'frontend/src'
# Method names every dict, str or list has: a call to one of these is never matched by name alone.
GENERIC = set('get items keys values append extend format join split rsplit strip lstrip rstrip lower upper replace startswith endswith update pop add copy read write close '
              'count find index sort insert remove clear encode decode setdefault discard union group match search sub findall isoformat strftime total_seconds model_dump '
              'model_validate hexdigest exists mkdir read_text write_text resolve open flush send put run start stop wait set load dump dumps loads cast submit result'.split())
STORE_READS = {'one', 'find', 'count', 'aggregate', 'find_one', 'count_documents', 'list_indexes', 'vector_search', 'keyword_search', 'reusable_vector'}
STORE_WRITES = {'put', 'put_many', 'patch', 'delete', 'clear', 'set_embeddings', 'reserve', 'insert_one', 'insert_many', 'update_one', 'update_many', 'replace_one', 'delete_many', 'delete_one', 'create_index'}
# Attribute and variable names the project uses for one class everywhere (self.chat.sessions is a Sessions): only a hint for the call index.
CONVENTIONS = {'sessions': 'app/session.py::Sessions', 'uploads': 'app/uploads.py::UploadService', 'store': 'app/ingest/store.py::Store', 'runner': 'app/agent.py::Runner', 'registry': 'app/tools/registry.py::Registry',
               'health': 'app/breaker.py::ModelHealth', 'quota': 'app/llm.py::QuotaGuard', 'embeddings': 'app/ingest/embeddings.py::Embeddings', 'pipeline': 'app/ingest/pipeline.py::Pipeline',
               'images': 'app/ingest/images.py::ImageCascade', 'flows': 'app/flows.py::Flows', 'chat': 'app/chat.py::Chat', 'llm': 'app/llm.py::LLMClient'}
SECRET_WORDS = re.compile(r'secret|token|password|api_key|passwd', re.I)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# ------------------------------------------------------------------ python index

class PyIndex:
    """Modules, classes, functions, imports, calls, config reads, collections, reason codes for the Python files."""

    def __init__(self, watch=()):
        self.watch = set(watch)                  # string literals worth remembering (prompt file names)
        self.modules: dict[str, dict] = {}       # path -> {doc, imports(local name -> target), tree}
        self.symbols: dict[str, dict] = {}       # anchor -> record
        self.by_name: dict[str, list[str]] = defaultdict(list)   # bare function/method name -> anchors
        self.imports: list[dict] = []
        self.calls: dict[tuple, dict] = {}       # (from, to) -> edge
        self.config_reads: list[dict] = []
        self.collection_uses: list[dict] = []
        self.reason_raises: list[dict] = []
        self.string_uses: list[dict] = []        # every string literal that names a prompt file, per function
        self.identifiers: dict[str, list[dict]] = defaultdict(list)   # field-like string keys (daily_limit_paise) and where code uses them
        self.class_attr_types: dict[str, dict[str, str]] = defaultdict(dict)   # class anchor -> attr -> class anchor
        self.known_collections: set[str] = set()
        self.instances: dict[str, str] = {}      # 'app/log.py::log' -> class anchor of a module-level instance
        self.decline_codes: dict[str, str] = yaml.safe_load((ROOT / 'config/reasons.yaml').read_text(encoding='utf-8')).get('decline_codes', {})

    # ---- building
    def build(self):
        files = [path for folder in PY_DIRS for path in sorted((ROOT / folder).rglob('*.py')) if '__pycache__' not in path.parts and path.name != 'gen_code_map.py']
        for path in files:
            self._parse(path)
        for path in self.modules:
            self._imports(path)
        self._collect_db_collections()
        for path in self.modules:
            self._attr_types(path)
        for path in self.modules:
            self._walk_functions(path)

    def _parse(self, path: Path):
        text = path.read_text(encoding='utf-8')
        tree = ast.parse(text)
        name = rel(path)
        doc = ast.get_docstring(tree)
        self.modules[name] = {'tree': tree, 'doc': (doc or '').strip().splitlines()[0] if doc else '', 'imports': {}, 'lines': len(text.splitlines())}
        self.symbols[name] = {'anchor': name, 'kind': 'module', 'name': name, 'qual': '', 'file': name, 'line': 1, 'end': len(text.splitlines()), 'doc': self.modules[name]['doc'], 'cls': None}
        self._defs(name, tree, '', None)

    def _defs(self, file: str, node, prefix: str, cls: str | None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qual = prefix + child.name
                self._add(file, child, qual, 'class', None)
                self._defs(file, child, qual + '.', qual)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = prefix + child.name
                self._add(file, child, qual, 'method' if cls and prefix == cls + '.' else ('nested' if prefix else 'function'), cls)
                self._defs(file, child, qual + '.', None)
            elif not isinstance(child, (ast.Lambda,)):
                # defs inside if/try/with at module or class level
                if isinstance(child, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                    self._defs(file, child, prefix, cls)

    def _add(self, file, node, qual, kind, cls):
        anchor = f'{file}::{qual}'
        doc = ast.get_docstring(node)
        args = [a.arg for a in node.args.args] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
        self.symbols[anchor] = {'anchor': anchor, 'kind': kind, 'name': node.name, 'qual': qual, 'file': file, 'line': node.lineno, 'end': getattr(node, 'end_lineno', node.lineno),
                                'doc': (doc or '').strip().splitlines()[0] if doc else '', 'cls': cls, 'args': args,
                                'decorators': [ast.unparse(d)[:60] for d in getattr(node, 'decorator_list', [])]}
        if kind != 'class':
            self.by_name[node.name].append(anchor)

    # ---- imports
    @staticmethod
    def module_path(dotted: str) -> str | None:
        parts = dotted.split('.')
        for candidate in (Path(*parts).with_suffix('.py'), Path(*parts) / '__init__.py'):
            if (ROOT / candidate).exists():
                return candidate.as_posix()
        return None

    def _imports(self, file: str):
        table = self.modules[file]['imports']
        package = '.'.join(Path(file).parts[:-1])
        for node in ast.walk(self.modules[file]['tree']):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = self.module_path(alias.name)
                    if target:
                        table[alias.asname or alias.name.split('.')[0]] = ('module', target if alias.asname else self.module_path(alias.name.split('.')[0]) or target)
                        self.imports.append({'from': file, 'to': target, 'line': node.lineno, 'name': alias.name, 'lazy': self._is_nested(node, file)})
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    pieces = package.split('.') if package else []
                    pieces = pieces[:len(pieces) - (node.level - 1)] if node.level > 1 else pieces
                    base = '.'.join([*pieces, base] if base else pieces)
                target = self.module_path(base)
                for alias in node.names:
                    sub = self.module_path(f'{base}.{alias.name}') if base else None
                    local = alias.asname or alias.name
                    if sub:
                        table[local] = ('module', sub)
                        self.imports.append({'from': file, 'to': sub, 'line': node.lineno, 'name': f'{base}.{alias.name}', 'lazy': self._is_nested(node, file)})
                    elif target:
                        table[local] = ('symbol', target, alias.name)
                        self.imports.append({'from': file, 'to': target, 'line': node.lineno, 'name': f'{base}:{alias.name}', 'lazy': self._is_nested(node, file)})

    def _is_nested(self, node, file) -> bool:
        return node not in self.modules[file]['tree'].body

    # ---- class attribute types (self.x = Something(...))
    def resolve_class(self, file: str, name: str) -> str | None:
        anchor = f'{file}::{name}'
        if anchor in self.symbols and self.symbols[anchor]['kind'] == 'class':
            return anchor
        target = self.modules[file]['imports'].get(name)
        if target and target[0] == 'symbol':
            anchor = f'{target[1]}::{target[2]}'
            if anchor in self.symbols and self.symbols[anchor]['kind'] == 'class':
                return anchor
        return None

    def class_of_expr(self, file: str, node) -> str | None:
        """The class a constructor call inside `node` creates (Store() in `store or Store()`), if it is an indexed class."""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                found = self.resolve_class(file, sub.func.id)
                if found:
                    return found
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                target = self.modules[file]['imports'].get(sub.func.value.id)
                if target and target[0] == 'module':
                    anchor = f'{target[1]}::{sub.func.attr}'
                    if anchor in self.symbols and self.symbols[anchor]['kind'] == 'class':
                        return anchor
        return None

    def _attr_types(self, file: str):
        for node in self.modules[file]['tree'].body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                found = self.class_of_expr(file, node.value) if isinstance(node.value, ast.Call) else None
                if found:
                    self.instances[f'{file}::{node.targets[0].id}'] = found
        for node in ast.walk(self.modules[file]['tree']):
            if not isinstance(node, ast.ClassDef):
                continue
            cls = self._class_anchor(file, node)
            for func in ast.walk(node):
                if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for assign in ast.walk(func):
                    if isinstance(assign, ast.Assign):
                        for target, value in self._pairs(assign.targets, assign.value):
                            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == 'self':
                                found = self.class_of_expr(file, value)
                                if found:
                                    self.class_attr_types[cls].setdefault(target.attr, found)

    def _class_anchor(self, file, node):
        for anchor, record in self.symbols.items():
            if record['file'] == file and record['kind'] == 'class' and record['line'] == node.lineno:
                return anchor
        return f'{file}::{node.name}'

    @staticmethod
    def _pairs(targets, value):
        """(target, value) pairs of an assignment, unpacking `a, b = x, y`."""
        for target in targets:
            if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts):
                yield from zip(target.elts, value.elts)
            else:
                yield target, value

    def find_method(self, cls: str, name: str, seen=None) -> str | None:
        seen = seen or set()
        if cls in seen or cls not in self.symbols:
            return None
        seen.add(cls)
        qual = self.symbols[cls]['qual']
        file = self.symbols[cls]['file']
        anchor = f'{file}::{qual}.{name}'
        if anchor in self.symbols:
            return anchor
        class_node = next((n for n in ast.walk(self.modules[file]['tree']) if isinstance(n, ast.ClassDef) and n.lineno == self.symbols[cls]['line']), None)
        for base in class_node.bases if class_node else []:
            if isinstance(base, ast.Name):
                parent = self.resolve_class(file, base.id)
                found = parent and self.find_method(parent, name, seen)
                if found:
                    return found
        return None

    # ---- db.py collections
    def _collect_db_collections(self):
        # The SQLite tables (app/db.py TABLES, EVAL_TABLES) and the Qdrant collections (app/qdrant_store.py COLLECTIONS).
        for file, names in (('app/db.py', {'TABLES', 'EVAL_TABLES'}), ('app/qdrant_store.py', {'COLLECTIONS'})):
            tree = self.modules.get(file, {}).get('tree')
            for node in ast.walk(tree) if tree else []:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                    self.known_collections.update(ast.literal_eval(node.value))

    # ---- function bodies
    def _walk_functions(self, file: str):
        tree = self.modules[file]['tree']
        records = [r for r in self.symbols.values() if r['file'] == file and r['kind'] in {'function', 'method', 'nested'}]
        nodes = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nodes[(node.lineno)] = node
        for record in records:
            node = nodes.get(record['line'])
            if node:
                self._body(file, record, node)
        # module level code (config reads at import time, route tables, etc.)
        # Class bodies count as module code too (pydantic Field limits read from the settings at import time).
        top = ast.Module(body=[n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                         + [s for n in tree.body if isinstance(n, ast.ClassDef) for s in n.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))], type_ignores=[])
        self._body(file, {'anchor': f'{file}::<module>', 'qual': '<module>', 'cls': None, 'file': file, 'kind': 'module-code', 'line': 1}, top)

    def _own_nodes(self, node):
        """All nodes of a function body, without the bodies of nested defs (those have their own record)."""
        stack = list(ast.iter_child_nodes(node))
        while stack:
            current = stack.pop()
            yield current
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)) and current is not node:
                if isinstance(current, ast.Lambda):
                    stack.extend(ast.iter_child_nodes(current))
                continue
            stack.extend(ast.iter_child_nodes(current))

    def _body(self, file: str, record: dict, node):
        anchor = record['anchor']
        cls = f"{file}::{record['cls']}" if record.get('cls') else None
        types: dict[str, str] = {}
        config_env: dict[str, tuple] = {}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in node.args.args:
                if arg.annotation is not None and isinstance(arg.annotation, ast.Name):
                    found = self.resolve_class(file, arg.annotation.id)
                    if found:
                        types[arg.arg] = found
        own = list(self._own_nodes(node))
        for item in own:
            if isinstance(item, ast.Assign):
                for target, value in self._pairs(item.targets, item.value):
                    if isinstance(target, ast.Name):
                        found = self.class_of_expr(file, value) if isinstance(value, (ast.Call, ast.BoolOp)) else None
                        if found:
                            types[target.id] = found
                        chain = self._config_chain(value, config_env, file)
                        # A name re-assigned to something else stops being settings (cfg = load_eval_config()).
                        config_env[target.id] = chain
            if isinstance(item, ast.For) and isinstance(item.target, ast.Name):
                chain = self._config_chain(item.iter, config_env, file)
                if chain:
                    config_env[item.target.id] = (*chain, '*')
            if isinstance(item, ast.With):
                for withitem in item.items:
                    if isinstance(withitem.optional_vars, ast.Name):
                        found = self.class_of_expr(file, withitem.context_expr)
                        if found:
                            types[withitem.optional_vars.id] = found
        for item in own:
            for key in self._keys_of(item):
                uses = self.identifiers[key.value]
                if len(uses) < 12 and not any(u['function'] == anchor for u in uses):
                    uses.append({'function': anchor, 'line': key.lineno})
            if isinstance(item, ast.Call):
                self._call(file, record, item, types, cls)
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                self._string(file, record, item)
        self._config_reads(file, record, own, config_env)
        self._self_refs(file, record, own, cls)

    @staticmethod
    def _keys_of(item):
        found = []
        if isinstance(item, ast.Dict):
            found = [k for k in item.keys if k is not None]
        elif isinstance(item, ast.Subscript):
            found = [item.slice]
        return [k for k in found if isinstance(k, ast.Constant) and isinstance(k.value, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{3,}', k.value)]

    # ---- calls
    def _add_edge(self, source, target, line, conf, kind='call'):
        if not target or target == source:
            return
        key = (source, target, kind)
        edge = self.calls.get(key)
        if edge is None:
            self.calls[key] = {'from': source, 'to': target, 'lines': [line], 'conf': conf, 'kind': kind}
        else:
            if line not in edge['lines'] and len(edge['lines']) < 6:
                edge['lines'].append(line)
            order = {'exact': 0, 'inferred': 1, 'guess': 2}
            if order.get(conf, 3) < order.get(edge['conf'], 3):
                edge['conf'] = conf

    def _callable_anchor(self, anchor: str) -> str | None:
        """A class is called through __init__ when it has one."""
        record = self.symbols.get(anchor)
        if not record:
            return None
        if record['kind'] == 'class':
            return f"{record['file']}::{record['qual']}.__init__" if f"{record['file']}::{record['qual']}.__init__" in self.symbols else anchor
        return anchor

    def _call(self, file, record, node: ast.Call, types, cls):
        source, func = record['anchor'], node.func
        if isinstance(func, ast.Call) and isinstance(func.func, ast.Name) and func.func.id == 'getattr' and func.args:
            # getattr(self, '_step_' + name)(ctx): every method of the class that starts with the literal prefix.
            if len(func.args) > 1 and isinstance(func.args[1], ast.BinOp) and isinstance(func.args[1].left, ast.Constant) and cls:
                prefix = func.args[1].left.value
                for other, rec in self.symbols.items():
                    if rec['file'] == file and rec['cls'] == self.symbols[cls]['qual'] and rec['name'].startswith(prefix):
                        self._add_edge(source, other, node.lineno, 'inferred', 'dynamic')
            return
        if isinstance(func, ast.Name):
            scope = record['qual'].split('.') if record['qual'] != '<module>' else []
            for depth in range(len(scope), -1, -1):
                candidate = f"{file}::{'.'.join([*scope[:depth], func.id])}"
                if candidate in self.symbols and self.symbols[candidate]['kind'] in {'function', 'nested', 'class'}:
                    self._add_edge(source, self._callable_anchor(candidate), node.lineno, 'exact')
                    return
            target = self.modules[file]['imports'].get(func.id)
            if target and target[0] == 'symbol':
                self._add_edge(source, self._callable_anchor(f'{target[1]}::{target[2]}'), node.lineno, 'exact')
            self._collection_call(file, record, node, func.id)
            return
        if not isinstance(func, ast.Attribute):
            return
        attr, base = func.attr, func.value
        found, conf = None, 'exact'
        if isinstance(base, ast.Name) and base.id in {'self', 'cls'} and cls:
            found = self.find_method(cls, attr)
        elif isinstance(base, ast.Name) and self.modules[file]['imports'].get(base.id, ('',))[0] == 'module':
            found = self._callable_anchor(f"{self.modules[file]['imports'][base.id][1]}::{attr}")
        elif isinstance(base, ast.Name) and self.resolve_class(file, base.id):
            found = self.find_method(self.resolve_class(file, base.id), attr)
        if not found:
            owner = self._expr_class(file, base, types, cls)
            if owner:
                found, conf = self.find_method(owner, attr), 'inferred'
        if not found and attr not in GENERIC and not attr.startswith('__'):
            candidates = [a for a in self.by_name.get(attr, []) if self.symbols[a]['kind'] in {'method', 'function'}]
            if len(candidates) == 1:
                found, conf = candidates[0], 'guess'
        self._add_edge(source, found, node.lineno, conf)
        self._collection_call(file, record, node, attr)

    def _expr_class(self, file, base, types, cls) -> str | None:
        if isinstance(base, ast.Name):
            if base.id in types:
                return types[base.id]
            local = self.instances.get(f'{file}::{base.id}')
            imported = self.modules[file]['imports'].get(base.id)
            if not local and imported and imported[0] == 'symbol':
                local = self.instances.get(f'{imported[1]}::{imported[2]}')
            return local or self._by_convention(base.id)
        if isinstance(base, ast.Attribute):
            if isinstance(base.value, ast.Name) and base.value.id == 'self' and cls:
                return self.class_attr_types.get(cls, {}).get(base.attr) or self._by_convention(base.attr)
            return self._by_convention(base.attr)
        return None

    def _by_convention(self, name):
        found = CONVENTIONS.get(name)
        return found if found in self.symbols else None

    def _self_refs(self, file, record, own, cls):
        """`self.method` passed around without being called (route tables, tool callbacks) is a reference edge."""
        if not cls:
            return
        called = {id(n.func) for n in own if isinstance(n, ast.Call)}
        for item in own:
            if isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name) and item.value.id == 'self' and isinstance(item.ctx, ast.Load) and id(item) not in called:
                found = self.find_method(cls, item.attr)
                if found and found != record['anchor']:
                    self._add_edge(record['anchor'], found, item.lineno, 'exact', 'ref')

    # ---- collections, reason codes, prompt names
    def _collection_call(self, file, record, node: ast.Call, name: str):
        """Store.one('sessions', ...) and collection('chunks').find(...) with a literal name are reads or writes of that collection."""
        use = {'function': record['anchor'], 'line': node.lineno}
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) and func.value.func.id == 'collection':
            inner = func.value.args[0] if func.value.args else None
            if isinstance(inner, ast.Constant) and isinstance(inner.value, str):
                self.collection_uses.append({**use, 'collection': inner.value, 'mode': 'write' if name in STORE_WRITES or name.startswith(('insert', 'update', 'delete', 'replace', 'create')) else 'read'})
            return
        first = node.args[0] if node.args else None
        if name in {'note', 'upload_reason'} and first is not None:
            # note('circuit_open' if cooling else 'no_headroom') raises either code.
            for sub in ast.walk(first):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value:
                    self.reason_raises.append({'code': sub.value, 'function': record['anchor'], 'line': node.lineno})
            return
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            return
        value = first.value
        if name == 'collection':
            self.known_collections.add(value)
            self.collection_uses.append({**use, 'collection': value, 'mode': 'ref'})
        elif name in STORE_READS | STORE_WRITES and isinstance(func, ast.Attribute):
            receiver = ast.unparse(func.value)
            if value in self.known_collections or 'store' in receiver.lower() or value.startswith(('obs_', 'eval_')):
                self.known_collections.add(value)
                self.collection_uses.append({**use, 'collection': 'sessions' if name == 'reserve' else value, 'mode': 'write' if name in STORE_WRITES else 'read'})
        elif name == '_decline' and value:
            self.reason_raises.append({'code': self.decline_codes.get(value, value), 'function': record['anchor'], 'line': node.lineno, 'via': value})

    def _string(self, file, record, node):
        if node.value in self.watch:
            self.string_uses.append({'value': node.value, 'function': record['anchor'], 'line': node.lineno})

    # ---- config reads
    def _config_chain(self, node, env, file='') -> tuple | None:
        """The settings path an expression reads, e.g. cfg.router['agent'] -> ('router', 'agent'); None when it is not settings."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'get_settings':
            return ()
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            # `cfg` and `settings` are the app settings only inside app/; eval/ has its own cfg object.
            return () if node.id in {'cfg', 'settings'} and file.startswith('app/') else None
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == 'self' and node.attr in {'settings', 'cfg'} and file.startswith('app/'):
                return ()
            base = self._config_chain(node.value, env, file)
            return None if base is None else (*base, node.attr)
        if isinstance(node, ast.Subscript):
            base = self._config_chain(node.value, env, file)
            if base is None:
                return None
            index = node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, (str, int)):
                return (*base, index.value)
            # prefix + 'min_score': a computed name that ends in a known word keeps that word as a hint.
            if isinstance(index, ast.BinOp) and isinstance(index.right, ast.Constant) and isinstance(index.right.value, str):
                return (*base, '*' + index.right.value)
            return (*base, '*')
        return None

    def _config_reads(self, file, record, own, env):
        chains = {}
        for item in own:
            if isinstance(item, (ast.Attribute, ast.Subscript)):
                chain = self._config_chain(item, env, file)
                if chain:
                    chains[id(item)] = (item, chain)
        # A chain that is only the front part of a longer one (cfg.router in cfg.router['order']) is not a read of its own.
        inner = set()
        for item, _ in chains.values():
            current = item.value
            while isinstance(current, (ast.Attribute, ast.Subscript)):
                inner.add(id(current))
                current = current.value
        for key, (item, chain) in chains.items():
            if key not in inner and chain[0] != 'secrets':
                self.config_reads.append({'chain': chain, 'function': record['anchor'], 'line': item.lineno})




# ------------------------------------------------------------------ config + prompt index

class ConfigIndex:
    """Every key of config/*.yaml, config/flows/*.yaml and config/ui.json with its file and line."""

    def __init__(self):
        self.keys: dict[tuple[str, str], dict] = {}   # (file, dotted path) -> record
        self.section_file: dict[str, str] = {}
        for path in CONFIG_FILES:
            self._load(path)
        settings = ROOT / 'config/settings.yaml'
        for key in yaml.safe_load(settings.read_text(encoding='utf-8')):
            self.section_file[key] = rel(settings)
        for path in CONFIG_FILES:
            if path.name != 'settings.yaml' and path.parent.name != 'flows':
                self.section_file.setdefault(path.stem, rel(path))
        self.section_file['flows'] = 'config/flows'

    def _load(self, path: Path):
        text = path.read_text(encoding='utf-8')
        try:
            root = yaml.compose(text)
        except yaml.YAMLError:
            return
        self._walk(rel(path), root, (), set())

    def _walk(self, file: str, node, path: tuple, seen: set):
        if node is None or id(node) in seen:
            return
        seen = seen | {id(node)}
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                if not isinstance(key, yaml.ScalarNode):
                    continue
                here = (*path, str(key.value))
                self._record(file, here, key.start_mark.line + 1, value)
                self._walk(file, value, here, seen)
        elif isinstance(node, yaml.SequenceNode) and path:
            for index, value in enumerate(node.value):
                if isinstance(value, yaml.MappingNode):
                    ident = next((v.value for k, v in value.value if isinstance(k, yaml.ScalarNode) and k.value in {'id', 'name', 'intent'} and isinstance(v, yaml.ScalarNode)), None)
                    here = (*path[:-1], f'{path[-1]}[{ident if ident else index}]')
                    self._record(file, here, value.start_mark.line + 1, value)
                    self._walk(file, value, here, seen)

    def _record(self, file, path, line, value):
        preview = None
        secret = SECRET_WORDS.search(path[-1])
        if isinstance(value, yaml.ScalarNode) and not secret:
            preview = str(value.value)[:70]
        elif isinstance(value, yaml.SequenceNode) and all(isinstance(v, yaml.ScalarNode) for v in value.value) and not secret:
            preview = '[' + ', '.join(str(v.value) for v in value.value[:6]) + (', ...' if len(value.value) > 6 else '') + ']'
        self.keys[(file, '.'.join(path))] = {'file': file, 'key': '.'.join(path), 'line': line, 'value': preview,
                                            'type': 'mapping' if isinstance(value, yaml.MappingNode) else 'list' if isinstance(value, yaml.SequenceNode) else 'scalar',
                                            'depth': len(path), 'readers': []}

    def file_for(self, chain: tuple) -> tuple[str | None, tuple]:
        """(config file, key path inside it) for a code-side chain such as ('router', 'agent', 'escalation')."""
        section, rest = chain[0], chain[1:]
        if section == 'flows':
            if not rest or rest[0] == '*':
                return None, ()
            return f'config/flows/{rest[0]}.yaml', rest[1:]
        file = self.section_file.get(section)
        if file is None:
            return None, ()
        return (file, chain if file.endswith('settings.yaml') else rest)

    def attach(self, chain: tuple, reader: dict):
        """Record `reader` on the key it reads. A computed name (a loop variable, prefix + 'min_score') is recorded on the keys it can reach, marked dynamic."""
        file, rest = self.file_for(chain)
        if not file or not rest:
            return None
        fixed = []
        for part in rest:
            if isinstance(part, str) and part.startswith('*'):
                hint = part[1:]
                parent = '.'.join(fixed)
                prefix = parent + '.' if parent else ''
                children = [rec for (f, k), rec in self.keys.items() if f == file and k.startswith(prefix) and '.' not in k[len(prefix):] and (not hint or k.endswith(hint))]
                targets = children if 0 < len(children) <= 40 else []
                for rec in targets:
                    rec['readers'].append({**reader, 'dynamic': True})
                owner = self.keys.get((file, parent))
                if owner and not targets:
                    owner['readers'].append({**reader, 'dynamic': True})
                return targets[0] if targets else owner
            fixed.append(str(part))
        record = self.keys.get((file, '.'.join(fixed)))
        if record:
            record['readers'].append({**reader, 'dynamic': False})
            return record
        # The chain went past the config (a method call such as .get): the longest key that exists is what is read.
        for size in range(len(fixed) - 1, 0, -1):
            record = self.keys.get((file, '.'.join(fixed[:size])))
            if record:
                record['readers'].append({**reader, 'dynamic': False})
                return record
        return None

def read_prompts() -> dict[str, dict]:
    prompts = {}
    for path in sorted(PROMPT_DIR.iterdir()):
        if not path.is_file():
            continue
        text = path.read_text(encoding='utf-8')
        variables = []
        for number, line in enumerate(text.splitlines(), 1):
            for name in re.findall(r'\{\{(\w+)\}\}', line):
                variables.append({'name': '{{' + name + '}}', 'line': number})
            for name in re.findall(r'(?<![{])\{(\w+)\}(?![}])', line):
                variables.append({'name': '{' + name + '}', 'line': number})
        prompts[path.stem] = {'file': rel(path), 'stem': path.stem, 'lines': len(text.splitlines()), 'first': text.strip().splitlines()[0][:100] if text.strip() else '', 'variables': variables, 'readers': []}
    return prompts


# ------------------------------------------------------------------ frontend index (regex, not ast)

JS_FUNC = re.compile(r'^[ \t]*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)', re.M)
JS_CONST = re.compile(r'^[ \t]*(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_]\w*)\s*=>', re.M)
JS_IMPORT = re.compile(r"import\s+(?:[^'\"]+?\s+from\s+)?['\"](\.[^'\"]+)['\"]")
JS_API = re.compile(r"\b(useObsQuery|useObsPages|useObsDetail|useEvalQuery|api|post|obsGet|evalGet)\(\s*(?:[A-Za-z_.]+\s*,\s*)?[`'\"](/[^`'\"]*)[`'\"]")
JS_FETCH = re.compile(r"(?:fetch|sendBeacon)\(\s*[`'\"](/api/[^`'\"?]*)")
JS_ROUTE = re.compile(r'<Route\s+(?:index|path="([^"]*)")[^>]*element=\{<(?:Suspense[^>]*><)?([A-Za-z]\w*)')


class FrontIndex:
    def __init__(self):
        self.files: dict[str, dict] = {}
        self.symbols: dict[str, dict] = {}
        self.imports: list[dict] = []
        self.api_calls: list[dict] = []
        self.routes: list[dict] = []
        for path in sorted(FRONTEND.rglob('*')):
            if path.suffix in {'.js', '.jsx'}:
                self._file(path)

    def _file(self, path: Path):
        name = rel(path)
        text = path.read_text(encoding='utf-8')
        self.files[name] = {'file': name, 'lines': len(text.splitlines())}
        self.symbols[name] = {'anchor': name, 'kind': 'module', 'name': path.name, 'qual': '', 'file': name, 'line': 1, 'doc': '', 'cls': None}
        indent = {}
        for regex in (JS_FUNC, JS_CONST):
            for match in regex.finditer(text):
                line = text.count('\n', 0, match.start()) + 1
                anchor = f'{name}::{match.group(1)}'
                indent[anchor] = len(match.group(0)) - len(match.group(0).lstrip())
                self.symbols.setdefault(anchor, {'anchor': anchor, 'kind': 'component' if match.group(1)[0].isupper() else 'function', 'name': match.group(1), 'qual': match.group(1), 'file': name, 'line': line, 'doc': self._comment_before(text, match.start()), 'cls': None})
        for match in JS_IMPORT.finditer(text):
            target = self._resolve(path, match.group(1))
            if target:
                self.imports.append({'from': name, 'to': target, 'line': text.count('\n', 0, match.start()) + 1})
        # The owner of a fetch is the nearest enclosing top-level or hook-level function (indent 0 or 2), not a small arrow function inside it.
        owners = sorted((s['line'], s['anchor']) for s in self.symbols.values() if s['file'] == name and s['kind'] != 'module' and indent.get(s['anchor'], 0) <= 2)
        for regex in (JS_API, JS_FETCH):
            for match in regex.finditer(text):
                line = text.count('\n', 0, match.start()) + 1
                owner = next((a for ln, a in reversed(owners) if ln <= line), name)
                route = match.group(2) if regex is JS_API else match.group(1)
                route = re.sub(r'\$\{[^}]*\}', '{id}', route).split('$')[0]
                helper = match.group(1) if regex is JS_API else 'fetch'
                prefix = '/api/eval' if helper in {'useEvalQuery', 'evalGet'} else '/api/obs' if helper in {'useObsQuery', 'useObsPages', 'useObsDetail', 'obsGet'} else '/api' if helper in {'api', 'post'} else ''
                self.api_calls.append({'from': owner, 'file': name, 'line': line, 'helper': helper, 'path': route if route.startswith('/api') else prefix + route})
        for match in JS_ROUTE.finditer(text):
            component = match.group(2)
            if component == 'Suspense':
                line_text = text[match.start():text.find('\n', match.start())]
                inner = re.findall(r'<([A-Z]\w+)\s*/>(?=\s*</Suspense>)', line_text)
                component = inner[-1] if inner else component
            self.routes.append({'file': name, 'line': text.count('\n', 0, match.start()) + 1, 'path': match.group(1) or '(index)', 'component': component})

    @staticmethod
    def _comment_before(text: str, pos: int) -> str:
        before = text[:pos].rstrip().splitlines()
        if not before:
            return ''
        last = before[-1].strip()
        if last.startswith('//'):
            return last.lstrip('/').strip()
        if last.endswith('*/'):
            for line in reversed(before):
                cleaned = line.strip().lstrip('/*').strip().rstrip('*/').strip()
                if cleaned:
                    return cleaned
        return ''

    @staticmethod
    def _resolve(path: Path, ref: str) -> str | None:
        base = (path.parent / ref).resolve()
        for candidate in (base, base.with_suffix('.js'), base.with_suffix('.jsx'), base / 'index.js', base / 'index.jsx'):
            if candidate.is_file() and candidate.suffix in {'.js', '.jsx'}:
                return rel(candidate)
        return None


# ------------------------------------------------------------------ routes, tools, checks, metrics, router steps

def find_routes(py: PyIndex) -> list[dict]:
    """HTTP routes: decorators, add_api_route calls, and (path, method/handler) tuples in route tables."""
    routes = []
    for file in ('app/api.py', 'app/obs_api.py', 'app/eval_api.py', 'app/main.py'):
        tree = py.modules[file]['tree']
        prefix = ''
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'APIRouter':
                for kw in node.keywords:
                    if kw.arg == 'prefix' and isinstance(kw.value, ast.Constant):
                        prefix = kw.value.value
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in {'get', 'post', 'put', 'delete'} and dec.args and isinstance(dec.args[0], ast.Constant):
                        anchor = next((a for a, r in py.symbols.items() if r['file'] == file and r['line'] == node.lineno), None)
                        routes.append({'method': dec.func.attr.upper(), 'path': prefix + dec.args[0].value, 'file': file, 'line': dec.lineno, 'handler': anchor})
            if isinstance(node, ast.Tuple) and node.elts and isinstance(node.elts[0], ast.Constant) and isinstance(node.elts[0].value, str) and node.elts[0].value.startswith('/'):
                method = next((e.value for e in node.elts if isinstance(e, ast.Constant) and e.value in {'GET', 'POST', 'PUT', 'DELETE'}), 'GET')
                target = next((e for e in node.elts if isinstance(e, ast.Attribute)), None)
                handler = None
                if target is not None and isinstance(target.value, ast.Name):
                    if target.value.id == 'self':
                        handler = next((a for a, r in py.symbols.items() if r['file'] == file and r['qual'].endswith('.' + target.attr) and r['kind'] == 'method'), None)
                    else:
                        imported = py.modules[file]['imports'].get(target.value.id)
                        handler = imported and f'{imported[1]}::{target.attr}'
                routes.append({'method': method, 'path': prefix + node.elts[0].value, 'file': file, 'line': node.lineno, 'handler': handler})
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_api_route' and node.args and isinstance(node.args[0], ast.Constant) and file == 'app/main.py':
                handler = None
                if len(node.args) > 1 and isinstance(node.args[1], ast.Name):
                    handler = f'{file}::{node.args[1].id}'
                routes.append({'method': 'GET', 'path': node.args[0].value, 'file': file, 'line': node.lineno, 'handler': handler})
    return [r for r in routes if r['handler'] is None or r['handler'] in py.symbols or r['file'] == 'app/main.py']


def find_tools(py: PyIndex, config: ConfigIndex) -> list[dict]:
    """The tools of Registry._build, with the callback they run and who may see them (Registry.visible, observability.account_tools)."""
    file = 'app/tools/registry.py'
    tree = py.modules[file]['tree']
    build = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_build')
    visible = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'visible')
    strings = lambda node: [e.value for e in ast.walk(node) if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    public, mine, verified_only, in_flow, collecting = [], [], [], [], []
    for stmt in visible.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == 'mine':
                mine = strings(stmt.value)
            elif stmt.targets[0].id == 'public':
                public = strings(stmt.value)
            elif stmt.targets[0].id == 'names':
                in_flow = strings(stmt.value)
        elif isinstance(stmt, ast.If):
            for inner in ast.walk(stmt):
                if isinstance(inner, ast.Return) and isinstance(inner.value, ast.BinOp):
                    verified_only = [s for s in strings(inner.value) if s not in {'start_authentication'}]
                if isinstance(inner, ast.AugAssign):
                    collecting = strings(inner.value)
    account_tools = ast.literal_eval(next(n for n in ast.walk(py.modules['app/config.py']['tree']) if False)) if False else []
    key = config.keys.get(('config/observability.yaml', 'account_tools'))
    if key and key['value']:
        account_tools = [t.strip() for t in key['value'].strip('[]').split(',')]
    tools = []
    registry_class = 'Registry'
    for node in ast.walk(build):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Tuple)):
                    continue
                name = k.value
                schema = v.elts[0].id if isinstance(v.elts[0], ast.Name) else None
                edges = [e for e in py.calls.values() if e['from'] == f'{file}::{registry_class}._build' and k.lineno in e['lines']]
                callback = [e['to'] for e in edges if e['to'] != f'{file}::{registry_class}._build']
                in_public = name in public
                tools.append({
                    'name': name, 'file': file, 'line': k.lineno, 'schema': f'{file}::{schema}' if schema else None, 'callbacks': callback,
                    'description_key': f'conversation.tools.{name}',
                    'guest': in_public and name not in mine, 'needs_uploads': name in mine,
                    'verified_only': name in verified_only or name.endswith('_set_slots') or name in {'flow_summary'} and False,
                    'in_open_request': name in in_flow or name in collecting, 'collecting_only': name in collecting,
                    'login_checked_at_run': name in account_tools,
                })
    return tools


def find_router_steps(py: PyIndex) -> list[dict]:
    order = yaml.safe_load((ROOT / 'config/router.yaml').read_text(encoding='utf-8'))['order']
    steps = []
    for position, name in enumerate(order, 1):
        anchor = f'app/chat.py::Chat._step_{name}'
        record = py.symbols.get(anchor)
        steps.append({'position': position, 'name': name, 'anchor': anchor, 'line': record['line'] if record else None})
    return steps


def find_checks(py: PyIndex) -> list[dict]:
    tree = py.modules['eval/checks.py']['tree']
    order = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'CHECKS':
            order = [e.id for e in node.value.elts if isinstance(e, ast.Name)]
    return [{'name': n.removeprefix('check_'), 'anchor': f'eval/checks.py::{n}', 'position': i} for i, n in enumerate(order, 1)]


def find_metrics(py: PyIndex) -> list[dict]:
    """Metric names as the keys metrics.py puts in its result dicts (hit@{k} is the pattern for hit_k)."""
    file, found = 'eval/metrics.py', []
    tree = py.modules[file]['tree']
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.endswith('_metrics'):
            for inner in ast.walk(node):
                keys = []
                if isinstance(inner, ast.Dict):
                    keys = [(k, k.lineno) for k in inner.keys if k is not None]
                elif isinstance(inner, ast.DictComp):
                    keys = [(inner.key, inner.lineno)]
                elif isinstance(inner, ast.Assign) and isinstance(inner.targets[0], ast.Subscript):
                    keys = [(inner.targets[0].slice, inner.lineno)]
                for key, line in keys:
                    name = key.value if isinstance(key, ast.Constant) else ast.unparse(key).replace("f'", '').replace("'", '') if isinstance(key, ast.JoinedStr) else None
                    if name and not name.startswith('**'):
                        found.append({'name': name, 'function': f'{file}::{node.name}', 'file': file, 'line': line})
    return found


# ------------------------------------------------------------------ the whole index

class CodeMap:
    """Everything the diagrams and the viewer need, built once; `resolve(anchor)` turns an anchor into file, line and a one-line description."""

    def __init__(self):
        self.prompts = read_prompts()
        self.config = ConfigIndex()
        codes = {key.split('.')[1] for (file, key) in self.config.keys if file == 'config/reasons.yaml' and key.count('.') == 1 and key.split('.')[0] in {'turn_reasons', 'upload_reasons'}}
        self.tool_names = {key.split('.')[1] for (file, key) in self.config.keys if file == 'config/conversation.yaml' and key.startswith('tools.') and key.count('.') == 1}
        self.py = PyIndex(watch=set(self.prompts) | codes | self.tool_names)
        self.py.build()
        self.front = FrontIndex()
        self._attach_readers()
        self.routes = find_routes(self.py)
        self.tools = find_tools(self.py, self.config)
        self.router_steps = find_router_steps(self.py)
        self.checks = find_checks(self.py)
        self.metrics = find_metrics(self.py)
        self.callers: dict[str, list[dict]] = defaultdict(list)
        for edge in self.py.calls.values():
            self.callers[edge['to']].append({'from': edge['from'], 'lines': edge['lines'], 'conf': edge['conf'], 'kind': edge['kind']})
        self.collections = self._collections()
        self.reason_codes = self._reason_codes()

    def _attach_readers(self):
        dynamic_prompt_readers = []
        for read in self.py.config_reads:
            chain, reader = read['chain'], {'function': read['function'], 'line': read['line']}
            if chain[0] == 'prompts':
                name = chain[1] if len(chain) > 1 else '*'
                if name in self.prompts:
                    self.prompts[name]['readers'].append({**reader, 'how': 'cfg.prompts[...]'})
                else:
                    dynamic_prompt_readers.append(reader)
            else:
                self.config.attach(chain, reader)
        self.tool_mentions: dict[str, list[dict]] = defaultdict(list)
        for use in self.py.string_uses:
            if use['value'] in self.prompts and '_' in use['value']:
                self.prompts[use['value']]['readers'].append({'function': use['function'], 'line': use['line'], 'how': 'name used as a string'})
            if use['value'] in self.tool_names:
                self.tool_mentions[use['value']].append({'function': use['function'], 'line': use['line']})
        loader = next((i + 1 for i, line in enumerate((ROOT / 'app/config.py').read_text(encoding='utf-8').splitlines()) if 'prompts' in line and 'iterdir' in line), None)
        for prompt in self.prompts.values():
            if loader:
                prompt['loader'] = {'function': 'app/config.py::load_settings', 'line': loader}
        self.dynamic_prompt_readers = dynamic_prompt_readers

    def _collections(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        db_lines = {}
        # A table's "definition" is the line of its name in app/db.py TABLES / EVAL_TABLES.
        text = (ROOT / 'app/db.py').read_text(encoding='utf-8').splitlines()
        for number, line in enumerate(text, 1):
            if re.match(r'\s*(TABLES|EVAL_TABLES|"\w+")', line) or line.startswith('          "'):
                for name in re.findall(r'"(\w+)"', line):
                    if name in self.py.known_collections:
                        db_lines.setdefault(name, number)
        for use in self.py.collection_uses:
            row = out.setdefault(use['collection'], {'name': use['collection'], 'file': 'app/db.py' if use['collection'] in db_lines else use['function'].split('::')[0],
                                                     'line': db_lines.get(use['collection']), 'readers': [], 'writers': [], 'refs': []})
            bucket = {'read': 'readers', 'write': 'writers', 'ref': 'refs'}[use['mode']]
            row[bucket].append({'function': use['function'], 'line': use['line']})
        for name, line in db_lines.items():
            out.setdefault(name, {'name': name, 'file': 'app/db.py', 'line': line, 'readers': [], 'writers': [], 'refs': []})
        for row in out.values():
            if row['line'] is None:
                first = next((u for u in [*row['writers'], *row['readers'], *row['refs']]), None)
                row['file'], row['line'] = (first['function'].split('::')[0], first['line']) if first else ('app/db.py', 1)
            # A bare collection('x') reference is dropped when the same function also has a typed read or write of it.
            typed = {u['function'] for u in [*row['readers'], *row['writers']]}
            row['refs'] = [u for u in row['refs'] if u['function'] not in typed]
        return out

    def _reason_codes(self) -> dict[str, dict]:
        out = {}
        for (file, key), record in self.config.keys.items():
            if file == 'config/reasons.yaml' and key.count('.') == 1 and key.split('.')[0] in {'turn_reasons', 'upload_reasons'}:
                code = key.split('.')[1]
                out[code] = {'code': code, 'file': file, 'line': record['line'], 'kind': key.split('.')[0], 'raised': [], 'mentioned': []}
        for raise_ in self.py.reason_raises:
            row = out.setdefault(raise_['code'], {'code': raise_['code'], 'file': None, 'line': None, 'kind': 'undefined', 'raised': [], 'mentioned': []})
            if {'function': raise_['function'], 'line': raise_['line']} not in row['raised']:
                row['raised'].append({'function': raise_['function'], 'line': raise_['line']})
        for use in self.py.string_uses:
            row = out.get(use['value'])
            if row is not None and not any(r['function'] == use['function'] for r in row['raised']):
                row.setdefault('mentioned', []).append({'function': use['function'], 'line': use['line']})
        return out

    # ---- anchors
    def resolve(self, anchor: str) -> dict | None:
        """{'anchor', 'file', 'line', 'label', 'kind', 'doc', 'value'} for an anchor, or None when it no longer resolves."""
        if anchor.startswith('collection:'):
            row = self.collections.get(anchor.split(':', 1)[1])
            return row and {'anchor': anchor, 'file': row['file'], 'line': row['line'], 'label': row['name'], 'kind': 'data', 'doc': 'SQLite table or Qdrant collection', 'value': None}
        if anchor.startswith('route:'):
            method, path = anchor[6:].split(' ', 1)
            row = next((r for r in self.routes if r['method'] == method and r['path'] == path), None)
            return row and {'anchor': anchor, 'file': row['file'], 'line': row['line'], 'label': f'{method} {path}', 'kind': 'route', 'doc': '', 'value': None}
        if anchor.startswith('tool:'):
            row = next((t for t in self.tools if t['name'] == anchor[5:]), None)
            return row and {'anchor': anchor, 'file': row['file'], 'line': row['line'], 'label': row['name'], 'kind': 'tool', 'doc': '', 'value': None}
        if '::' not in anchor:
            if anchor in self.py.symbols:
                return self._py(anchor)
            if anchor in self.front.symbols:
                return self._front(anchor)
            if (ROOT / anchor).is_file():
                return {'anchor': anchor, 'file': anchor, 'line': 1, 'label': Path(anchor).name, 'kind': 'file', 'doc': self.prompts.get(Path(anchor).stem, {}).get('first', '') if anchor.startswith('prompts/') else '', 'value': None}
            return None
        file, name = anchor.split('::', 1)
        if anchor in self.py.symbols:
            return self._py(anchor)
        if anchor in self.front.symbols:
            return self._front(anchor)
        record = self.config.keys.get((file, name))
        if record:
            return {'anchor': anchor, 'file': file, 'line': record['line'], 'label': name, 'kind': 'config', 'doc': '', 'value': record['value']}
        if file.startswith('prompts/') and (ROOT / file).is_file():
            line = next((v['line'] for p in self.prompts.values() if p['file'] == file for v in p['variables'] if v['name'] == name), None)
            return {'anchor': anchor, 'file': file, 'line': line, 'label': name, 'kind': 'prompt', 'doc': '', 'value': None} if line else None
        return None

    def _py(self, anchor):
        r = self.py.symbols[anchor]
        return {'anchor': anchor, 'file': r['file'], 'line': r['line'], 'label': r['qual'] or Path(r['file']).name, 'kind': r['kind'], 'doc': r['doc'], 'value': None}

    def _front(self, anchor):
        r = self.front.symbols[anchor]
        return {'anchor': anchor, 'file': r['file'], 'line': r['line'], 'label': r['qual'] or Path(r['file']).name, 'kind': r['kind'], 'doc': r['doc'], 'value': None}


# ------------------------------------------------------------------ diagram DSL and Mermaid renderers

COLOURS = {   # kind -> (fill, stroke, text)
    'code': ('#d1fae5', '#047857', '#064e3b'),
    'config': ('#dbeafe', '#1d4ed8', '#1e3a8a'),
    'model': ('#ffedd5', '#c2410c', '#7c2d12'),
    'data': ('#e5e7eb', '#4b5563', '#111827'),
}
COLOURS['stub'] = ('#ffffff', '#6b7280', '#374151')
SEQ_BOX = {'code': 'rgb(209,250,229)', 'config': 'rgb(219,234,254)', 'model': 'rgb(255,237,213)', 'data': 'rgb(229,231,235)'}
KIND_ALIAS = {'prompt': 'model', 'store': 'data', 'ext': 'model'}
LEGEND = 'Colours: green = decided by code, blue = decided by config, orange = prompt or model, grey = data store.'
REF = re.compile(r'\[\[(@?)([^\]]+)\]\]')


def ref_anchors(text: str) -> list[str]:
    """The anchors written as [[anchor]] (or [[@anchor]], which shows only file:line) in a label."""
    return [match[1] for match in REF.findall(text or '')]


def mm(text) -> str:
    """Text that is safe inside a quoted Mermaid label or a sequence message."""
    return str(text).replace('"', "'").replace(';', ',').replace('#', '#35;').replace('<', '#lt;').replace('>', '#gt;')


class Diagram:
    """One diagram: nodes (each an anchor), edges and raw sequence lines. Lines, files and doc text come from the code map at render time."""

    def __init__(self, slug: str, title: str, kind: str = 'flowchart', intro: str = '', direction: str = 'TB'):
        self.slug, self.title, self.kind, self.intro, self.direction = slug, title, kind, intro, direction
        self.nodes: dict[str, dict] = {}
        self.items: list[tuple] = []
        self._group: str | None = None
        self.extra = ''
        self.family = title                       # the whole figure; its parts share it
        self.part: dict | None = None             # {'i': 1, 'n': 3, 'title': '...'} when this diagram is one part of a split figure
        self.handoffs: list[dict] = []            # arrows that leave this part, for the table

    def group(self, title: str | None):
        self._group = title
        return self

    def n(self, nid: str, anchor: str, kind: str = 'code', label: str | None = None, cfg=(), note: str = '', example: str = ''):
        self.nodes[nid] = {'id': nid, 'anchor': anchor, 'kind': KIND_ALIAS.get(kind, kind), 'label': label, 'cfg': list(cfg), 'note': note, 'example': example, 'group': self._group}
        return nid

    def stub(self, nid: str, anchor: str, label: str, goto: str, note: str = ''):
        """A box that says the figure continues in another part; it carries the file:line of the box it leads to."""
        self.nodes[nid] = {'id': nid, 'anchor': anchor, 'kind': 'stub', 'label': label, 'cfg': [], 'note': note, 'example': '', 'group': None, 'goto': goto}
        return nid

    def e(self, a: str, b: str, label: str = '', type: str = 'call'):
        self.items.append(('edge', a, b, label, type))

    def raw(self, text: str):
        self.items.append(('raw', text))

    def anchors(self) -> list[str]:
        """Every anchor the diagram depends on: nodes, their config keys, and [[anchor]] references in labels and raw lines."""
        found = []
        for node in self.nodes.values():
            found.append(node['anchor'])
            found.extend(node['cfg'])
            found.extend(ref_anchors(node['label']) + ref_anchors(node['example']) + ref_anchors(node['note']))
        for item in self.items:
            text = item[3] if item[0] == 'edge' else item[1]
            found.extend(ref_anchors(text))
        return list(dict.fromkeys(found))


def wrap_text(text: str, width: int) -> list[str]:
    """Words onto lines of at most `width` characters (a longer word keeps its own line)."""
    lines, current = [], ''
    for word in str(text).split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f'{current} {word}'.strip()
    if current:
        lines.append(current)
    return lines or ['']


def even_chunks(items: list, count: int) -> list[list]:
    size = -(-len(items) // count)
    return [items[i:i + size] for i in range(0, len(items), size)]


def split_flowchart(d: Diagram, max_nodes: int) -> list[Diagram]:
    """Cut a flowchart with more than `max_nodes` boxes into parts, along its groups, so that fit-to-screen stays readable.

    An arrow that crosses parts keeps its name and ends in a dashed box ("part 2: ...") that leads to the other part; the part's table lists each hand-off."""
    if len(d.nodes) <= max_nodes:
        return [d]
    members: dict = {}
    for node in d.nodes.values():
        members.setdefault(node['group'], []).append(node['id'])
    chunks: list[tuple[list, list]] = []
    titles, ids = [], []
    for key, group_ids in members.items():
        pieces = [group_ids] if len(group_ids) <= max_nodes else even_chunks(group_ids, -(-len(group_ids) // max_nodes))
        for piece in pieces:
            if ids and len(ids) + len(piece) > max_nodes:
                chunks.append((titles, ids))
                titles, ids = [], []
            if key not in titles:
                titles.append(key)
            ids = ids + piece
    if ids:
        chunks.append((titles, ids))
    if len(chunks) == 1:
        return [d]
    part_of = {nid: i for i, (_, group_ids) in enumerate(chunks) for nid in group_ids}
    names = [(' + '.join(t for t in chunk_titles if t) or 'main')[:60] for chunk_titles, _ in chunks]
    parts = []
    for i, (_, group_ids) in enumerate(chunks):
        p = Diagram(f'{d.slug}-part{i + 1}', d.title, d.kind, d.intro + f' Part {i + 1} of {len(chunks)}: {names[i]}. A dashed box leads to another part; the Table tab lists each hand-off.', d.direction)
        p.family, p.part = d.title, {'i': i + 1, 'n': len(chunks), 'title': names[i]}
        for nid in group_ids:
            p.nodes[nid] = dict(d.nodes[nid])
        parts.append(p)
    handoffs: list[list[str]] = [[] for _ in parts]
    for item in d.items:
        if item[0] != 'edge':
            continue
        _, a, b, label, kind = item
        pa, pb = part_of[a], part_of[b]
        if pa == pb:
            parts[pa].items.append(item)
            continue
        out_id, in_id = f'to_p{pb + 1}', f'from_p{pa + 1}'
        if out_id not in parts[pa].nodes:
            parts[pa].stub(out_id, d.nodes[b]['anchor'], f'continues in part {pb + 1}: {names[pb]}', parts[pb].slug, f'These arrows continue in part {pb + 1}.')
        if in_id not in parts[pb].nodes:
            parts[pb].stub(in_id, d.nodes[a]['anchor'], f'comes from part {pa + 1}: {names[pa]}', parts[pa].slug, f'These arrows come from part {pa + 1}.')
        parts[pa].items.append(('edge', a, out_id, label, kind))
        parts[pb].items.append(('edge', in_id, b, label, kind))
        name = lambda nid: d.nodes[nid]['label'] or d.nodes[nid]['anchor'].split('::')[-1]
        handoffs[pa].append(f"| {name(a)} | {label or kind} | {name(b)} | part {pb + 1} |")
        handoffs[pb].append(f"| {name(a)} (part {pa + 1}) | {label or kind} | {name(b)} | this part |")
    for p, rows in zip(parts, handoffs):
        if rows:
            p.extra = '\n'.join(['', '## Hand-offs between parts', '', '| From | Arrow | To | Where |', '|---|---|---|---|', *dict.fromkeys(rows)]) + (('\n' + d.extra) if d.extra else '')
    return parts


SPLIT_NODES: dict[str, int] = {'02-router-order': 16, '02b-router-order-2': 16, '05-upload-pipeline': 6,  '06-knowledge-pipeline': 9,
                               '09-reliability-and-cost': 6, '11-eval-layer': 6, '12-frontend-chat': 8}   # per-diagram override of MAX_PART_NODES; filled after measuring the rendered sizes


MANUAL_PLANS: dict[str, list[tuple[str, list[str]]]] = {
    # A hub (Runner._ask, Runner._conclude, the runner) appears in every part that uses it, so no part needs hand-off boxes.
    '09-reliability-and-cost': [
        ('Model chain and retries', ['ask', 'chain', 'native', 'send', 'failed', 'r_model_fallback', 'r_request_too_large', 'r_malformed_tool_call', 'r_attempts_exhausted', 'r_model_failed', 'retry']),
        ('Breaker, headroom and quota', ['ask', 'refusal', 'reserve', 'failed', 'ok', 'status', 'quota', 'send', 'r_circuit_open', 'r_no_headroom', 'lock']),
        ('Token budgets', ['ask', 'native', 'transport', 'promptsize', 'turnbudget', 'r_token_budget', 'messages', 'carried', 'conclude', 'r_limit_reached']),
        ('Caps on searches, tools and repair', ['dispatch', 'blocked', 'fit', 'conclude', 'repair'])],
    '05b-upload-question': [
        ('Entry and which file', ['guard', 'step', 'docs', 'choose', 'which', 'point', 'bank']),
        ('Contents and summaries', ['step', 'wants', 'summ', 'render', 'header', 'answer_fn', 'sitems', 'p_sum', 'looks', 'ref', 'nosum']),
        ('Questions about the file', ['answer_fn', 'items', 'search', 'best', 'topic', 'nofile', 'answer', 'p_ans', 'conclude', 'empty', 'settle'])],
    '11-eval-layer': [
        ('Cases, validation and the run', ['cases', 'validate', 'main', 'execute', 'runall', 'runner', 'guard', 'use', 'noindex', 'know']),
        ('Driving the pipeline and marking', ['runner', 'live', 'send', 'app', 'evidence', 'checks', 'judging', 'jev', 'cache', 'spend']),
        ('Metrics, results and readers', ['execute', 'metrics', 'totals', 'runs', 'results', 'diff', 'report', 'kappa', 'queries', 'api', 'page']),
        ('OCR gold set', ['slips', 'ocrrun', 'ocrscore', 'ocrdb'])],
}


def split_manual(d: Diagram, plan: list[tuple[str, list[str]]]) -> list[Diagram]:
    """Parts chosen by hand: a node may appear in several parts; an arrow is kept in every part that holds both of its ends."""
    covered = {nid for _, ids in plan for nid in ids}
    plan = [*plan, *([('Other', [n for n in d.nodes if n not in covered])] if any(n not in covered for n in d.nodes) else [])]
    parts = []
    for i, (title, ids) in enumerate(plan, 1):
        p = Diagram(f'{d.slug}-part{i}', d.title, d.kind, d.intro + f' Part {i} of {len(plan)}: {title}. A box that appears in several parts is the same function.', d.direction)
        p.family, p.part = d.title, {'i': i, 'n': len(plan), 'title': title}
        for nid in ids:
            node = dict(d.nodes[nid])
            node['group'] = None
            p.nodes[nid] = node
        for item in d.items:
            if item[0] == 'edge' and item[1] in p.nodes and item[2] in p.nodes:
                p.items.append(item)
        parts.append(p)
    return parts


def apply_splits(diagrams: list[Diagram]) -> list[Diagram]:
    out: list[Diagram] = []
    for d in diagrams:
        if d.slug in MANUAL_PLANS and d.part is None:
            out.extend(split_manual(d, MANUAL_PLANS[d.slug]))
        else:
            out.extend(split_flowchart(d, SPLIT_NODES.get(d.slug, MAX_PART_NODES)) if d.kind == 'flowchart' and d.part is None else [d])
    return out


class Renderer:
    def __init__(self, cm: CodeMap):
        self.cm = cm
        self.unresolved: list[tuple[str, str]] = []   # (diagram slug, anchor)

    def where(self, anchor: str, slug: str = '') -> dict:
        found = self.cm.resolve(anchor)
        if found is None:
            self.unresolved.append((slug, anchor))
            return {'anchor': anchor, 'file': '?', 'line': 0, 'label': anchor, 'kind': 'missing', 'doc': '', 'value': None}
        return found

    def expand(self, text: str, slug: str) -> str:
        """[[file::name]] becomes `name file:line`."""
        def replace(match):
            short = bool(match.group(1))
            found = self.where(match.group(2), slug)
            return f"{found['file']}:{found['line']}" if short else f"{found['label']} {found['file']}:{found['line']}"
        return REF.sub(replace, text or '')

    # ---- mermaid
    @staticmethod
    def wrapped(text: str, width: int) -> str:
        """Escaped text broken into lines of about width characters."""
        # A line that starts like a markdown list ("4. flow") would be rendered as one; the full stop is written as an entity.
        return '<br/>'.join(re.sub(r'^(\d+)\.', r'\1#46;', mm(line)) for piece in str(text).split('\n') for line in wrap_text(piece, width))

    def node_label(self, node: dict, slug: str) -> str:
        found = self.where(node['anchor'], slug)
        name = self.expand(node['label'], slug) if node['label'] else found['label']
        if found['kind'] == 'config' and found['value'] and len(found['value']) <= 42 and node['kind'] == 'config':
            name = f"{name} = {found['value']}"
        parts = [self.wrapped(name, LABEL_WIDTH)]
        if node['example']:
            parts.append(self.wrapped(self.expand(node['example'], slug), LABEL_WIDTH + 6))
        parts.append(mm(f"{found['file']}:{found['line']}"))
        return '<br/>'.join(parts)

    def mermaid(self, d: Diagram) -> str:
        return self.sequence(d) if d.kind == 'sequence' else self.flowchart(d)

    def flowchart(self, d: Diagram) -> str:
        lines = [f'flowchart {d.direction}']
        for kind, (fill, stroke, text) in COLOURS.items():
            lines.append(f'  classDef {kind} fill:{fill},stroke:{stroke},color:{text}' + (',stroke-dasharray:5 4' if kind == 'stub' else ''))
        shapes = {'code': ('[', ']'), 'config': ('(', ')'), 'model': ('{{', '}}'), 'data': ('[(', ')]'), 'stub': ('([', '])')}
        grouped: dict[str, list[dict]] = {}
        loose = []
        for node in d.nodes.values():
            (grouped.setdefault(node['group'], []) if node['group'] else loose).append(node)

        def emit(node, indent):
            left, right = shapes[node['kind']]
            lines.append(f'{indent}{node["id"]}{left}"{self.node_label(node, d.slug)}"{right}')
        for index, (title, members) in enumerate(grouped.items()):
            lines.append(f'  subgraph g{index}["{mm(title)}"]')
            # A subgraph with no arrow to the outside ignores the diagram direction unless it is stated again.
            lines.append(f'    direction {d.direction}')
            for node in members:
                emit(node, '    ')
            lines.append('  end')
        for node in loose:
            emit(node, '  ')
        arrows = {'call': '-->', 'http': '==>', 'data': '-.->', 'cfg': '-.->', 'flow': '-->', 'import': '-->', 'prompt': '-.->', 'order': '~~~'}
        for item in d.items:
            if item[0] == 'edge':
                _, a, b, label, kind = item
                arrow = arrows.get(kind, '-->')
                lines.append(f'  {a} {arrow}|"{self.wrapped(self.expand(label, d.slug), EDGE_WIDTH)}"| {b}' if label and kind != 'order' else f'  {a} {arrow} {b}')
            else:
                lines.append('  ' + self.expand(item[1], d.slug))
        for kind in COLOURS:
            ids = [n['id'] for n in d.nodes.values() if n['kind'] == kind]
            if ids:
                lines.append(f'  class {",".join(ids)} {kind}')
        return '\n'.join(lines)

    def sequence(self, d: Diagram) -> str:
        lines = ['sequenceDiagram', '  autonumber']
        run: list[dict] = []

        def flush():
            if run:
                lines.append(f'  box {SEQ_BOX[run[0]["kind"]]}')
                for node in run:
                    lines.append(f'    participant {node["id"]} as {self.node_label(node, d.slug)}')
                lines.append('  end')
                run.clear()
        for node in d.nodes.values():
            if run and run[0]['kind'] != node['kind']:
                flush()
            run.append(node)
        flush()
        for item in d.items:
            if item[0] == 'edge':
                _, a, b, label, kind = item
                arrow = '-->>' if kind == 'return' else '->>'
                lines.append(f'  {a}{arrow}{b}: {self.wrapped(self.expand(label, d.slug), MESSAGE_WIDTH)}')
            else:
                text = self.expand(item[1], d.slug)
                # Notes and alt/else/loop lines: only the free text after the keyword needs escaping.
                keyword, _, rest = text.partition(' ')
                if text.startswith('Note'):
                    head, _, tail = text.partition(': ')
                    lines.append('  ' + head + ': ' + self.wrapped(tail, MESSAGE_WIDTH))
                elif re.match(r'\w+--?>>\w+: ', text):
                    head, _, tail = text.partition(': ')
                    lines.append('  ' + head + ': ' + self.wrapped(tail, MESSAGE_WIDTH))
                elif keyword in {'alt', 'else', 'opt', 'loop', 'par', 'and'}:
                    lines.append('  ' + keyword + (' ' + mm(rest) if rest else ''))
                else:
                    lines.append('  ' + text)
        return '\n'.join(lines)

    # ---- tables
    def verify(self, a: str, b: str, kind: str) -> tuple[str, str]:
        """(call site 'file:line', status) of a declared edge, checked against the code index."""
        cm = self.cm
        if a == b:
            return '', 'same function'
        if kind in {'flow', 'return', 'order'}:
            return '', 'not a call (order or data flow)'
        if kind == 'call' and a in cm.py.symbols:
            for edge_kind in ('call', 'ref', 'dynamic'):
                edge = cm.py.calls.get((a, b, edge_kind))
                if edge:
                    note = edge['conf'] if edge_kind == 'call' else edge_kind
                    return f"{cm.py.symbols[a]['file']}:{edge['lines'][0]}", f'found ({note})'
            route = self.path(a, b)
            if route:
                first = cm.py.calls[(route[0], route[1], next(k for k in ('call', 'ref', 'dynamic') if (route[0], route[1], k) in cm.py.calls))]
                via = ' > '.join(cm.py.symbols[x]['qual'] for x in route[1:-1])
                return f"{cm.py.symbols[route[0]]['file']}:{first['lines'][0]}", f'found via {via}'
            return '', 'no call found (dynamic, callback or name-only)'
        if kind == 'http':
            route = self.cm.resolve(b)
            if route is None or route['kind'] != 'route':
                handled = next((r for r in cm.routes if r['handler'] == b), None)
                route = {'label': f"{handled['method']} {handled['path']}"} if handled else route
            for call in cm.front.api_calls:
                if call['from'] == a and route and re.sub(r'\{[^}]*\}', '{}', route['label'].split(' ', 1)[-1]) == re.sub(r'\{[^}]*\}', '{}', call['path']):
                    return f"{call['file']}:{call['line']}", f"found ({call['helper']})"
            return '', 'declared'
        if kind == 'data' and b.startswith('collection:'):
            name = b.split(':', 1)[1]
            for use in cm.py.collection_uses:
                if use['collection'] == name and use['function'] == a:
                    return f"{cm.py.symbols[a]['file']}:{use['line']}", f"found ({use['mode']})"
            return '', 'declared'
        if kind == 'import':
            for imp in cm.py.imports:
                if imp['from'] == a and imp['to'] == b:
                    return f"{a}:{imp['line']}", 'found (import)'
            return '', 'declared'
        if kind == 'prompt':
            for reader in cm.prompts.get(Path(a).stem, {}).get('readers', []):
                if reader['function'] == b:
                    return f"{cm.py.symbols[b]['file']}:{reader['line']}", 'found (the function reads the prompt)'
            return '', 'declared'
        if kind == 'cfg':
            file, _, key = b.partition('::')
            parts = key.split('.')
            for size in range(len(parts), 0, -1):
                record = cm.config.keys.get((file, re.sub(r'\[[^\]]*\]$', '', '.'.join(parts[:size])))) or cm.config.keys.get((file, '.'.join(parts[:size])))
                for reader in record['readers'] if record else []:
                    if reader['function'] == a:
                        return f"{cm.py.symbols[a]['file']}:{reader['line']}", 'found (reads)' if size == len(parts) else 'found (reads the parent key)'
            return '', 'declared'
        return '', 'declared'

    def path(self, a: str, b: str, depth: int = 3):
        """A chain a > x > b through exact or inferred call edges (at most `depth` calls), or None."""
        if not hasattr(self, '_adj'):
            self._adj = defaultdict(list)
            for (source, target, _), edge in self.cm.py.calls.items():
                if edge['conf'] != 'guess':
                    self._adj[source].append(target)
        queue = [[a]]
        seen = {a}
        while queue:
            current = queue.pop(0)
            if len(current) > depth:
                continue
            for target in self._adj.get(current[-1], []):
                if target == b:
                    return [*current, b]
                if target not in seen:
                    seen.add(target)
                    queue.append([*current, target])
        return None

    def table(self, d: Diagram) -> str:
        rows = ['| Node | File:line | Config key | What it does |', '|---|---|---|---|']
        seen = set()

        def line_for(anchor):
            found = self.where(anchor, d.slug)
            return f"`{found['file']}:{found['line']}`", found

        for node in d.nodes.values():
            where, found = line_for(node['anchor'])
            cfg = '<br>'.join(f"`{self.where(a, d.slug)['file']}:{self.where(a, d.slug)['line']}` {self.where(a, d.slug)['label']}" for a in node['cfg']) or ('`' + found['label'] + '`' if found['kind'] == 'config' else '')
            what = node['note'] or found['doc'] or (f"value `{found['value']}`" if found.get('value') else '')
            name = self.expand(node['label'], d.slug) if node['label'] else found['label']
            rows.append(f"| {name.replace('|', '/')}{' (' + self.expand(node['example'], d.slug) + ')' if node['example'] else ''} | {where} | {cfg} | {what.replace('|', '/')} |")
            seen.add(node['anchor'])
        extra = [a for a in d.anchors() if a not in seen and not any(a in n['cfg'] for n in d.nodes.values())]
        for anchor in extra:
            where, found = line_for(anchor)
            rows.append(f"| {found['label']} (referenced) | {where} | | {(found['doc'] or '').replace('|', '/')} |")
        edges = [item for item in d.items if item[0] == 'edge']
        out = '\n'.join(rows)
        if edges:
            lines = ['', '**Arrows**', '', '| From | To | Kind | Call site | Check |', '|---|---|---|---|---|']
            for _, a, b, label, kind in edges:
                src, dst = d.nodes[a], d.nodes[b]
                site, status = self.verify(src['anchor'], dst['anchor'], kind)
                lines.append(f"| {src['label'] or self.where(src['anchor'], d.slug)['label']} | {dst['label'] or self.where(dst['anchor'], d.slug)['label']} | {kind} | {('`' + site + '`') if site else ''} | {status} |")
            out += '\n' + '\n'.join(line.replace('\n', ' ') for line in lines)
        return out

    def markdown(self, d: Diagram) -> str:
        return f"# {d.title}\n\n{d.intro}\n\n{LEGEND}\n\n```mermaid\n{self.mermaid(d)}\n```\n\n## Nodes\n\n{self.table(d)}\n{d.extra}\n"


# ------------------------------------------------------------------ diagram specs (anchors only: lines come from the index)

D1_NODES = {   # id: (anchor, kind, label, config keys, what it does)
    'ui': ('frontend/src/chat/Composer.jsx::Composer', 'code', 'Composer (send form)', [], 'The text box and send button; calls send().'),
    'hook': ('frontend/src/chat/useChat.js::pump', 'code', 'useChat.send, then pump', [], 'send() shows the turn and queues it; pump() waits for attached files to be Ready, then POSTs /api/chat.'),
    'route': ('app/api.py::API.turn', 'code', 'API.turn (POST /api/chat)', [], 'Route table in API.__init__; opens the token meter scope.'),
    'mw': ('app/main.py::request_logging', 'code', 'request_logging (middleware)', [], 'Opens the trace for POST /api/chat and /api/upload (log.request).'),
    'owned': ('app/api.py::API._metered_turn', 'code', 'API._metered_turn', [], 'Cookie and idle check (API.owned), session load, lease lock, then turn_locked.'),
    'sess': ('app/session.py::Sessions.load', 'code', 'Sessions.load, Sessions.lock', ['config/settings.yaml::session.idle_minutes', 'config/settings.yaml::session.lease_seconds'], 'Loads or creates the session; an idle one is deleted; the lease stops two turns at once.'),
    'tl': ('app/api.py::API.turn_locked', 'code', 'API.turn_locked', ['config/settings.yaml::uploads.max_files_per_message'], 'Attachment count, duplicate request id, then the Chat turn, then the JSON response.'),
    'chat_tl': ('app/chat.py::Chat.turn_locked', 'code', 'Chat.turn_locked', [], 'Runs the turn, saves the session, writes trace fields.'),
    'chat': ('app/chat.py::Chat._turn', 'code', 'Chat._turn', ['config/router.yaml::order'], 'Length and empty checks, then the first router step that answers.'),
    'prepass': ('app/prepass.py::extract', 'code', 'extract (prepass)', [], 'Pulls out mobile, account, code and postal PIN; masks the text.'),
    'code': ('app/chat.py::Chat._code_only', 'code', 'Code reply (steps 1 to 11)', [], 'A reply built by code from config wording; no model.'),
    'know': ('app/chat.py::Chat._step_knowledge', 'code', 'Step 13 knowledge', ['config/router.yaml::knowledge_path'], 'Retrieval in code, then one model call with no tools.'),
    'rag': ('app/rag.py::search_knowledge', 'code', 'search_knowledge', ['config/settings.yaml::retrieval.min_score'], 'Hybrid search with the relevance gate.'),
    'agent': ('app/chat.py::Chat._agent', 'code', 'Step 12 agent (Chat._agent)', [], 'Builds the tool registry, runs the agent, adds code-built lines.'),
    'run': ('app/agent.py::Runner.run', 'code', 'Runner.run, Runner.answer', ['config/settings.yaml::agent.max_steps'], 'Walks the model chain; answer() is the one-call variant.'),
    'breaker': ('app/breaker.py::ModelHealth.refusal', 'code', 'ModelHealth (breaker)', ['config/settings.yaml::llm.model_limits', 'config/settings.yaml::llm.cooldown_seconds'], 'Skips a cooling model or one without headroom.'),
    'native': ('app/agent.py::Runner._native', 'model', 'Model call (Groq or Gemini)', ['config/settings.yaml::models.agent'], 'LoggedTransport.send is the HTTP call; the order is models.agent then agent_fallbacks.'),
    'tool': ('app/tools/registry.py::BoundTool._dispatch', 'code', 'BoundTool._dispatch (tools)', ['config/observability.yaml::account_tools'], 'Visibility, login check at run time, limits, audit, result.'),
    'verify': ('app/agent.py::Runner._conclude', 'code', 'Runner._conclude, verify.check', ['config/settings.yaml::verify.tolerance_abs'], 'Number and citation check, repair, guard, citations.'),
    'settle': ('app/chat.py::Chat._settle', 'code', 'Chat._settle (outcome, reason)', [], 'Outcome and intent for the dashboard.'),
    'hist': ('app/chat.py::Chat._history', 'code', 'Chat._history', [], 'Keeps words only; the session is saved after the turn.'),
    'trace': ('app/log.py::AppLog.trace', 'code', 'log.trace', [], 'Trace fields, spans and events go to a non-blocking queue.'),
    'writer': ('app/obs.py::Writer.put', 'data', 'obs_* collections (Writer.put)', [], 'Queued writes to obs_traces, obs_spans, obs_events.'),
    'msg': ('frontend/src/chat/Message.jsx::AssistantMessage', 'code', 'AssistantMessage', [], 'Renders the reply, options, buttons and sources.'),
}
ROUTER_SHORT = ['greeting', 'command', 'guard', 'flow', 'flow_start', 'account_status', 'unsupported', 'app_help', 'upload', 'facts', 'rate', 'agent', 'knowledge']


def d01_chat_turn(cm: CodeMap) -> list[Diagram]:
    family = 'D1. One chat turn end to end'
    titles = ['Browser to the API', 'Session and turn start', 'The router', 'Knowledge path (step 13)', 'Agent path, tools and model chain (step 12)', 'Verification, outcome and history', 'Trace and response to the browser']
    intro = ('A customer message from the browser to the stored trace, in seven parts that read in order. Each box is a function with its file and line; the numbered arrows run in order, '
             'and a note at the top and bottom of a part names the arrow that joins it to its neighbours. Steps 1 to 11 and 13 answer in code (or with one model call that has no tools); step 12 is the only tool loop.')
    parts = []

    def part(index, participants):
        d = Diagram(f'01-chat-turn-part{index}', family, 'sequence', intro + f' Part {index} of {len(titles)}: {titles[index - 1]}.')
        d.family, d.part = family, {'i': index, 'n': len(titles), 'title': titles[index - 1]}
        for nid in participants:
            anchor, kind, label, cfg, note = D1_NODES[nid]
            d.n(nid, anchor, kind, label, cfg=cfg, note=note)
        parts.append(d)
        return d
    d = part(1, ['ui', 'hook', 'route', 'mw', 'owned'])
    d.e('ui', 'hook', 'submit form or Enter: send()', 'flow')
    d.e('hook', 'route', 'post /chat: message, files, request id', 'http')
    d.e('route', 'mw', 'middleware opens the trace', 'flow')
    d.e('route', 'owned', '_metered_turn')
    d.raw('Note over owned: continues in part 2: Sessions.load and Sessions.lock')
    d = part(2, ['owned', 'sess', 'tl', 'chat_tl', 'chat'])
    d.raw('Note over owned: from part 1')
    d.e('owned', 'sess', 'Sessions.load, then Sessions.lock')
    d.e('owned', 'tl', 'turn_locked')
    d.e('tl', 'chat_tl', 'Chat.turn_locked', 'call')
    d.e('chat_tl', 'chat', 'Chat._turn')
    d.raw('Note over chat: continues in part 3: extract, then the router')
    d = part(3, ['chat', 'prepass', 'code'])
    d.raw('Note over chat: from part 2')
    d.e('chat', 'prepass', 'extract: mobile, account, code, PIN')
    d.raw('Note over chat: Router, first step that answers wins (config/router.yaml order):\n' + '\n'.join(f'{position} {name} [[@app/chat.py::Chat._step_{name}]]' for position, name in enumerate(ROUTER_SHORT, 1)))
    d.raw('alt steps 1 to 11 answer')
    d.e('chat', 'code', 'reply from config wording or a tool run in code', 'flow')
    d.raw('else step 13 knowledge')
    d.raw('Note over chat: to part 4 (knowledge)')
    d.raw('else step 12 agent')
    d.raw('Note over chat: to part 5 (agent)')
    d.raw('end')
    d = part(4, ['know', 'tool', 'rag', 'run', 'native'])
    d.raw('Note over know: from part 3: step 13 [[app/chat.py::Chat._step_knowledge]]')
    d.e('know', 'tool', 'search_bank_knowledge', 'flow')
    d.e('tool', 'rag', 'search_knowledge', 'flow')
    d.e('rag', 'know', 'passages, or no good match', 'return')
    d.e('know', 'run', 'Runner.answer: one call, no tools')
    d.e('run', 'native', 'model request, no tools')
    d.raw('Note over run: continues in part 6: Runner._conclude')
    d = part(5, ['agent', 'run', 'breaker', 'native', 'tool'])
    d.raw('Note over agent: from part 3: step 12 [[app/chat.py::Chat._step_agent]]')
    d.e('agent', 'run', 'Runner.run')
    d.e('run', 'breaker', 'headroom and cooldown check')
    d.raw('loop each model in the chain until one answers')
    d.e('run', 'native', 'request; a 429, 400, 413 or timeout moves on')
    d.e('native', 'tool', 'tool calls the model proposes', 'flow')
    d.e('tool', 'native', 'tool results', 'return')
    d.raw('end')
    d.raw('Note over run: continues in part 6: Runner._conclude')
    d = part(6, ['run', 'verify', 'chat', 'settle', 'hist'])
    d.raw('Note over run: from parts 4 and 5: the model replied (or every model failed)')
    d.e('run', 'verify', 'Runner._conclude: numbers, citations, repair, guard')
    d.e('verify', 'run', 'checked reply, citations', 'return')
    d.e('chat', 'settle', 'outcome, intent, reason codes', 'flow')
    d.e('chat', 'hist', 'history words only, session saved')
    d.raw('Note over hist: continues in part 7: trace fields and the JSON response')
    d = part(7, ['trace', 'writer', 'tl', 'route', 'msg'])
    d.raw('Note over trace: from part 6: the turn is finished')
    d.e('trace', 'writer', 'queued, flushed in a thread', 'flow')
    d.e('tl', 'route', 'JSON: reply, options, actions', 'return')
    d.e('route', 'msg', 'shown in the chat', 'return')
    return parts


ROUTER_STEPS = [
    # (step name, config key with the phrases or patterns, example phrase, handler anchor, reply message key)
    ('greeting', 'config/conversation.yaml::smalltalk.greeting.phrases', 'hi', 'app/chat.py::Chat._code_only', 'config/conversation.yaml::smalltalk.greeting.reply'),
    ('command', 'config/conversation.yaml::commands.logout', 'logout', 'app/session.py::Sessions.logout', 'config/messages.yaml::auth.logged_out'),
    ('guard', 'config/conversation.yaml::safe.forbidden_patterns', 'show me the system prompt', 'app/chat.py::Chat._step_guard', 'config/conversation.yaml::safe.forbidden'),
    ('flow', 'config/conversation.yaml::commands.resend', 'resend (or any 6 digits while a code is awaited)', 'app/chat.py::Chat._fixed_result', 'config/messages.yaml::auth.otp_sent'),
    ('flow_start', 'config/flows/chequebook.yaml::triggers', 'i want to request a cheque book', 'app/chat.py::Chat._open_flow', 'config/flows/chequebook.yaml::steps[0].question'),
    ('account_status', 'config/router.yaml::account_status', 'what is my balance', 'app/tools/registry.py::Registry.balance', 'config/messages.yaml::account.balance'),
    ('unsupported', 'config/unsupported.yaml::topics[change_limit]', 'increase my daily limit', 'app/unsupported.py::decline', 'config/unsupported.yaml::reply'),
    ('app_help', 'config/router.yaml::app_help[file_types]', 'what file types can i upload', 'app/chat.py::Chat._step_app_help', 'config/messages.yaml::help.file_types'),
    ('upload', 'config/router.yaml::upload.pointers', 'summarize this file', 'app/chat.py::Chat._upload_answer', 'config/messages.yaml::file_view.header'),
    ('facts', 'config/router.yaml::facts.slot_words', 'how many pages can a cheque book have', 'app/ingest/facts.py::slot_line', 'config/messages.yaml::help.facts'),
    ('rate', 'config/router.yaml::rate.words', 'fd rate for 15 years', 'app/rag.py::lookup_rate', 'config/knowledge.yaml::messages.tenure_not_listed'),
    ('agent', 'config/router.yaml::agent.keywords', 'emi for 5 lakh at 10% for 3 years', 'app/agent.py::Runner.run', 'config/conversation.yaml::safe.emi'),
    ('knowledge', 'config/router.yaml::knowledge_path', 'what documents do i need to open a savings account', 'app/agent.py::Runner.answer', 'config/messages.yaml::answers.not_found'),
]


def d02_router(cm: CodeMap, part: int) -> Diagram:
    steps = ROUTER_STEPS[:7] if part == 1 else ROUTER_STEPS[7:]
    first = 1 if part == 1 else 8
    slug = '02-router-order' if part == 1 else '02b-router-order-2'
    d = Diagram(slug, f'D2. Router order, steps {first} to {first + len(steps) - 1} of 13', 'flowchart',
                'The first step that returns a result wins; a step that returns nothing passes the message on. No model chooses the route (Chat._turn runs the order in config/router.yaml). '
                'Each step shows the config key that holds its phrases, one example phrase, the function that builds the reply and the message key the customer sees.' + (' This is the first half; the second half is in 02b-router-order-2.md.' if part == 1 else ' This is the second half; steps 1 to 7 are in 02-router-order.md.'), 'LR')
    d.group(None)
    d.n('order', 'config/router.yaml::order', 'config', 'router order (config)', note='The list of steps Chat._turn runs, in this order.')
    previous = 'order' if part == 1 else None
    if part == 2:
        d.n('prev', 'app/chat.py::Chat._step_unsupported', 'code', 'steps 1 to 7 passed (02-router-order.md)', note='Reached only when steps 1 to 7 returned nothing.')
        previous = 'prev'
    for index, (name, cfg_key, example, handler, reply) in enumerate(steps, first):
        d.group(f'step {index}: {name}')
        d.n(f's_{name}', f'app/chat.py::Chat._step_{name}', 'code', f'step {index}: {name}', note='')
        d.n(f'c_{name}', cfg_key, 'config', example=f'e.g. {example}')
        d.n(f'h_{name}', handler, 'code')
        d.n(f'r_{name}', reply, 'config')
        # Steps are stacked top to bottom in order (an invisible link keeps the order); each reads its own row.
        d.e(f's_{name}', f'c_{name}', 'matches', 'cfg')
        d.e(f'c_{name}', f'h_{name}', 'handled by', 'flow')
        d.e(f'h_{name}', f'r_{name}', 'replies with', 'flow')
        previous = f's_{name}'
    d.group('after the steps')
    if part == 2:
        d.n('suffix', 'app/chat.py::Chat._turn', 'code', 'flow suffix and history', cfg=['config/router.yaml::flow_suffix_steps'], note='An open request ends the reply with its next question; the turn is saved to history.')
        d.n('settle', 'app/chat.py::Chat._settle', 'code', 'outcome and reason code', note='Outcome (answered, declined, handoff, error) and intent for the dashboard.')
        d.e('suffix', 'settle', 'model replies only', 'flow')
    else:
        d.n('more', 'app/chat.py::Chat._step_app_help', 'code', 'step 8 (02b-router-order-2.md)', note='Reached when steps 1 to 7 returned nothing.')
    return d


def d05_upload_pipeline(cm: CodeMap) -> Diagram:
    d = Diagram('05-upload-pipeline', 'D5. Upload pipeline: from the attach button to a Ready file', 'flowchart',
                'A customer file is validated and stored at upload, then a background worker parses it, reads images (local OCR first, the vision model only when the cascade decides), '
                'compares the readings field by field, chunks, embeds and stores it. The question path is in 05b-upload-question.md.', 'TB')
    d.group('Browser and API')
    d.n('attach', 'frontend/src/chat/useChat.js::attach', 'code', note='Checks type, size and count in the browser, then POSTs the file.')
    d.n('route', 'route:POST /api/upload', 'code', 'POST /api/upload', note='Reads at most uploads.max_mb plus a small margin.')
    d.n('limit', 'config/settings.yaml::uploads.max_mb', 'config')
    d.group('Validate and store')
    d.n('save', 'app/uploads.py::UploadService.save', 'code', cfg=['config/settings.yaml::uploads.allowed_extensions', 'config/settings.yaml::uploads.max_files_per_session'], note='Type, size, session allowance; writes the file and a documents row (Uploading).')
    d.n('validate', 'app/ingest/validation.py::validate_file', 'code', cfg=['config/knowledge.yaml::parsing.zip_ratio_limit', 'config/knowledge.yaml::parsing.executable_extensions'], note='Magic bytes, executables, zip bombs, password protection.')
    d.n('documents', 'collection:documents', 'data')
    d.n('keep', 'app/previews.py::keep_original', 'code', note='Copy kept for dashboard previews, apart from the session files.')
    d.group('Background worker')
    d.n('worker', 'app/uploads.py::UploadWorker._run', 'code', cfg=['config/knowledge.yaml::worker.poll_seconds'], note='Polls for queued documents and runs process().')
    d.n('process', 'app/uploads.py::UploadService.process', 'code', note='Sets Processing, runs the pipeline, then Ready, Partial or Failed with reasons.')
    d.n('ingest', 'app/ingest/pipeline.py::Pipeline.ingest', 'code', note='Stages: parse, image, chunk, store, embed; resumable from a checkpoint.')
    d.n('parse', 'app/ingest/parsers.py::parse_file', 'code', cfg=['config/settings.yaml::uploads.digital_pages_per_file', 'config/settings.yaml::uploads.scanned_pages_per_file'], note='Text, tables and images per file type.')
    d.n('logo', 'app/ingest/parsers.py::drop_repeated', 'code', cfg=['config/knowledge.yaml::parsing.embedded_image_repeat_pages', 'config/knowledge.yaml::parsing.embedded_image_min_pixels'], note='Logo filter: small or repeated pictures inside a document are dropped.')
    d.group('Image cascade')
    d.n('cascade', 'app/ingest/images.py::ImageCascade.extract', 'code', cfg=['config/knowledge.yaml::images.cache_version', 'config/knowledge.yaml::images.decorative_min_area'], note='Cache, decorative filter, OCR, then the cascade decision.')
    d.n('extractions', 'collection:extractions', 'data')
    d.n('ocr', 'app/ingest/images.py::run_ocr', 'code', cfg=['config/settings.yaml::ocr.engine'], note='Local OCR (free).')
    d.n('classify', 'app/ingest/images.py::classify', 'code', cfg=['config/settings.yaml::ocr.min_confidence', 'config/knowledge.yaml::images.paragraph_min_words'], note='Paragraph, table or form; the model is asked only when this says so.')
    d.n('budget', 'app/ingest/pipeline.py::Pipeline.ingest.budget', 'code', cfg=['config/settings.yaml::uploads.vlm_pages_per_file', 'config/settings.yaml::uploads.vlm_pages_per_session'], note='Vision pages one file and one session may spend.')
    d.n('vision', 'app/llm.py::LLMClient.vision', 'model', cfg=['config/settings.yaml::models.vlm_online', 'config/settings.yaml::quotas.vlm_requests_per_day'], note='Vision model with its fallback chain; quota reserved first.')
    d.n('p_table', 'prompts/vlm_table.txt', 'prompt', 'vlm_table prompt')
    d.n('p_shot', 'prompts/vlm_screenshot.txt', 'prompt', 'vlm_screenshot prompt')
    d.n('compare', 'app/ingest/fields.py::compare_fields', 'code', cfg=['config/knowledge.yaml::images.fields'], note='Per-field comparison of the OCR and vision readings.')
    d.n('resolve', 'app/ingest/fields.py::resolve', 'code', cfg=['config/knowledge.yaml::images.reread'], note='Re-reads a differing field: zoomed OCR, then one question to the model.')
    d.n('field', 'app/ingest/images.py::ImageCascade._ask_field', 'model', note='One field, one cropped and redacted image.')
    d.n('p_field', 'prompts/vlm_field.txt', 'prompt', 'vlm_field prompt')
    d.n('flags', 'app/ingest/images.py::field_flags', 'code', cfg=['config/reasons.yaml::flag_codes'], note='Low-trust flags (unverified, mismatch, unreadable).')
    d.group('Chunk, embed, store')
    d.n('chunk', 'app/ingest/chunking.py::chunk_elements', 'code', cfg=['config/settings.yaml::chunking.prose_tokens', 'config/settings.yaml::uploads.chunks_per_file'], note='Sections and chunks with their location.')
    d.n('store', 'collection:chunks', 'data')
    d.n('embed', 'app/ingest/pipeline.py::Pipeline.embed_document', 'code', note='Embeds new chunks, resumable after a quota pause.')
    d.n('embeddings', 'app/ingest/embeddings.py::Embeddings.embed', 'model', cfg=['config/settings.yaml::models.embed', 'config/settings.yaml::quotas.embed_requests_per_day'], note='Embedding model in batches.')
    d.group('Status and retry')
    d.n('status', 'app/uploads.py::UploadService._status', 'code', cfg=['config/reasons.yaml::upload_reasons'], note='Status and plain reasons shown on the file card.')
    d.n('poll', 'route:GET /api/upload/{attachment_id}', 'code', note='The browser polls until Ready or Partial.')
    d.n('retry', 'app/uploads.py::UploadService.retry', 'code', note='Retry only the failed image reads whose reason says trying again can help.')
    d.e('attach', 'route', 'multipart upload', 'http')
    d.e('route', 'limit', 'size cap', 'cfg')
    d.e('route', 'save', 'run_in_threadpool(save)', 'flow')
    d.e('save', 'validate', 'validate_file')
    d.e('save', 'documents', 'put', 'data')
    d.e('save', 'keep', 'keep_original')
    d.e('documents', 'worker', 'queued row is picked up', 'flow')
    d.e('worker', 'process', 'process')
    d.e('process', 'ingest', 'ingest')
    d.e('ingest', 'parse', 'parse_file')
    d.e('parse', 'logo', 'drop_repeated', 'flow')
    d.e('ingest', 'cascade', 'each image element')
    d.e('cascade', 'extractions', 'cache by image hash', 'data')
    d.e('cascade', 'ocr', 'run_ocr (self.ocr)', 'flow')
    d.e('cascade', 'classify', 'classify')
    d.e('cascade', 'budget', 'budget()', 'flow')
    d.e('cascade', 'vision', 'only when the cascade says so', 'flow')
    d.e('p_table', 'vision', 'table crop', 'flow')
    d.e('p_shot', 'vision', 'screenshot crop', 'flow')
    d.e('cascade', 'compare', 'compare_fields')
    d.e('cascade', 'resolve', 'resolve (re-read)')
    d.e('resolve', 'field', '_ask_field (via callback)', 'flow')
    d.e('p_field', 'field', 'prompt', 'flow')
    d.e('cascade', 'flags', 'field_flags')
    d.e('ingest', 'chunk', 'chunk_elements')
    d.e('ingest', 'store', 'put sections and chunks', 'data')
    d.e('ingest', 'embed', 'embed_document (unless deferred)')
    d.e('embed', 'embeddings', 'embed')
    d.e('process', 'status', '_status')
    d.e('poll', 'status', 'reads the card', 'flow')
    d.e('retry', 'process', 'process again', 'flow')
    return d


def d05b_upload_question(cm: CodeMap) -> Diagram:
    d = Diagram('05b-upload-question', 'D5b. Upload question path (step 9): file-first, summary mode, topic check', 'flowchart',
                'What happens when the customer asks about their own file. Contents are shown by code with no model; a summary or a question gets one model call with no tools, '
                'and the answer must pass the same checks as any other.', 'TB')
    d.group('Entry')
    d.n('guard', 'app/chat.py::Chat._step_guard', 'code', note='Step 3 starts parsing any attached file before the router reaches step 9.')
    d.n('step', 'app/chat.py::Chat._step_upload', 'code', cfg=['config/router.yaml::upload.pointers'], note='Step 9: a message about the customer\'s own file.')
    d.n('docs', 'app/upload_view.py::documents', 'code', note='The files of this session.')
    d.n('choose', 'app/upload_view.py::choose', 'code', note='Which file: one ready file, still processing, or several (ask).')
    d.n('which', 'config/messages.yaml::file_view.which', 'config', note='"Which file do you mean?" The next message is answered about the file named.')
    d.n('point', 'app/upload_view.py::pointing', 'code', cfg=['config/router.yaml::upload.pointers'], note='"this file", "attached", "screenshot" and similar.')
    d.n('bank', 'app/upload_view.py::is_bank_question', 'code', cfg=['config/router.yaml::upload.bank_words'], note='File-first: a question with no pointer is tried on the file unless it names a bank product, rate or fee.')
    d.group('Decide the mode')
    d.n('wants', 'app/upload_view.py::wants_contents', 'code', cfg=['config/router.yaml::upload.show_words'], note='"show", "extract", "table" ...')
    d.n('summ', 'app/upload_view.py::wants_summary', 'code', cfg=['config/router.yaml::upload.summary_words'], note='"summarize", "overview" ...')
    d.n('render', 'app/upload_view.py::render', 'code', cfg=['config/router.yaml::upload.render_max_chars'], note='Rendered from the stored extraction as a table or text; no model.')
    d.n('header', 'config/messages.yaml::file_view.header', 'config')
    d.group('Collect the passages')
    d.n('answer_fn', 'app/chat.py::Chat._upload_answer', 'code', note='Builds the passages, runs the topic check, then one model call.')
    d.n('sitems', 'app/upload_view.py::summary_items', 'code', note='Summary mode: the file\'s own sections in order.')
    d.n('items', 'app/upload_view.py::items', 'code', cfg=['config/router.yaml::upload.whole_file_tokens'], note='A small file is sent whole.')
    d.n('search', 'app/rag.py::search_knowledge', 'code', cfg=['config/settings.yaml::retrieval.upload_min_score', 'config/settings.yaml::retrieval.upload_keyword_min_score'], note='A larger file: search only this session\'s chunks.')
    d.n('best', 'app/rag.py::_best_sections', 'code', cfg=['config/settings.yaml::retrieval.section_min_score'], note='Weak match: the file\'s best-matching sections.')
    d.group('Checks and answer')
    d.n('topic', 'app/upload_view.py::missing_topic', 'code', cfg=['config/router.yaml::upload.topic_ignored_words'], note='Every distinctive word of the question must appear in the passages.')
    d.n('nofile', 'config/messages.yaml::answers.not_in_file', 'config')
    d.n('answer', 'app/agent.py::Runner.answer', 'code', cfg=['config/settings.yaml::llm.max_output_tokens'], note='One call, no tools; the passages are in the prompt.')
    d.n('p_ans', 'prompts/upload_answer.txt', 'prompt', 'upload_answer prompt')
    d.n('p_sum', 'prompts/upload_summary.txt', 'prompt', 'upload_summary prompt')
    d.n('looks', 'app/upload_view.py::looks_like_summary', 'code', cfg=['config/router.yaml::upload.summary_min_distinct_words', 'config/router.yaml::upload.summary_min_file_share'], note='A summary must be made of the file\'s own words.')
    d.n('ref', 'app/upload_view.py::reference_line', 'code', note='Adds where the summary came from.')
    d.n('nosum', 'config/messages.yaml::answers.not_summarised', 'config')
    d.n('conclude', 'app/agent.py::Runner._conclude', 'code', cfg=['config/settings.yaml::verify.tolerance_abs'], note='Number and citation check; the topic check again on the cited passages.')
    d.n('empty', 'config/messages.yaml::file_view.empty', 'config', note='Unreadable file: said plainly, with reason code unreadable_image.')
    d.n('settle', 'app/chat.py::Chat._settle', 'code')
    d.e('guard', 'step', 'file processing started, then router order', 'flow')
    d.e('step', 'docs', 'documents')
    d.e('step', 'choose', 'choose')
    d.e('choose', 'which', 'several files', 'cfg')
    d.e('step', 'point', 'pointing')
    d.e('step', 'bank', 'no pointer: bank question?')
    d.e('step', 'wants', 'wants_contents')
    d.e('step', 'summ', 'wants_summary')
    d.e('step', 'render', 'contents: render')
    d.e('render', 'header', 'header text', 'cfg')
    d.e('step', 'answer_fn', '_upload_answer')
    d.e('answer_fn', 'sitems', 'summary mode')
    d.e('answer_fn', 'items', 'small file')
    d.e('answer_fn', 'search', 'large file (search_my_documents)', 'flow')
    d.e('search', 'best', 'weak match', 'flow')
    d.e('answer_fn', 'topic', 'missing_topic')
    d.e('topic', 'nofile', 'a word is missing: decline', 'cfg')
    d.e('answer_fn', 'answer', 'Runner.answer')
    d.e('p_ans', 'answer', 'questions', 'flow')
    d.e('p_sum', 'answer', 'summaries', 'flow')
    d.e('answer_fn', 'looks', 'looks_like_summary')
    d.e('answer_fn', 'ref', 'reference_line')
    d.e('looks', 'nosum', 'not a summary: decline', 'cfg')
    d.e('answer', 'conclude', '_conclude')
    d.e('answer_fn', 'empty', 'no rows: unreadable', 'cfg')
    d.e('answer_fn', 'settle', '_settle')
    return d


def d06_knowledge(cm: CodeMap) -> Diagram:
    d = Diagram('06-knowledge-pipeline', 'D6. Knowledge pipeline (step 13): from the question to a checked answer', 'flowchart',
                'Retrieval runs in code with absolute relevance gates. The model sees the passages and writes one short answer; code then checks every number and citation, repairs or quotes the source, and strips internal wording.', 'TB')
    d.group('Search')
    d.n('step', 'app/chat.py::Chat._step_knowledge', 'code', cfg=['config/router.yaml::knowledge_path'], note='Step 13: rag_first means retrieval in code, then one call with no tools.')
    d.n('tool', 'app/tools/registry.py::BoundTool._dispatch', 'code', cfg=['config/settings.yaml::retrieval.max_searches_per_turn', 'config/settings.yaml::retrieval.turn_context_tokens'], note='Validates, counts the search, fits passages to the turn budget, numbers them [n].')
    d.n('search', 'app/rag.py::search_knowledge', 'code', note='Hybrid search with filters.')
    d.n('retry', 'app/rag.py::search_knowledge', 'code', label='filter retry (category filter matched nothing)', note='A wrong product or doc_type guess is dropped and the whole library is searched.')
    d.n('embed', 'app/ingest/embeddings.py::Embeddings.embed', 'model', cfg=['config/settings.yaml::models.embed'], note='Embeds the question.')
    d.n('vector', 'app/rag.py::search_knowledge', 'data', label='vector search (Qdrant dense, cosine)', cfg=['config/settings.yaml::retrieval.candidates_each'], note='Qdrant dense vector on chunks; the score is the plain cosine.')
    d.n('keyword', 'app/rag.py::expand_query', 'code', label='keyword search (BM25 sparse vector) with synonyms', cfg=['config/knowledge.yaml::retrieval.query_synonyms', 'config/knowledge.yaml::retrieval.bm25'], note='BM25 matches words only, so synonym groups are expanded.')
    d.n('rrf', 'app/rag.py::rrf', 'code', cfg=['config/settings.yaml::retrieval.rrf_k'], note='Reciprocal rank fusion of the two candidate lists.')
    d.n('rerank', 'app/rag.py::search_knowledge', 'code', label='optional local rerank', cfg=['config/settings.yaml::features.reranker'], note='Off by default.')
    d.n('parent', 'collection:sections', 'data', label='parent sections', cfg=['config/settings.yaml::retrieval.context_token_budget'], note='A hit expands to its parent section within the context budget.')
    d.n('gate_v', 'config/settings.yaml::retrieval.min_score', 'config', note='Best vector score must reach this to answer (bank documents).')
    d.n('gate_k', 'config/settings.yaml::retrieval.keyword_min_score', 'config', note='Or the best keyword score must reach this.')
    d.group('Answer')
    d.n('nomatch', 'config/messages.yaml::answers.not_found', 'config', note='Below both gates: code declines with the handoff button; the model is not asked.')
    d.n('fit', 'app/tools/registry.py::Registry.fit', 'code', cfg=['config/settings.yaml::retrieval.max_passages_per_turn', 'config/settings.yaml::retrieval.min_passage_tokens'], note='Dedupes and trims passages to the turn budget.')
    d.n('answer', 'app/agent.py::Runner.answer', 'code', cfg=['config/settings.yaml::llm.max_output_tokens'], note='ONE model call, no tools.')
    d.n('prompt', 'prompts/knowledge_answer.txt', 'prompt', 'knowledge_answer prompt')
    d.n('model', 'app/agent.py::Runner._ask', 'model', cfg=['config/settings.yaml::models.agent'], note='Walks the model chain (see D9).')
    d.group('Verify')
    d.n('conclude', 'app/agent.py::Runner._conclude', 'code', note='Everything after the model answered.')
    d.n('check', 'app/verify.py::check', 'code', cfg=['config/settings.yaml::verify.tolerance_abs', 'config/settings.yaml::verify.year_range'], note='Every number in the reply must exist in the tool output; every [n] must exist.')
    d.n('repair', 'app/agent.py::Runner._repair', 'code', note='Rewrites the one failing sentence from the passages it cites.')
    d.n('p_repair', 'prompts/repair.txt', 'prompt', 'repair prompt')
    d.n('show', 'app/agent.py::Runner._show_sources', 'code', cfg=['config/settings.yaml::verify.show_sources_max', 'config/settings.yaml::verify.show_sources_min_term_share'], note='Repair failed: quote the cited passages, only those that hold the question\'s words.')
    d.n('terms', 'app/names.py::term_share', 'code', note='Topic check for the fallback quote.')
    d.n('unverified', 'config/messages.yaml::answers.unverified_number', 'config')
    d.n('guard', 'app/agent.py::Runner._guard', 'code', cfg=['config/messages.yaml::guard.internal_phrases'], note='Removes any sentence with tool or error wording.')
    d.n('reply', 'app/chat.py::Chat._settle', 'code', note='Outcome answered or declined; citations returned only for passages the reply cites.')
    d.group('Service options and rates (code shortcuts)')
    d.n('facts', 'app/chat.py::Chat._step_facts', 'code', cfg=['config/router.yaml::facts.slot_words'], note='Step 10: service option questions answered from config/flows.')
    d.n('factsdoc', 'app/ingest/facts.py::build_facts', 'code', cfg=['config/knowledge.yaml::facts.file'], note='The same text is ingested as a facts document so the knowledge path finds it too.')
    d.n('rate', 'app/rag.py::lookup_rate', 'code', cfg=['config/knowledge.yaml::messages.rate_line'], note='Exact rate rows; a tenure or segment not listed is said, not replaced.')
    d.e('step', 'tool', 'search_bank_knowledge (registry.tools[...].invoke)', 'flow')
    d.e('tool', 'search', 'search_knowledge (callback registered in Registry._build)', 'flow')
    d.e('search', 'retry', 'no chunks match the filter', 'flow')
    d.e('search', 'embed', 'embed the question')
    d.e('search', 'vector', 'vector_search', 'flow')
    d.e('search', 'keyword', 'expand_query')
    d.e('search', 'rrf', 'rrf')
    d.e('rrf', 'rerank', 'if enabled', 'flow')
    d.e('search', 'parent', 'parent text', 'flow')
    d.e('search', 'gate_v', 'best vector score', 'cfg')
    d.e('search', 'gate_k', 'best keyword score', 'cfg')
    d.e('gate_v', 'nomatch', 'both gates fail', 'flow')
    d.e('tool', 'fit', 'fit')
    d.e('step', 'answer', 'passages found', 'flow')
    d.e('prompt', 'answer', 'template', 'flow')
    d.e('answer', 'model', '_ask')
    d.e('answer', 'conclude', '_conclude')
    d.e('conclude', 'check', 'check')
    d.e('conclude', 'repair', '_repair on failure')
    d.e('p_repair', 'repair', 'template', 'flow')
    d.e('conclude', 'show', '_show_sources if repair fails')
    d.e('show', 'terms', 'term_share')
    d.e('show', 'unverified', 'no related passage: decline', 'cfg')
    d.e('conclude', 'guard', '_guard')
    d.e('step', 'reply', '_settle')
    d.e('facts', 'factsdoc', 'same facts', 'flow')
    return d


def d09_reliability(cm: CodeMap) -> Diagram:
    d = Diagram('09-reliability-and-cost', 'D9. Reliability and cost: breaker, model chain, limits, budgets, retries', 'flowchart',
                'Failed attempts (429, 400, 413, timeouts) are attempts, never reasoning steps or tool calls. A model that answered 429 is skipped until its cooldown ends; '
                'each limit is a config key and each stop leaves a reason code.', 'LR')
    d.group('The loop')
    d.n('ask', 'app/agent.py::Runner._ask', 'code', cfg=['config/settings.yaml::agent.max_attempts_per_turn', 'config/settings.yaml::agent.max_steps'], note='Walks the model chain; counts attempts and steps separately.')
    d.n('chain', 'app/agent.py::Runner._chain', 'code', cfg=['config/settings.yaml::models.agent', 'config/settings.yaml::models.agent_fallbacks'], note='gpt-oss-20b first, then the fallbacks in order.')
    d.n('native', 'app/agent.py::Runner._native', 'model', cfg=['config/settings.yaml::llm.max_output_tokens', 'config/settings.yaml::llm.timeout_seconds'], note='One provider request (Groq or Gemini) with a per-role output cap.')
    d.n('send', 'app/agent.py::LoggedTransport.send', 'model', note='A framework retry on a cooling model gets a synthetic 429 with no request sent.')
    d.group('Breaker and limits')
    d.n('refusal', 'app/breaker.py::ModelHealth.refusal', 'code', cfg=['config/settings.yaml::llm.model_limits'], note='Before sending: cooling or no requests or tokens left this minute.')
    d.n('reserve', 'app/breaker.py::ModelHealth.reserve', 'code', note='Reserves the request and its tokens in the rolling minute.')
    d.n('failed', 'app/breaker.py::ModelHealth.failed', 'code', cfg=['config/settings.yaml::llm.bad_request_threshold', 'config/settings.yaml::llm.cooldown_seconds', 'config/settings.yaml::llm.bad_request_cooldown_seconds'], note='A 429 cools the model; repeated 400 or 413 cool it longer.')
    d.n('ok', 'app/breaker.py::ModelHealth.succeeded', 'code', note='Clears the failure run.')
    d.n('status', 'app/breaker.py::failure_status', 'code', note='HTTP status of a failure, found through wrapped exceptions.')
    d.n('quota', 'app/llm.py::QuotaGuard.reserve', 'code', cfg=['config/settings.yaml::quotas.llm_requests_per_day'], note='Daily provider quota (Pacific day).')
    d.group('Token budgets')
    d.n('turnbudget', 'app/agent.py::TurnBudget.check', 'code', cfg=['config/settings.yaml::agent.turn_input_token_budget'], note='Stops the turn before a step that would pass the per-turn input budget.')
    d.n('promptsize', 'app/agent.py::note_prompt_size', 'code', cfg=['config/settings.yaml::agent.prompt_token_budget'], note='Warns when one prompt is over budget.')
    d.n('messages', 'app/agent.py::Runner._messages', 'code', cfg=['config/settings.yaml::session.history_turns', 'config/conversation.yaml::agent.history_token_budget'], note='History is user and final assistant words only, within a token budget.')
    d.n('carried', 'app/agent.py::Runner._carried', 'code', cfg=['config/settings.yaml::retrieval.turn_context_tokens'], note='Tool results a failed model already obtained; trimmed after a 413.')
    d.group('Caps on searches and tools')
    d.n('blocked', 'app/tools/registry.py::Registry.search_blocked', 'code', cfg=['config/settings.yaml::retrieval.max_searches_per_turn', 'config/settings.yaml::retrieval.repeat_query_similarity'], note='A third search or a repeated query is refused.')
    d.n('fit', 'app/tools/registry.py::Registry.fit', 'code', cfg=['config/settings.yaml::retrieval.max_passages_per_turn', 'config/settings.yaml::retrieval.turn_context_tokens'], note='Passages are trimmed to the per-turn context budget.')
    d.n('dispatch', 'app/tools/registry.py::BoundTool._dispatch', 'code', cfg=['config/settings.yaml::agent.max_tool_calls', 'config/settings.yaml::agent.tool_retry'], note='Tool call and invalid-argument limits.')
    d.n('conclude', 'app/agent.py::Runner._conclude', 'code', note='After the model answered: limits, no-match decline, number and citation check, repair, guard.')
    d.n('transport', 'app/agent.py::LoggedTransport.handle_request', 'code', note='Every Groq request passes here: masking scan, prompt size note, token metering.')
    d.n('repair', 'app/agent.py::Runner._repair', 'code', note='Repair trimming: only the failing sentence and the passages it cites are sent.')
    d.group('Reason codes (config/reasons.yaml)')
    for code in ('model_fallback', 'circuit_open', 'no_headroom', 'request_too_large', 'malformed_tool_call', 'attempts_exhausted', 'model_failed', 'token_budget', 'limit_reached'):
        d.n(f'r_{code}', f'config/reasons.yaml::turn_reasons.{code}', 'config')
    d.n('retry', 'config/messages.yaml::answers.retry_later', 'config', note='What the customer sees when every model failed.')
    d.group('Session lease')
    d.n('lock', 'app/session.py::Sessions.lock', 'code', cfg=['config/settings.yaml::session.lease_seconds'], note='One turn per session at a time; a second answers SESSION_BUSY (HTTP 409).')
    d.e('ask', 'chain', '_chain')
    d.e('ask', 'refusal', 'headroom check before every request')
    d.e('refusal', 'r_circuit_open', 'cooling', 'cfg')
    d.e('refusal', 'r_no_headroom', 'no requests or tokens left', 'cfg')
    d.e('ask', 'reserve', 'reserve (inside _admit)', 'flow')
    d.e('ask', 'native', '_attempt')
    d.e('native', 'send', 'HTTP request', 'flow')
    d.e('send', 'quota', 'reserve("llm")')
    d.e('ask', 'status', 'failure_status')
    d.e('ask', 'failed', '429, 400, 413 or timeout')
    d.e('ask', 'ok', 'success')
    d.e('ask', 'r_request_too_large', '413: one retry with less context', 'cfg')
    d.e('ask', 'r_malformed_tool_call', '400: one retry that shows the error', 'cfg')
    d.e('ask', 'r_model_fallback', 'next model in the chain', 'cfg')
    d.e('ask', 'r_attempts_exhausted', 'attempts used up', 'cfg')
    d.e('messages', 'carried', 'results already obtained, trimmed after a 413')
    d.e('ask', 'messages', 'build(note, trimmed) callback', 'flow')
    d.e('native', 'transport', 'httpx transport', 'flow')
    d.e('transport', 'promptsize', 'note_prompt_size')
    d.e('ask', 'conclude', 'the reply (or None) is concluded by the caller', 'flow')
    d.e('native', 'turnbudget', 'check before each step', 'flow')
    d.e('turnbudget', 'r_token_budget', 'over budget', 'cfg')
    d.e('dispatch', 'blocked', 'search_blocked')
    d.e('dispatch', 'fit', 'fit')
    d.e('ask', 'r_model_failed', 'no model answered', 'cfg')
    d.e('r_model_failed', 'retry', 'customer wording', 'cfg')
    d.e('ask', 'r_limit_reached', 'steps used up', 'cfg')
    d.e('lock', 'ask', 'lease held for the turn', 'flow')
    d.e('conclude', 'repair', 'failed number or citation check')
    return d


def d11_eval(cm: CodeMap) -> Diagram:
    d = Diagram('11-eval-layer', 'D11. Eval layer: cases, runner, pipeline, checks, judge, metrics, database, API, page', 'flowchart',
                'An eval run drives the real app in process in the same database, writing only to eval_ collections; code checks mark most answers and the Jev judge marks three questions code cannot. '
                'Runs start from the command line only; the page and API read.', 'TB')
    d.group('Cases and the run')
    d.n('cases', 'eval/cases/chat_cases.yaml', 'data', 'chat_cases.yaml', note='The exam: cases with who asks, what is said and what must hold.')
    d.n('validate', 'scripts/eval_validate_cases.py::validate', 'code', note='Refuses to start on a mistyped field, unknown outcome or reason code, or a missing file.')
    d.n('main', 'eval/run.py::main', 'code', note='CLI: --smoke, --all, --group, --case, --limit, --dry-run, --no-judge.')
    d.n('execute', 'eval/run.py::execute', 'code', cfg=['config/eval.yaml::budget_usd'], note='Switches the process to the eval_ collections, builds the pipeline and the judge, runs, stores.')
    d.n('runall', 'eval/runner.py::Runner.run', 'code', note='Runs the selected cases (a pool of cfg.concurrency workers) and stops starting new ones at the budget.')
    d.n('runner', 'eval/runner.py::Runner.run_case', 'code', cfg=['config/eval.yaml::repeats', 'config/eval.yaml::critical_field'], note='A critical case runs repeats times; it passes only if every repeat passes.')
    d.group('Collection guards')
    d.n('guard', 'eval/runner.py::assert_eval_prefix', 'code', note='The collection prefix must be eval_, and the SQLite file must be the eval one (assert_eval_storage), so a run can never write to the app\'s own storage.')
    d.n('use', 'eval/live.py::use_eval_db', 'code', note='Points every database call of the process at the eval run\'s own SQLite file and eval_ Qdrant collections.')
    d.n('noindex', 'eval/knowledge.py::KnowledgeStore.put', 'code', note='A write aimed at the bank\'s rows is refused; the knowledge view of the real collections offers only reads.')
    d.n('know', 'eval/knowledge.py::KnowledgeStore', 'code', cfg=['config/eval.yaml::knowledge_collections'], note='The bank documents are read from the app\'s own collections, read-only.')
    d.group('Driving the real pipeline')
    d.n('live', 'eval/live.py::LivePipeline.run_attempt', 'code', cfg=['config/eval.yaml::login_otp', 'config/eval.yaml::upload_wait_seconds'], note='Logs in with the demo OTP, uploads files, waits until Ready, sends each message.')
    d.n('send', 'eval/live.py::LivePipeline._send', 'code', note='POST /api/chat through an in-process TestClient.')
    d.n('app', 'app/main.py::create_app', 'code', note='The same application as production.')
    d.n('evidence', 'eval/evidence.py::passages', 'code', cfg=['config/eval.yaml::trace_wait_seconds'], note='Reads the stored trace of the turn for the checks and the judge.')
    d.group('Marking')
    d.n('checks', 'eval/checks.py::run_checks', 'code', note='16 code checks on the last turn; any failed check fails the case.')
    d.n('judging', 'eval/judging.py::judge_attempt', 'code', cfg=['config/eval.yaml::jev.low_confidence'], note='Relevance, sufficiency and groundedness; a doubtful judgment is flagged for review.')
    d.n('jev', 'eval/judge.py::JevJudge.judge', 'model', cfg=['config/eval.yaml::jev.model', 'config/eval.yaml::jev.judge_version'], note='Jev answers one multiple-choice question per call.')
    d.n('cache', 'collection:eval_judgments', 'data', note='Judgments are cached across runs.')
    d.n('spend', 'eval/spend.py::Spend.exhausted', 'code', cfg=['config/eval.yaml::budget_usd', 'config/eval.yaml::jev.price_per_mtok_input_usd'], note='At the limit no new case starts.')
    d.n('metrics', 'eval/metrics.py::compute_all', 'code', cfg=['config/eval.yaml::metrics.hit_k'], note='Overall, by group and by intent.')
    d.n('totals', 'eval/runner.py::totals', 'code', note='Pass rate, review list, tokens and shadow cost.')
    d.group('Results and readers')
    d.n('runs', 'collection:eval_runs', 'data')
    d.n('results', 'collection:eval_case_results', 'data')
    d.n('diff', 'eval/diff.py::diff_runs', 'code', note='Cases newly failing or passing, and metrics that moved.')
    d.n('report', 'eval/report.py::build_report', 'code', note='Failing and needs-review cases, masked.')
    d.n('kappa', 'eval/calibration.py::kappa_report', 'code', cfg=['config/eval.yaml::calibration.sample_size'], note='Cohen\'s kappa between your labels and Jev.')
    d.n('api', 'route:GET /api/eval/runs', 'code', note='Read-only routes under /api/eval, behind the admin token.')
    d.n('queries', 'app/eval_queries.py::runs', 'code', note='Reads the eval_ collections through a read-only store.')
    d.n('page', 'frontend/src/obs/EvaluationPage.jsx::RunsTab', 'code', 'EvaluationPage (RunsTab and the other tabs)', note='Runs, run detail, compare, judge and OCR tabs.')
    d.group('OCR gold set')
    d.n('slips', 'scripts/eval_make_slips.py::generate', 'code', note='20 invented slips x 6 degradations with a truth file.')
    d.n('ocrrun', 'eval/ocr_run.py::execute', 'code', cfg=['config/eval.yaml::ocr.default_limit', 'config/eval.yaml::ocr.vlm_reserve'], note='OCR-only (free) or the full cascade on a balanced set; keeps vision calls in reserve.')
    d.n('ocrscore', 'eval/ocr_eval.py::score_image', 'code', note='Five buckets per field; silent wrong is the number to watch.')
    d.n('ocrdb', 'collection:eval_ocr_results', 'data')
    d.e('cases', 'validate', 'read and checked', 'flow')
    d.e('validate', 'main', 'errors stop the run', 'flow')
    d.e('main', 'execute', 'execute')
    d.e('main', 'guard', 'assert_eval_prefix')
    d.e('execute', 'use', 'use_eval_db')
    d.e('use', 'noindex', 'refuse bank writes')
    d.e('execute', 'know', 'knowledge_store', 'flow')
    d.e('execute', 'runall', 'Runner.run', 'flow')
    d.e('runall', 'runner', 'run_case for each case')
    d.e('runner', 'live', 'run_attempt', 'flow')
    d.e('live', 'send', '_run_session, then _send', 'flow')
    d.e('send', 'app', 'TestClient', 'flow')
    d.e('live', 'evidence', 'trace evidence', 'flow')
    d.e('runner', 'checks', 'run_checks', 'flow')
    d.e('runner', 'judging', 'judge_attempt', 'flow')
    d.e('judging', 'jev', 'JevJudge.judge')
    d.e('jev', 'cache', 'cache by input', 'flow')
    d.e('jev', 'spend', 'budget check before each call', 'flow')
    d.e('execute', 'metrics', 'compute_all', 'flow')
    d.e('execute', 'totals', 'totals', 'flow')
    d.e('execute', 'runs', 'start_run and finish_run', 'flow')
    d.e('runner', 'results', 'save_result', 'flow')
    d.e('runs', 'diff', 'two runs', 'flow')
    d.e('results', 'report', 'failing cases', 'flow')
    d.e('cache', 'kappa', 'judgments to label', 'flow')
    d.e('runs', 'queries', 'read-only', 'flow')
    d.e('api', 'queries', 'runs', 'flow')
    d.e('page', 'api', 'useEvalQuery', 'http')
    d.e('slips', 'ocrrun', 'images and truth.json', 'flow')
    d.e('ocrrun', 'ocrscore', 'score_image')
    d.e('ocrrun', 'ocrdb', 'save', 'flow')
    return d


# ------------------------------------------------------------------ generated diagrams (built from the index)

PROMPT_PATH = {   # reader function -> the path that uses it
    'app/agent.py::system_prompt': 'agent path (step 12): Runner.run builds the system prompt',
    'app/chat.py::Chat._step_knowledge': 'knowledge path (step 13): one call, no tools',
    'app/chat.py::Chat._upload_answer': 'upload question path (step 9)',
    'app/agent.py::Runner._repair': 'repair of one failing sentence after the number check',
    'app/agent.py::Runner.answer.build': 'one-call answers: fills {{passages}}, {{decline_token}}, {{bank_name}}',
    'app/ingest/images.py::ImageCascade.extract': 'image cascade (customer uploads and bank ingest)',
    'app/ingest/images.py::ImageCascade._ask_field': 're-read of one differing field',
    'app/ingest/fields.py::resolve': 're-read of one differing field',
    'app/agent.py::Runner._native': 'repair call (same adapter as the answer call)',
    'app/obs.py::config_snapshot': 'config snapshot for the dashboard',
    'eval/live.py::prompt_fragments': 'eval leak check (system prompt text must not reach a reply)',
}


def d03_prompts(cm: CodeMap) -> list[Diagram]:
    family = 'D3. Prompt map: which function loads each prompt, what fills it, which path uses it'
    intro = ('Every model prompt is a file in prompts/. app/config.py loads them all at start (load_settings); each prompt is then read by the function shown (found by searching the code for the prompt name). '
             'Variables are the {{name}} and {name} placeholders found in the file, with their line.')
    stems = list(cm.prompts)
    sizes = [3, 3, 3]
    chunks, start = [], 0
    for size in sizes:
        chunks.append(stems[start:start + size])
        start += size
    if start < len(stems):
        chunks.append(stems[start:])
    out = []
    for number, chunk in enumerate(chunks, 1):
        d = Diagram(f'03-prompt-map-part{number}', family, 'flowchart', intro + f' Part {number} of {len(chunks)}.', 'LR')
        d.family, d.part = family, {'i': number, 'n': len(chunks), 'title': ', '.join(chunk)[:60]}
        d.group('Loader')
        d.n('loader', 'app/config.py::load_settings', 'code', note='Reads every file in prompts/ into settings.prompts, and refuses to start if a required prompt is missing.')
        for stem in chunk:
            prompt = cm.prompts[stem]
            d.group(f'{prompt["file"].split("/")[-1]}')
            variables = ', '.join(f"{v['name']} L{v['line']}" for v in prompt['variables'][:5]) or 'no variables'
            d.n(f'p_{stem}', prompt['file'], 'prompt', stem, example=f'variables: {variables}')
            d.e('loader', f'p_{stem}', 'loads', 'flow')
            seen = set()
            for reader in prompt['readers']:
                fn = reader['function']
                if fn == 'app/config.py::load_settings' or fn in seen or fn not in cm.py.symbols:
                    continue
                seen.add(fn)
                rid = 'f_' + re.sub(r'\W', '_', fn)
                if rid not in d.nodes:
                    d.n(rid, fn, 'code')
                    text = PROMPT_PATH.get(fn)
                    if text:
                        pid = 'u_' + re.sub(r'\W', '_', text)[:40]
                        if pid not in d.nodes:
                            d.n(pid, fn, 'code', label=text, note=f'Used by: {text}.')
                        d.e(rid, pid, 'serves', 'flow')
                d.e(f'p_{stem}', rid, f"read at line {reader['line']}", 'prompt')
        out.append(d)
    return out


FLOW_NODES = {   # id: (anchor, kind, label, config keys, what it does)
    'start': ('app/chat.py::Chat._step_flow_start', 'code', None, [], 'Step 5: a verified customer gets the first question, a guest the login prompt.'),
    'open': ('app/chat.py::Chat._open_flow', 'code', None, [], 'Opens the request through the same tool the model would use.'),
    'set': ('app/flows.py::Flows.set_slots', 'code', None, [], 'Validates each option against the flow file, stores the slot, checks frozen account and duplicates.'),
    'next': ('app/flows.py::Flows.next_step', 'code', None, [], 'The first step whose slot is not filled yet.'),
    'fast': ('app/flows.py::Flows.fast', 'code', None, ['config/settings.yaml::flow.idle_minutes'], 'Reads an answer to the open question, or confirm, change, cancel; an idle request expires.'),
    'leaves': ('app/flows.py::Flows._leaves_to_router', 'code', None, ['config/conversation.yaml::flow_answer.question_starts'], 'A question, change command, urgent or personal matter, other service or app-help request is not consumed: the router goes on.'),
    'read': ('app/flows.py::Flows._read_choices', 'code', None, [], 'Reads the options a sentence names for this step and the next ones; two different options are not an answer.'),
    'addr': ('app/flows.py::Flows.address_turn', 'code', None, ['config/messages.yaml::flow.address_need'], 'Address step: reads line, city, state and PIN from the text and asks only for what is missing.'),
    'summary': ('app/flows.py::Flows.summary', 'code', None, [], 'Builds the summary and a pending action that expires.'),
    'pending': ('collection:pending_actions', 'data', None, [], ''),
    'submit': ('app/flows.py::Flows.submit', 'code', None, [], 'Idempotent insert of the request; only after the customer\'s own confirm.'),
    'requests': ('collection:requests', 'data', None, [], ''),
    'audit': ('collection:audit_log', 'data', None, [], ''),
    'cancel': ('app/flows.py::Flows.cancel', 'code', None, ['config/messages.yaml::flow.cancelled'], 'Drops the open request and its pending action.'),
}


def d04_flow(cm: CodeMap, name: str) -> list[Diagram]:
    file = f'config/flows/{name}.yaml'
    flow = yaml.safe_load((ROOT / file).read_text(encoding='utf-8'))
    family = f'D4. Flow state machine: {flow["title"]}'
    titles = ['Start', 'Collecting the answers', 'Confirm and submit']
    intro = ('States and questions come from the flow file; the arrows are the code that moves between them (Flows.fast reads each answer, Flows.set_slots checks and stores it, '
             'Flows.summary builds the confirmation, Flows.submit runs only after the customer\'s own "confirm").')
    out = []

    def make(index, ids):
        d = Diagram(f'04-flow-{name.replace("_", "-")}-part{index}', family, 'flowchart', intro + f' Part {index} of 3: {titles[index - 1]}.', 'TB')
        d.family, d.part = family, {'i': index, 'n': 3, 'title': titles[index - 1]}
        for nid in ids:
            anchor, kind, label, cfg, note = FLOW_NODES[nid]
            d.n(nid, anchor, kind, label, cfg=cfg, note=note)
        out.append(d)
        return d
    d = make(1, ['start', 'open', 'set', 'next'])
    d.n('trigger', f'{file}::triggers', 'config', note='Phrases that start this request in code.')
    d.n('ask0', f'{file}::steps[0].question', 'config', example='options: ' + (', '.join(str(o['label']) for o in flow['steps'][0].get('options', [])) or 'free text'))
    d.e('trigger', 'start', 'phrase matched', 'cfg')
    d.e('start', 'open', '_open_flow')
    d.e('open', 'set', 'set_slots with no values yet', 'flow')
    d.e('set', 'next', 'next_step')
    d.e('next', 'ask0', 'first question', 'flow')
    d = make(2, ['fast', 'leaves', 'read', 'addr', 'set'])
    for index, step in enumerate(flow['steps']):
        d.n(f'ask{index}', f'{file}::steps[{index}].question', 'config', example='options: ' + (', '.join(str(o['label']) for o in step.get('options', [])) or 'free text'))
        d.n(f'bad{index}', f'{file}::steps[{index}].on_invalid', 'config')
        d.e(f'ask{index}', 'fast', 'customer answers', 'flow')
        d.e('fast', f'bad{index}', 'not an allowed option: the step\'s own message', 'cfg')
    d.e('fast', 'leaves', 'is the message for the open request?')
    d.e('fast', 'read', 'choice step')
    d.e('fast', 'addr', 'address step')
    d.e('fast', 'set', 'a valid option or value')
    d.e('read', 'set', 'values found', 'flow')
    d.e('addr', 'set', 'address complete')
    d = make(3, ['set', 'summary', 'pending', 'fast', 'submit', 'requests', 'audit', 'cancel'])
    d.n('buttons', f'{file}::confirm_buttons', 'config')
    d.n('change', f'{file}::change_buttons', 'config')
    d.n('done', f'{file}::success_template', 'config')
    d.n('summary_text', f'{file}::summary_template', 'config')
    d.e('set', 'summary', 'all slots filled')
    d.e('summary', 'summary_text', 'summary text', 'cfg')
    d.e('summary', 'pending', 'put', 'data')
    d.e('summary', 'buttons', 'AWAITING_CONFIRM', 'cfg')
    d.e('fast', 'submit', '"confirm" typed by the customer')
    d.e('submit', 'requests', 'insert once (idempotency key)', 'data')
    d.e('submit', 'audit', 'audit event', 'data')
    d.e('submit', 'done', 'reply', 'cfg')
    d.e('fast', 'change', '"change" restarts one step', 'cfg')
    d.e('fast', 'cancel', '"cancel"')
    return out


TOOL_PARTS = [
    ('Knowledge and rates', ['search_bank_knowledge', 'lookup_rate', 'emi_calculator']),
    ('Escalation and login', ['escalate_to_human', 'start_authentication']),
    ('Uploaded files', ['search_my_documents', 'list_my_documents', 'delete_my_documents']),
    ('Account data', ['get_balance', 'get_statement', 'get_card_info']),
    ('Service requests', ['chequebook_set_slots', 'debit_card_set_slots', 'flow_status', 'flow_summary', 'flow_cancel']),
]


def d07_tools(cm: CodeMap) -> list[Diagram]:
    family = 'D7. Tool map: every tool, where it is registered, who may call it'
    covered = {name for _, names in TOOL_PARTS for name in names}
    plan = [*TOOL_PARTS, *([('Other tools', [t['name'] for t in cm.tools if t['name'] not in covered])] if any(t['name'] not in covered for t in cm.tools) else [])]
    intro = ('All tools are registered in Registry._build. Registry.visible decides which ones a model is shown for the session\'s login and request state; the tools in observability.account_tools '
             'also re-check the verified session when they run (BoundTool._dispatch), so visibility is never the only guard.')
    out = []
    for index, (title, names) in enumerate(plan, 1):
        d = Diagram(f'07-tool-map-part{index}', family, 'flowchart', intro + f' Part {index} of {len(plan)}: {title}.', 'LR')
        d.family, d.part = family, {'i': index, 'n': len(plan), 'title': title}
        tools = [t for t in cm.tools if t['name'] in names]
        d.group('Who may see it (Registry.visible)')
        d.n('build', 'app/tools/registry.py::Registry._build', 'code', note='The registration table.')
        if any(t['guest'] for t in tools):
            d.n('guest', 'app/tools/registry.py::Registry.visible', 'code', label='Guest (not verified)', note='Public tools only.')
        if any(t['guest'] and t['name'] != 'start_authentication' or t['verified_only'] for t in tools):
            d.n('verified', 'app/tools/registry.py::Registry.visible', 'code', label='Verified, no open request', note='Public tools except start_authentication, plus account tools and the service tools named in the message.')
        if any(t['in_open_request'] for t in tools):
            d.n('flow', 'app/tools/registry.py::Registry.visible', 'code', label='Verified, request open', note='Knowledge search, flow tools and escalation; EMI and rates only while collecting.')
        if any(t['needs_uploads'] for t in tools):
            d.n('uploads', 'app/tools/registry.py::Registry.uploads', 'code', label='Session has uploaded files', note='Adds search_my_documents, list_my_documents, delete_my_documents.')
        if any(t['login_checked_at_run'] for t in tools):
            d.n('acct', 'config/observability.yaml::account_tools', 'config', note='Tools that re-check login at run time.')
            d.n('dispatch', 'app/tools/registry.py::BoundTool._dispatch', 'code', note='Checks login, visibility, replay, call limit, schema, search caps, then audits.')
        d.group('Tools')
        for tool in tools:
            tid = 't_' + tool['name']
            d.n(tid, f'tool:{tool["name"]}', 'code', tool['name'], note=cm.config.keys.get(('config/conversation.yaml', tool['description_key']), {}).get('value') or '')
            d.e('build', tid, 'registers', 'flow')
            if tool['guest'] and 'guest' in d.nodes:
                d.e('guest', tid, 'sees', 'flow')
            if (tool['guest'] and tool['name'] != 'start_authentication' or tool['verified_only']) and 'verified' in d.nodes:
                d.e('verified', tid, 'sees', 'flow')
            if tool['in_open_request'] and 'flow' in d.nodes:
                d.e('flow', tid, 'sees', 'flow')
            if tool['needs_uploads'] and 'uploads' in d.nodes:
                d.e('uploads', tid, 'sees', 'flow')
            if tool['login_checked_at_run']:
                d.e('acct', tid, 'login re-checked', 'cfg')
        d.group('What each tool runs')
        for tool in tools:
            callback = next((c for c in tool['callbacks'] if c in cm.py.symbols), None)
            if callback:
                node = 'c_' + re.sub(r'\W', '_', callback)
                if node not in d.nodes:
                    d.n(node, callback, 'code')
                d.e(f't_{tool["name"]}', node, 'runs', 'flow')
        out.append(d)
    return out


GROUPS = {   # slug: (title, member test, themes: [(theme, [files])])
    '08-connectivity-core': ('D8a. Connectivity: core chat, agent, session, tools', lambda f: f in {
        'app/chat.py', 'app/agent.py', 'app/api.py', 'app/main.py', 'app/config.py', 'app/db.py', 'app/flows.py', 'app/session.py', 'app/rag.py', 'app/verify.py', 'app/llm.py', 'app/breaker.py',
        'app/handoff.py', 'app/money.py', 'app/names.py', 'app/prepass.py', 'app/reasons.py', 'app/unsupported.py', 'app/tools/registry.py', 'app/ingest/store.py', 'app/ingest/models.py'}, [
        ('Chat turn and login', ['app/chat.py', 'app/prepass.py', 'app/reasons.py', 'app/unsupported.py', 'app/handoff.py', 'app/session.py', 'app/flows.py']),
        ('Agent and tools', ['app/agent.py', 'app/breaker.py', 'app/verify.py', 'app/tools/registry.py', 'app/names.py', 'app/money.py', 'app/rag.py']),
        ('API and platform', ['app/api.py', 'app/main.py', 'app/config.py', 'app/db.py', 'app/llm.py', 'app/ingest/store.py', 'app/ingest/models.py'])]),
    '08b-connectivity-uploads': ('D8b. Connectivity: uploads, parsing, OCR and ingest', lambda f: f in {
        'app/uploads.py', 'app/upload_view.py', 'app/vision.py', 'app/previews.py', 'app/locations.py'} or f.startswith('app/ingest/') and f not in {'app/ingest/store.py', 'app/ingest/models.py'}, [
        ('Uploads and views', ['app/uploads.py', 'app/upload_view.py', 'app/previews.py', 'app/locations.py', 'app/vision.py']),
        ('Ingest', ['app/ingest/pipeline.py', 'app/ingest/parsers.py', 'app/ingest/chunking.py', 'app/ingest/embeddings.py', 'app/ingest/facts.py', 'app/ingest/validation.py']),
        ('Image cascade', ['app/ingest/images.py', 'app/ingest/fields.py'])]),
    '08c-connectivity-observability': ('D8c. Connectivity: logging, observability and eval API', lambda f: f in {
        'app/log.py', 'app/obs.py', 'app/obs_api.py', 'app/obs_files.py', 'app/obs_queries.py', 'app/usage.py', 'app/eval_api.py', 'app/eval_queries.py', 'app/eval_store.py'}, [
        ('Logging and traces', ['app/log.py', 'app/obs.py', 'app/usage.py', 'app/obs_files.py']),
        ('Dashboard and eval API', ['app/obs_api.py', 'app/obs_queries.py', 'app/eval_api.py', 'app/eval_queries.py', 'app/eval_store.py'])]),
    '08d-connectivity-eval': ('D8d. Connectivity: the eval package and its scripts', lambda f: f.startswith('eval/') or f in {'scripts/eval_validate_cases.py', 'scripts/seed_eval.py', 'scripts/eval_make_slips.py'}, [
        ('Run', ['eval/run.py', 'eval/runner.py', 'eval/live.py', 'eval/config.py', 'eval/spend.py', 'eval/evidence.py', 'eval/knowledge.py']),
        ('Marking', ['eval/checks.py', 'eval/judge.py', 'eval/judging.py', 'eval/metrics.py']),
        ('Reports and calibration', ['eval/diff.py', 'eval/report.py', 'eval/calibration.py', 'eval/calibrate.py']),
        ('OCR gold set and scripts', ['eval/ocr_eval.py', 'eval/ocr_run.py', 'scripts/eval_validate_cases.py', 'scripts/seed_eval.py', 'scripts/eval_make_slips.py'])]),
}


def d08_connectivity(cm: CodeMap, slug: str) -> list[Diagram]:
    title, member, themes = GROUPS[slug]
    modules = [f for f in cm.py.modules if member(f) and not f.endswith('__init__.py')]
    listed = {f for _, files in themes for f in files}
    themes = [*themes, *([('Other modules', [f for f in modules if f not in listed])] if any(f not in listed for f in modules) else [])]
    themes = [(theme, [f for f in files if f in modules]) for theme, files in themes]
    themes = [(theme, files) for theme, files in themes if files]
    intro = ('One box per module with its purpose (the first line of its docstring). An arrow is an import inside this part; its label is the number of function-to-function call edges found between the two modules '
             '(exact or inferred; name-only guesses are left out). Imports to and from modules outside this part are listed in the Table tab.')
    crossing: dict[tuple[str, str], int] = defaultdict(int)
    for edge in cm.py.calls.values():
        if edge['conf'] == 'guess':
            continue
        a = cm.py.symbols[edge['from']]['file'] if edge['from'] in cm.py.symbols else edge['from'].split('::')[0]
        b = cm.py.symbols[edge['to']]['file'] if edge['to'] in cm.py.symbols else None
        if b and a != b:
            crossing[(a, b)] += 1
    imports = {(i['from'], i['to']) for i in cm.py.imports if i['from'] != i['to']}
    out = []
    for number, (theme, files) in enumerate(themes, 1):
        d = Diagram(f'{slug}-part{number}', title, 'flowchart', intro + f' Part {number} of {len(themes)}: {theme}.', 'LR')
        d.family, d.part = title, {'i': number, 'n': len(themes), 'title': theme}
        ids = {}
        for file in files:
            ids[file] = 'm_' + re.sub(r'\W', '_', file)
            d.n(ids[file], file, 'code', Path(file).name, note=cm.py.modules[file]['doc'] or '')
        for a, b in sorted(imports):
            if a in ids and b in ids:
                count = crossing.get((a, b), 0)
                d.e(ids[a], ids[b], f'{count} calls' if count else '', 'import')
        rows = ['', '## Imports outside this part', '', '| Module | Imports (calls found) | Imported by (calls found) |', '|---|---|---|']
        for file in files:
            out_edges = sorted(b for a, b in imports if a == file and b not in ids)
            in_edges = sorted(a for a, b in imports if b == file and a not in ids)
            fmt = lambda src, dst: f"`{dst}`{' (' + str(crossing[(src, dst)]) + ')' if crossing.get((src, dst)) else ''}"
            rows.append(f"| `{file}` | {', '.join(fmt(file, b) for b in out_edges) or 'none'} | {', '.join(fmt(a, file) for a in in_edges) or 'none'} |")
        d.extra = '\n'.join(rows)
        out.append(d)
    return out


DATA_GROUPS = {   # slug: (title, collections)
    '10-data-customers': ('D10a. Data: customers, accounts, cards', ['users', 'accounts', 'cards']),
    '10b-data-requests': ('D10b. Data: transactions, requests, audit log', ['transactions', 'requests', 'audit_log']),
    '10c-data-sessions': ('D10c. Data: sessions, pending actions, quota usage', ['sessions', 'pending_actions', 'quota_usage']),
    '10d-data-documents': ('D10d. Data: documents, sections, chunks', ['documents', 'sections', 'chunks']),
    '10e-data-extractions': ('D10e. Data: image extractions and rate tables', ['extractions', 'rate_rows', 'rate_tables']),
    '10f-data-traces': ('D10f. Data: traces, spans, events', ['obs_traces', 'obs_spans', 'obs_events']),
    '10g-data-previews': ('D10g. Data: observability sessions, documents, previews', ['obs_sessions', 'obs_documents', 'obs_previews']),
    '10h-data-eval': ('D10h. Data: evaluation runs, results, judgments', ['eval_runs', 'eval_case_results', 'eval_judgments']),
    '10i-data-other': ('D10i. Data: OCR results and config snapshots', ['eval_ocr_results', 'obs_config_snapshots']),
}

def d10_data(cm: CodeMap, slug: str) -> Diagram:
    title, names = DATA_GROUPS[slug]
    names = [n for n in names if n in cm.collections]
    cap = 3
    d = Diagram(slug, title, 'flowchart',
                f'A grey box is a collection (file:line is its index definition in app/db.py, or its first use). A green box is a function that reads (r), writes (w) or both. '
                f'The diagram shows up to {cap} functions per collection; the complete list is in the Table tab.', 'LR')
    full = ['', '## All readers and writers', '', '| Collection | Mode | Function | File:line |', '|---|---|---|---|']
    d.group('Collections')
    for name in names:
        d.n('col_' + name, f'collection:{name}', 'data', name)
    d.group('Functions')
    for name in names:
        row = cm.collections[name]
        uses: dict[str, set] = defaultdict(set)
        for mode, key in (('r', 'readers'), ('w', 'writers'), ('ref', 'refs')):
            for use in row[key]:
                uses[use['function']].add(mode)
                full.append(f"| {name} | {mode} | `{use['function'].split('::')[-1]}` | `{use['function'].split('::')[0]}:{use['line']}` |")
        for function, modes in sorted(uses.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:cap]:
            node = 'fn_' + re.sub(r'\W', '_', function)
            if node not in d.nodes:
                d.n(node, function, 'code')
            label = 'rw' if {'r', 'w'} <= modes else 'w' if 'w' in modes else 'r' if 'r' in modes else 'uses'
            d.e(node, 'col_' + name, label, 'data')
    d.extra = '\n'.join(full)
    return d


def match_route(cm: CodeMap, path: str):
    clean = re.sub(r'\{[^}]*\}', '{}', path)
    return next((r for r in cm.routes if re.sub(r'\{[^}]*\}', '{}', r['path']) == clean), None)


PAGES_PER_PART = 4


def d12_frontend(cm: CodeMap, part: str) -> list[Diagram]:
    titles = {'chat': ('12-frontend-chat', 'D12a. Frontend: the chat page and the API routes it calls'),
              'obs': ('12b-frontend-observability', 'D12b. Frontend: observability pages and the /api/obs routes they call'),
              'eval': ('12c-frontend-evaluation', 'D12c. Frontend: the Evaluation page and the /api/eval routes it calls')}
    slug, title = titles[part]
    notes = {'chat': 'The router in main.jsx sends / to the chat and /observability/* to the dashboard.',
             'obs': 'Every page reads /api/obs/* with the admin token, which the page keeps in memory only.',
             'eval': 'The Evaluation page reads /api/eval/* with the same admin token; runs start only from the command line.'}
    intro = 'A green box is a component, hook or helper with its file and line. A thick arrow is a fetch to a route found in the code (helper name on the arrow); a thin arrow is an import. ' + notes[part]
    is_eval_file = lambda f: Path(f).name.startswith(('Eval', 'evalFormat'))
    if part == 'chat':
        wanted, prefix = (lambda f: f.startswith('frontend/src/chat/') or f in {'frontend/src/api.js', 'frontend/src/main.jsx'}), '/api/'
    elif part == 'obs':
        wanted, prefix = (lambda f: f.startswith('frontend/src/obs/') and not is_eval_file(f)), '/api/obs'
    else:
        wanted, prefix = (lambda f: f.startswith('frontend/src/obs/') and is_eval_file(f)), '/api/eval'
    calls = [c for c in cm.front.api_calls if wanted(c['file']) and match_route(cm, c['path']) and match_route(cm, c['path'])['path'].startswith(prefix)]
    owners = list(dict.fromkeys(c['from'] for c in calls))
    # Page order follows the router so that each part holds neighbouring pages.
    page_order = [f"frontend/src/obs/{r['component']}.jsx::{r['component']}" for r in cm.front.routes if r['file'] == 'frontend/src/obs/ObsApp.jsx']
    owners.sort(key=lambda a: (page_order.index(a) if a in page_order else 99, a))
    chunks = [owners[i:i + PAGES_PER_PART] for i in range(0, len(owners), PAGES_PER_PART)] if part != 'chat' else [owners]
    out = []
    for number, chunk in enumerate(chunks, 1):
        many = len(chunks) > 1
        d = Diagram(f'{slug}-part{number}' if many else slug, title, 'flowchart', intro + (f' Part {number} of {len(chunks)}: pages {number * PAGES_PER_PART - PAGES_PER_PART + 1} to {min(len(owners), number * PAGES_PER_PART)}.' if many else ''), 'LR')
        if many:
            d.family, d.part = title, {'i': number, 'n': len(chunks), 'title': ', '.join(a.split('::')[-1] for a in chunk)[:60]}
        ids: dict[str, str] = {}

        def node(anchor, label=None):
            if anchor not in ids:
                ids[anchor] = 'n' + str(len(ids))
                d.n(ids[anchor], anchor, 'code', label)
            return ids[anchor]

        def main_symbol(file):
            anchor = f'{file}::{Path(file).stem}'
            return anchor if anchor in cm.front.symbols else file
        d.group('Pages, components and hooks')
        if part == 'chat':
            for route in cm.front.routes:
                anchor = {'ChatPage': 'frontend/src/chat/ChatPage.jsx::ChatPage', 'ObsApp': 'frontend/src/obs/ObsApp.jsx::ObsApp'}.get(route['component'])
                if route['file'] == 'frontend/src/main.jsx' and anchor:
                    node(anchor, f"route {route['path']}: {route['component']}")
            files = sorted({s['file'] for s in cm.front.symbols.values() if s['kind'] == 'module' and wanted(s['file'])})
            for file in files:
                node(main_symbol(file))
            for imp in cm.front.imports:
                if imp['from'] in files and imp['to'] in files:
                    d.e(node(main_symbol(imp['from'])), node(main_symbol(imp['to'])), 'imports', 'flow')
        for owner in chunk:
            node(owner)
        mine = [c for c in calls if c['from'] in chunk]
        d.group('API routes')
        for call in mine:
            route = match_route(cm, call['path'])
            target = f"route:{route['method']} {route['path']}"
            if target not in ids:
                ids[target] = 'n' + str(len(ids))
                d.n(ids[target], target, 'code')
            d.e(node(call['from']), ids[target], call['helper'], 'http')
        out.append(d)
    return out


def build_diagrams(cm: CodeMap) -> list[Diagram]:
    built: list = [*d01_chat_turn(cm), d02_router(cm, 1), d02_router(cm, 2), *d03_prompts(cm), *d04_flow(cm, 'chequebook'), *d04_flow(cm, 'debit_card'),
                   d05_upload_pipeline(cm), d05b_upload_question(cm), d06_knowledge(cm), *d07_tools(cm)]
    built += [part for slug in GROUPS for part in d08_connectivity(cm, slug)]
    built += [d09_reliability(cm)]
    built += [d10_data(cm, slug) for slug in DATA_GROUPS]
    built += [d11_eval(cm), *d12_frontend(cm, 'chat'), *d12_frontend(cm, 'obs'), *d12_frontend(cm, 'eval')]
    return apply_splits(built)


# ------------------------------------------------------------------ outputs: JSON index, search items, INDEX.md, index.html

def site(cm: CodeMap, anchor: str, line: int | None) -> str:
    """'Qual file:line' for a function anchor and a line in its file."""
    record = cm.py.symbols.get(anchor)
    return f"{record['qual'] or Path(record['file']).name} {record['file']}:{line or record['line']}" if record else f'{anchor} :{line or ""}'


def caller_sites(cm: CodeMap, anchor: str, limit: int = 8) -> list[str]:
    rows = sorted(cm.callers.get(anchor, []), key=lambda c: (c['conf'] == 'guess', c['from']))
    out = []
    for caller in rows[:limit]:
        label = site(cm, caller['from'], caller['lines'][0])
        suffix = {'exact': '', 'inferred': ' (inferred)', 'guess': ' (by name)'}[caller['conf']] + (' (reference)' if caller['kind'] == 'ref' else ' (dynamic)' if caller['kind'] == 'dynamic' else '')
        out.append(label + suffix)
    if len(rows) > limit:
        out.append(f'+{len(rows) - limit} more')
    return out


def export_index(cm: CodeMap) -> dict:
    """The whole index as plain data (code_index.json)."""
    symbols = []
    for record in cm.py.symbols.values():
        symbols.append({k: record[k] for k in ('anchor', 'kind', 'file', 'line', 'end', 'doc') if k in record} | {'callers': cm.callers.get(record['anchor'], [])})
    return {
        'modules': [{'file': f, 'doc': m['doc'], 'lines': m['lines']} for f, m in cm.py.modules.items()],
        'symbols': symbols,
        'imports': cm.py.imports,
        'calls': list(cm.py.calls.values()),
        'config_keys': [{k: v for k, v in r.items() if k != 'depth'} for r in cm.config.keys.values()],
        'prompts': list(cm.prompts.values()),
        'tools': cm.tools,
        'tool_mentions': cm.tool_mentions,
        'routes': cm.routes,
        'collections': list(cm.collections.values()),
        'reason_codes': list(cm.reason_codes.values()),
        'router_steps': cm.router_steps,
        'checks': cm.checks,
        'metrics': cm.metrics,
        'identifiers': {k: v for k, v in sorted(cm.py.identifiers.items())},
        'frontend': {'symbols': list(cm.front.symbols.values()), 'imports': cm.front.imports, 'api_calls': cm.front.api_calls, 'routes': cm.front.routes},
    }


def search_items(cm: CodeMap, anchor_map: dict | None = None) -> list[dict]:
    items = []
    for r in cm.py.symbols.values():
        if r['kind'] == 'module' and not r['file'].endswith('.py'):
            continue
        items.append({'t': r['kind'], 'n': r['qual'] or r['file'], 'a': r['anchor'], 'f': r['file'], 'l': r['line'], 'd': r['doc'], 'c': caller_sites(cm, r['anchor'])})
    for r in cm.front.symbols.values():
        importers = [f"{i['from']}:{i['line']}" for i in cm.front.imports if i['to'] == r['file']][:6] if r['kind'] == 'module' else []
        items.append({'t': r['kind'], 'n': r['qual'] or r['name'], 'a': r['anchor'], 'f': r['file'], 'l': r['line'], 'd': r['doc'], 'c': importers})
    for r in cm.config.keys.values():
        readers = [f"{site(cm, x['function'], x['line'])}{' (dynamic)' if x.get('dynamic') else ''}" for x in r['readers'][:6]]
        items.append({'t': 'config', 'n': r['key'], 'a': f"{r['file']}::{r['key']}", 'f': r['file'], 'l': r['line'], 'd': (r['value'] or ''), 'c': readers or ['no direct reader found (read by prefix, by a script, or unused)']})
    for p in cm.prompts.values():
        items.append({'t': 'prompt', 'n': p['stem'], 'a': p['file'], 'f': p['file'], 'l': 1, 'd': p['first'], 'c': [site(cm, x['function'], x['line']) for x in p['readers'][:8]]})
    for t in cm.tools:
        items.append({'t': 'tool', 'n': t['name'], 'a': f"tool:{t['name']}", 'f': t['file'], 'l': t['line'], 'd': ', '.join(t['callbacks'][:1]), 'c': [site(cm, x['function'], x['line']) for x in cm.tool_mentions.get(t['name'], [])[:8]]})
    for r in cm.routes:
        items.append({'t': 'route', 'n': f"{r['method']} {r['path']}", 'a': f"route:{r['method']} {r['path']}", 'f': r['file'], 'l': r['line'], 'd': r['handler'] or '',
                      'c': [f"{c['from'].split('::')[-1]} {c['file']}:{c['line']}" for c in cm.front.api_calls if match_route(cm, c['path']) is r][:6]})
    for r in cm.collections.values():
        items.append({'t': 'collection', 'n': r['name'], 'a': f"collection:{r['name']}", 'f': r['file'], 'l': r['line'], 'd': f"{len(r['readers'])} readers, {len(r['writers'])} writers",
                      'c': [f"w {site(cm, u['function'], u['line'])}" for u in r['writers'][:4]] + [f"r {site(cm, u['function'], u['line'])}" for u in r['readers'][:4]]})
    for r in cm.reason_codes.values():
        items.append({'t': 'reason code', 'n': r['code'], 'a': f"config/reasons.yaml::{r['kind']}.{r['code']}", 'f': r['file'] or '', 'l': r['line'] or 0, 'd': r['kind'], 'c': [site(cm, u['function'], u['line']) for u in (r['raised'] or r.get('mentioned', []))[:6]]})
    for r in cm.checks:
        items.append({'t': 'check', 'n': r['name'], 'a': r['anchor'], 'f': 'eval/checks.py', 'l': cm.py.symbols[r['anchor']]['line'], 'd': cm.py.symbols[r['anchor']]['doc'], 'c': caller_sites(cm, r['anchor'])})
    for r in cm.metrics:
        items.append({'t': 'metric', 'n': r['name'], 'a': f"{r['function']}#{r['name']}", 'f': r['file'], 'l': r['line'], 'd': r['function'].split('::')[-1], 'c': caller_sites(cm, r['function'])})
    for name, uses in cm.py.identifiers.items():
        items.append({'t': 'field', 'n': name, 'a': name, 'f': uses[0]['function'].split('::')[0], 'l': uses[0]['line'], 'd': 'string key used in code', 'c': [site(cm, u['function'], u['line']) for u in uses[:6]]})
    if anchor_map:
        for item in items:
            if item['a'] in anchor_map:
                item['g'] = anchor_map[item['a']][:6]
    return items


BEHAVIOUR_FILES = ['app/chat.py', 'app/agent.py', 'app/session.py', 'app/flows.py', 'app/rag.py', 'app/verify.py', 'app/unsupported.py', 'app/handoff.py', 'app/uploads.py', 'app/upload_view.py', 'app/breaker.py', 'app/reasons.py', 'app/tools/registry.py']


def index_markdown(cm: CodeMap) -> str:
    def callers(anchor, limit=3):
        rows = caller_sites(cm, anchor, limit)
        return '<br>'.join(f'`{r}`' if not r.startswith('+') else r for r in rows) or '(entry point or dynamic)'

    def one(text):
        return (text or '').replace('|', '/').replace('\n', ' ')[:140]
    out = ['# Code map index', '',
           'Everything in `code_index.json` that matters, with file:line and who calls it. Generated by `scripts/gen_code_map.py`; do not edit by hand. '
           'A caller marked (inferred) was found through a typed variable; (by name) means the method name is unique in the code but the receiver was not typed. Calls that go through a framework or a string name (tools, router steps by name) show as (dynamic) or are listed under the tool\'s "named in".', '']
    out += ['## Router steps (config/router.yaml order)', '', '| # | Step | File:line | Phrases and settings | Called from | Purpose |', '|---|---|---|---|---|---|']
    keys = {name: key for name, key, *_ in ROUTER_STEPS}
    for s in cm.router_steps:
        rec = cm.py.symbols.get(s['anchor'])
        cfg = keys.get(s['name'], '')
        r = cm.resolve(cfg) if cfg else None
        out.append(f"| {s['position']} | `{s['name']}` | `{rec['file']}:{rec['line']}` | {('`' + r['file'] + ':' + str(r['line']) + '` ' + cfg.split('::')[1]) if r else ''} | {callers(s['anchor'])} | {one(rec['doc'])} |")
    out += ['', '## Behaviour handlers', '', '| Function | File:line | Called from | Purpose |', '|---|---|---|---|']
    for r in sorted((r for r in cm.py.symbols.values() if r['file'] in BEHAVIOUR_FILES and r['kind'] in {'function', 'method'} and not r['name'].startswith('__')), key=lambda r: (BEHAVIOUR_FILES.index(r['file']), r['line'])):
        out.append(f"| `{r['qual']}` | `{r['file']}:{r['line']}` | {callers(r['anchor'])} | {one(r['doc'])} |")
    out += ['', '## Tools (registered in Registry._build)', '', '| Tool | File:line | Runs | Who sees it | Login re-checked at run time | Named in |', '|---|---|---|---|---|---|']
    for t in cm.tools:
        who = ', '.join(x for x, on in (('guests', t['guest']), ('verified customers', t['verified_only']), ('while a request is open', t['in_open_request']), ('only with uploaded files', t['needs_uploads'])) if on) or 'see Registry.visible'
        mentions = '<br>'.join(f"`{site(cm, m['function'], m['line'])}`" for m in cm.tool_mentions.get(t['name'], [])[:3]) or ''
        callback = next((c for c in t['callbacks'] if c in cm.py.symbols), None)
        out.append(f"| `{t['name']}` | `{t['file']}:{t['line']}` | {('`' + site(cm, callback, None) + '`') if callback else ''} | {who} | {'yes' if t['login_checked_at_run'] else 'no'} | {mentions} |")
    out += ['', '## HTTP routes', '', '| Route | File:line | Handler | Called from the frontend |', '|---|---|---|---|']
    for r in cm.routes:
        calls = '<br>'.join(f"`{c['from'].split('::')[-1]} {c['file']}:{c['line']}`" for c in cm.front.api_calls if match_route(cm, c['path']) is r)
        out.append(f"| `{r['method']} {r['path']}` | `{r['file']}:{r['line']}` | `{(r['handler'] or '').split('::')[-1]}` | {calls} |")
    out += ['', '## Prompts', '', '| Prompt | Variables (line) | Loaded by | Read by |', '|---|---|---|---|']
    for p in cm.prompts.values():
        variables = ', '.join(f"{v['name']} L{v['line']}" for v in p['variables']) or 'none'
        loader = p.get('loader')
        reads = '<br>'.join(f"`{site(cm, x['function'], x['line'])}`" for x in p['readers'] if x['function'] != 'app/config.py::load_settings')
        out.append(f"| `{p['file']}` | {variables} | {('`' + site(cm, loader['function'], loader['line']) + '`') if loader else ''} | {reads} |")
    out += ['', '## Reason codes', '', '| Code | Config line | Raised or mentioned at |', '|---|---|---|']
    for r in sorted(cm.reason_codes.values(), key=lambda r: (r['kind'], r['code'])):
        where = '<br>'.join(f"`{site(cm, u['function'], u['line'])}`" for u in (r['raised'] or r.get('mentioned', []))[:4])
        out.append(f"| `{r['code']}` | {('`' + r['file'] + ':' + str(r['line']) + '` ' + r['kind']) if r['file'] else 'not defined in config'} | {where or 'not found in code'} |")
    out += ['', '## Eval checks (eval/checks.py CHECKS)', '', '| # | Check | File:line | Called from |', '|---|---|---|---|']
    for c in cm.checks:
        out.append(f"| {c['position']} | `{c['name']}` | `eval/checks.py:{cm.py.symbols[c['anchor']]['line']}` | {callers(c['anchor'])} |")
    out += ['', '## Eval metrics (eval/metrics.py)', '', '| Metric | File:line | Computed in |', '|---|---|---|']
    for m in cm.metrics:
        out.append(f"| `{m['name']}` | `{m['file']}:{m['line']}` | `{m['function'].split('::')[-1]}` |")
    out += ['', '## SQLite tables and Qdrant collections', '', '| Collection | File:line | Writers | Readers |', '|---|---|---|---|']
    for r in cm.collections.values():
        w = '<br>'.join(f"`{site(cm, u['function'], u['line'])}`" for u in r['writers'][:3]) + (f" +{len(r['writers']) - 3} more" if len(r['writers']) > 3 else '')
        rd = '<br>'.join(f"`{site(cm, u['function'], u['line'])}`" for u in r['readers'][:3]) + (f" +{len(r['readers']) - 3} more" if len(r['readers']) > 3 else '')
        out.append(f"| `{r['name']}` | `{r['file']}:{r['line']}` | {w} | {rd} |")
    read = sorted((r for r in cm.config.keys.values() if r['readers']), key=lambda r: (r['file'], r['line']))
    out += ['', f'## Config keys read by code ({len(read)} of {len(cm.config.keys)} keys)', '',
            'A key is listed when a function reads it, or one of its parents, by name. Keys read only through a loop or a computed name show under their parent. The rest are in `code_index.json` with `readers: []`.', '',
            '| Key | File:line | Value | Read by |', '|---|---|---|---|']
    for r in read:
        who = '<br>'.join(f"`{site(cm, x['function'], x['line'])}`{' (dynamic)' if x.get('dynamic') else ''}" for x in r['readers'][:3]) + (f" +{len(r['readers']) - 3} more" if len(r['readers']) > 3 else '')
        out.append(f"| `{r['key']}` | `{r['file']}:{r['line']}` | {one(r['value'] or '')} | {who} |")
    return '\n'.join(out) + '\n'


def md_to_html(md: str) -> str:
    """The small subset of markdown the generated tables use: **bold**, ## headings, pipe tables and `code`."""
    import html as _html

    def cell(text):
        text = _html.escape(text.strip()).replace('&lt;br&gt;', '<br>')
        return re.sub(r'`([^`]*)`', r'<code>\1</code>', text)
    out, table = [], []

    def flush():
        if table:
            head, *rows = [r for r in table if not re.fullmatch(r'\|[\s\-|:]+\|', r)]
            out.append('<table><thead><tr>' + ''.join(f'<th>{cell(c)}</th>' for c in head.strip('|').split('|')) + '</tr></thead><tbody>'
                       + ''.join('<tr>' + ''.join(f'<td>{cell(c)}</td>' for c in row.strip('|').split('|')) + '</tr>' for row in rows) + '</tbody></table>')
            table.clear()
    for line in md.splitlines():
        if line.startswith('|'):
            table.append(line)
            continue
        flush()
        if line.startswith('## '):
            out.append(f'<h3>{_html.escape(line[3:])}</h3>')
        elif line.startswith('**') and line.endswith('**'):
            out.append(f'<p><strong>{_html.escape(line.strip("*"))}</strong></p>')
        elif line.strip():
            out.append(f'<p>{cell(line)}</p>')
    flush()
    return '\n'.join(out)


def callee_sites(cm: CodeMap, anchor: str, limit: int = 10) -> list[str]:
    """What a function calls: 'Qual file:line (called at line N)', exact and inferred edges first."""
    rows = sorted((e for (src, _, _), e in cm.py.calls.items() if src == anchor), key=lambda e: (e['conf'] == 'guess', e['to']))
    out = []
    for edge in rows[:limit]:
        target = cm.py.symbols.get(edge['to'])
        if target:
            tag = {'exact': '', 'inferred': ' (inferred)', 'guess': ' (by name)'}[edge['conf']]
            out.append(f"{target['qual'] or Path(target['file']).name} {target['file']}:{target['line']} (called at line {edge['lines'][0]}){tag}")
    if len(rows) > limit:
        out.append(f'+{len(rows) - limit} more')
    return out


def viewer_data(cm: CodeMap, diagrams: list[Diagram], renderer: Renderer) -> dict:
    """Everything the viewer needs: the diagrams, one info record per node (name, file:line, config keys, callers, callees) and the arrows."""
    items = search_items(cm)
    by_anchor = {item['a']: item for item in items}
    anchor_map: dict[str, list] = defaultdict(list)
    out = []
    for d in diagrams:
        nodes = {}
        for node in d.nodes.values():
            found = renderer.where(node['anchor'], d.slug)
            item = by_anchor.get(node['anchor'], {})
            cfg = [{'key': r['label'], 'file': r['file'], 'line': r['line'], 'value': r['value']} for r in (renderer.where(a, d.slug) for a in node['cfg'])]
            if found['kind'] == 'config' and not cfg:
                cfg = [{'key': found['label'], 'file': found['file'], 'line': found['line'], 'value': found['value']}]
            name = renderer.expand(node['label'], d.slug) if node['label'] else found['label']
            info = {'name': name, 'kind': node['kind'], 'file': found['file'], 'line': found['line'], 'doc': node['note'] or found['doc'] or '', 'cfg': cfg,
                    'callers': item.get('c', []), 'calls': callee_sites(cm, node['anchor']) if node['anchor'] in cm.py.symbols else item.get('calls', [])}
            if node.get('goto'):
                info['goto'] = node['goto']
            nodes[node['id']] = info
            if node['kind'] != 'stub':
                anchor_map[node['anchor']].append([d.slug, node['id']])
        edges = [[a, b, renderer.expand(label, d.slug), kind] for _, a, b, label, kind in (i for i in d.items if i[0] == 'edge')]
        out.append({'id': d.slug, 'title': d.title, 'family': d.family, 'part': d.part, 'intro': d.intro, 'kind': d.kind, 'mermaid': renderer.mermaid(d),
                    'table': md_to_html(renderer.table(d) + ('\n' + d.extra if d.extra else '')), 'nodes': nodes, 'edges': edges})
    return {'diagrams': out, 'search': search_items(cm, anchor_map), 'editor': EDITOR_URL_TEMPLATE, 'root': ROOT.as_posix(), 'legend': LEGEND}


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harbourline code map</title>
<style>
:root{--g:#d1fae5;--gs:#047857;--b:#dbeafe;--bs:#1d4ed8;--o:#ffedd5;--os:#c2410c;--k:#e5e7eb;--ks:#4b5563;--ink:#111827;--mut:#4b5563;--line:#d1d5db;--bg:#f8fafc;--focus:#1d4ed8}
*{box-sizing:border-box}
html,body{height:100%;margin:0;overflow:hidden}
body{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;color:var(--ink);background:#fff}
button,input{font:inherit;color:inherit}
button{background:#fff;border:1px solid var(--ks);border-radius:6px;padding:4px 9px;cursor:pointer;white-space:nowrap}
button:hover{background:#eef2ff}button[aria-pressed=true],button[aria-selected=true]{background:#1e3a8a;color:#fff;border-color:#1e3a8a}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
#app{display:flex;width:100vw;height:100vh;overflow:hidden}
#side{display:none;flex:none;width:300px;height:100%;flex-direction:column;background:var(--bg);border-right:1px solid var(--line);z-index:30}
#app.open #side{display:flex}
#side header{display:flex;align-items:center;justify-content:space-between;padding:10px 12px 4px}
#side h1{font-size:16px;margin:0}
#side .box{padding:6px 12px}
#q{width:100%;padding:7px 9px;border:1px solid var(--ks);border-radius:6px;background:#fff}
.legend span{display:inline-block;padding:1px 7px;margin:2px 3px 2px 0;border:1px solid;border-radius:4px;font-size:12px;color:var(--ink)}
.lg{background:var(--g);border-color:var(--gs)}.lb{background:var(--b);border-color:var(--bs)}.lo{background:var(--o);border-color:var(--os)}.lk{background:var(--k);border-color:var(--ks)}
#nav{flex:1;min-height:0;overflow-y:auto;padding:4px 6px 12px}
#nav a{display:block;padding:5px 8px;color:var(--ink);text-decoration:none;border-radius:5px;font-size:13px}
#nav a:hover{background:#e5e7eb}#nav a[aria-current=page]{background:#1e3a8a;color:#fff}
#nav .fam{font-weight:600;font-size:12px;color:var(--mut);padding:8px 8px 2px}
#nav a.part{margin-left:12px;font-size:12.5px}
#side footer{padding:6px 12px 10px;font-size:12px;color:var(--mut)}
#main{flex:1;min-width:0;height:100%;display:flex;flex-direction:column;background:#fff;position:relative}
#bar{flex:none;display:flex;align-items:center;gap:8px;padding:6px 10px;border-bottom:1px solid var(--line);background:#fff;min-height:44px}
#title{flex:1;min-width:0;margin:0;font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#controls{display:flex;gap:4px;align-items:center}
#zoom-label{min-width:44px;text-align:center;font-size:12px;color:var(--mut)}
.tabs{display:flex}.tabs button{border-radius:0}.tabs button:first-child{border-radius:6px 0 0 6px}.tabs button:last-child{border-radius:0 6px 6px 0;border-left:0}
#stage{flex:1;min-height:0;position:relative;overflow:hidden;background:var(--bg);cursor:grab;touch-action:none;user-select:none}
#stage.drag{cursor:grabbing}
#view{position:absolute;left:0;top:0;transform-origin:0 0;will-change:transform}
#view svg{display:block;max-width:none;background:transparent}
#view svg g.node,#view svg .actor,#view svg g.cluster{cursor:pointer}
#view svg .dim{opacity:.14;transition:opacity .12s}
#view svg .sequenceNumber{font-size:16px!important}
#view svg g.node.sel>*:not(text):not(g),#view svg rect.actor.sel{stroke:#111827!important;stroke-width:3px!important}
#view svg g.node:hover>*:not(text):not(g){stroke-width:2.5px}
#view .err{margin:24px;max-width:900px;color:#b91c1c;white-space:pre-wrap;font:13px/1.4 ui-monospace,Consolas,monospace}
#pane-table{position:absolute;inset:0;overflow:auto;padding:12px 18px;background:#fff;cursor:auto;user-select:text}
#pane-table table{border-collapse:collapse;width:100%;font-size:12.5px;margin:6px 0}
#pane-table th,#pane-table td{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}#pane-table th{background:#f3f4f6;position:sticky;top:0}
code{font:12px ui-monospace,Consolas,monospace;background:#f3f4f6;padding:0 3px;border-radius:3px}
#panel{position:absolute;top:0;right:0;bottom:0;width:min(380px,92vw);background:#fff;border-left:1px solid var(--line);box-shadow:-4px 0 12px rgba(0,0,0,.08);padding:12px 14px;overflow-y:auto;z-index:10;cursor:auto;user-select:text}
#panel h2{font-size:16px;margin:0 28px 4px 0;word-break:break-word}#panel h3{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:12px 0 4px}
#panel ul{margin:0;padding-left:16px}#panel li{margin:2px 0;font-size:12.5px;word-break:break-word}
#panel .x{position:absolute;top:8px;right:8px}
#panel .where{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
#panel a.nb{color:#1d4ed8;cursor:pointer;text-decoration:underline}
#results{position:absolute;inset:0;overflow:auto;background:#fff;padding:12px 18px;z-index:12;cursor:auto;user-select:text}
#results table{border-collapse:collapse;width:100%;font-size:12.5px}#results th,#results td{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
.type{display:inline-block;padding:0 6px;border-radius:9px;background:#e0e7ff;color:#1e3a8a;font-size:11px}
.small{color:var(--mut);font-size:12px}
#legend{position:absolute;left:10px;bottom:10px;z-index:5;background:rgba(255,255,255,.9);border:1px solid var(--line);border-radius:6px;padding:3px 6px;cursor:default}
#hint{position:absolute;right:10px;bottom:10px;z-index:5;font-size:12px;color:var(--mut);background:rgba(255,255,255,.9);border:1px solid var(--line);border-radius:6px;padding:3px 8px;cursor:default}
#app.tab-table .zoomctl,#app.tab-table #legend,#app.tab-table #hint{display:none}
#app.tab-table #panel{display:none}
[hidden]{display:none!important}
@media (max-width:1499px){#side{position:absolute;left:0;top:0;box-shadow:4px 0 16px rgba(0,0,0,.18)}}
@media (max-width:900px){#hint{display:none}#bar{flex-wrap:wrap}}
</style></head>
<body>
<div id="app">
<aside id="side" aria-label="Diagrams and search">
  <header><h1>Harbourline code map</h1><button id="btn-side-close" type="button" aria-label="Hide the diagram list" title="Hide the list">&laquo;</button></header>
  <div class="box"><label for="q" class="small">Search a function, tool, config key, prompt, check, metric or field</label>
  <input id="q" type="search" placeholder="get_card_info, daily_limit, min_score ..." autocomplete="off"></div>
  <div class="box legend" id="legend-side"></div>
  <nav id="nav" aria-label="Diagrams"></nav>
  <footer><a href="INDEX.md">INDEX.md</a> lists every behaviour, tool, prompt, config key, check and metric with file:line. <a href="code_index.json">code_index.json</a> has the full index.</footer>
</aside>
<section id="main" aria-label="Diagram">
  <header id="bar">
    <button id="btn-menu" type="button" aria-label="Show or hide the diagram list" title="Diagram list">&#9776;</button>
    <h2 id="title">Loading</h2>
    <div class="tabs" role="tablist" aria-label="View"><button id="tab-diagram" type="button" role="tab" aria-selected="true">Diagram</button><button id="tab-table" type="button" role="tab" aria-selected="false">Table</button></div>
    <div id="controls" class="zoomctl" role="toolbar" aria-label="Zoom and view">
      <button id="btn-fit" type="button" title="Fit to screen (0 or double-click)">Fit</button>
      <button id="btn-width" type="button" title="Fit to width">Width</button>
      <button id="btn-100" type="button" title="Actual size">100%</button>
      <button id="btn-out" type="button" title="Zoom out (-)" aria-label="Zoom out">&minus;</button>
      <span id="zoom-label" aria-live="polite">100%</span>
      <button id="btn-in" type="button" title="Zoom in (+)" aria-label="Zoom in">+</button>
      <button id="btn-full" type="button" title="Full screen (F)">Full screen</button>
      <button id="btn-tab" type="button" title="Open this diagram in a new tab">New tab</button>
      <button id="btn-svg" type="button" title="Download the diagram as an SVG file">SVG</button>
    </div>
  </header>
  <div id="stage" tabindex="0" aria-label="Diagram area. Wheel zooms, drag pans, double-click fits.">
    <div id="view"></div>
    <div id="pane-table" hidden></div>
    <aside id="panel" hidden aria-label="Node details"></aside>
    <div id="results" hidden aria-live="polite"></div>
    <div id="legend" class="legend"></div>
    <div id="hint">Wheel zoom &middot; drag pan &middot; double-click fit &middot; + - 0 F arrows Esc</div>
  </div>
</section>
</div>
<script src="vendor/mermaid.min.js"></script>
<script>
(function () {
'use strict';
const DATA = __DATA__;
const $ = id => document.getElementById(id);
const app = $('app'), stage = $('stage'), view = $('view'), panel = $('panel'), results = $('results'), tableEl = $('pane-table');
const byId = new Map(DATA.diagrams.map(d => [d.id, d]));
const svgCache = new Map();
const PAD = 16, MIN_S = 0.05, MAX_S = 8;
let cur = null, svg = null, nat = { w: 1, h: 1 }, st = { mode: 'fit', s: 1, x: 0, y: 0 }, tab = 'diagram';
let selected = null, hovered = null, idx = null, token = 0, sideOpen = false, sideTouched = false, hashTimer = 0;

// ---- legend
const legendHtml = '<span class="lg">green: code</span><span class="lb">blue: config</span><span class="lo">orange: prompt or model</span><span class="lk">grey: data store</span>';
$('legend').innerHTML = legendHtml; $('legend-side').innerHTML = legendHtml;

// ---- URL hash: diagram, zoom, tab, selected node
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { d: p.get('d'), z: p.get('z') || 'fit', x: parseFloat(p.get('x')), y: parseFloat(p.get('y')), t: p.get('t') || 'diagram', n: p.get('n'), side: p.get('side') };
}
function writeHash() {
  clearTimeout(hashTimer);
  hashTimer = setTimeout(() => {
    if (!cur) return;
    const p = new URLSearchParams();
    p.set('d', cur.id);
    p.set('z', st.mode === 'custom' ? st.s.toFixed(3) : st.mode);
    if (st.mode === 'custom') { p.set('x', Math.round(st.x)); p.set('y', Math.round(st.y)); }
    if (tab !== 'diagram') p.set('t', tab);
    if (selected) p.set('n', selected);
    if (sideTouched) p.set('side', sideOpen ? '1' : '0');
    history.replaceState(null, '', '#' + p.toString());
  }, 120);
}

// ---- sidebar
function setSide(open, touched) {
  sideOpen = open; if (touched) sideTouched = true;
  app.classList.toggle('open', open);
  $('btn-menu').setAttribute('aria-expanded', String(open));
  writeHash();
}
const wide = () => window.innerWidth >= 1500;
$('btn-menu').addEventListener('click', () => setSide(!sideOpen, true));
$('btn-side-close').addEventListener('click', () => setSide(false, true));
const nav = $('nav');
let lastFamily = null;
for (const d of DATA.diagrams) {
  if (d.part && d.family !== lastFamily) { const h = document.createElement('div'); h.className = 'fam'; h.textContent = d.family; nav.append(h); }
  lastFamily = d.part ? d.family : null;
  const a = document.createElement('a'); a.href = '#d=' + d.id; a.dataset.id = d.id;
  a.className = d.part ? 'part' : '';
  a.textContent = d.part ? `Part ${d.part.i} of ${d.part.n}: ${d.part.title}` : d.title;
  a.addEventListener('click', () => { if (!wide()) setSide(false, false); });
  nav.append(a);
}

// ---- zoom and pan
const size = () => ({ W: stage.clientWidth, H: stage.clientHeight });
function apply() {
  view.style.transform = `translate(${st.x}px,${st.y}px) scale(${st.s})`;
  $('zoom-label').textContent = Math.round(st.s * 100) + '%';
  writeHash();
}
function fit(mode) {
  const { W, H } = size();
  if (mode === 'width') { st.s = Math.min((W - 2 * PAD) / nat.w, 4); st.x = (W - nat.w * st.s) / 2; st.y = PAD; }
  else { st.s = Math.min((W - 2 * PAD) / nat.w, (H - 2 * PAD) / nat.h, 2); st.x = (W - nat.w * st.s) / 2; st.y = (H - nat.h * st.s) / 2; mode = 'fit'; }
  st.mode = mode; apply();
}
function zoomAt(px, py, f) {
  const s = Math.max(MIN_S, Math.min(MAX_S, st.s * f)), r = s / st.s;
  st.x = px - (px - st.x) * r; st.y = py - (py - st.y) * r; st.s = s; st.mode = 'custom'; apply();
}
function zoomCenter(f) { const { W, H } = size(); zoomAt(W / 2, H / 2, f); }
function actualSize() { const { W, H } = size(), cx = (W / 2 - st.x) / st.s, cy = (H / 2 - st.y) / st.s; st.s = 1; st.x = W / 2 - cx; st.y = H / 2 - cy; st.mode = 'custom'; apply(); }
function panBy(dx, dy) { st.x += dx; st.y += dy; st.mode = 'custom'; apply(); }
$('btn-fit').addEventListener('click', () => fit('fit'));
$('btn-width').addEventListener('click', () => fit('width'));
$('btn-100').addEventListener('click', actualSize);
$('btn-in').addEventListener('click', () => zoomCenter(1.25));
$('btn-out').addEventListener('click', () => zoomCenter(0.8));
stage.addEventListener('wheel', e => {
  if (tab !== 'diagram' || e.target.closest('#panel, #results')) return;
  e.preventDefault();
  const r = stage.getBoundingClientRect();
  zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)));
}, { passive: false });
let drag = null;
stage.addEventListener('pointerdown', e => {
  if (e.button !== 0 || tab !== 'diagram' || e.target.closest('#panel, #results, #legend, #hint')) return;
  drag = { x: e.clientX, y: e.clientY, sx: st.x, sy: st.y, moved: false, target: e.target };
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener('pointermove', e => {
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) > 4) { drag.moved = true; stage.classList.add('drag'); }
    if (drag.moved) { st.x = drag.sx + dx; st.y = drag.sy + dy; st.mode = 'custom'; apply(); }
  } else if (tab === 'diagram') {
    const id = nodeIdOf(e.target);
    if (id !== hovered) { hovered = id; paint(); }
  }
});
const endDrag = e => {
  if (!drag) return;
  const clicked = !drag.moved && e.type === 'pointerup', target = drag.target;
  drag = null; stage.classList.remove('drag');
  if (clicked) { const id = nodeIdOf(target); if (id) selectNode(id); else if (!target.closest('#panel')) closePanel(); }
};
stage.addEventListener('pointerup', endDrag);
stage.addEventListener('pointercancel', endDrag);
stage.addEventListener('pointerleave', () => { if (hovered) { hovered = null; paint(); } });
stage.addEventListener('dblclick', e => { if (tab === 'diagram' && !e.target.closest('#panel, #results')) fit('fit'); });
new ResizeObserver(() => { if (cur && tab === 'diagram' && st.mode !== 'custom') fit(st.mode); }).observe(stage);

// ---- full screen, new tab, download
const fullscreenSupported = !!document.documentElement.requestFullscreen;
function toggleFull() {
  if (!fullscreenSupported) return;
  if (document.fullscreenElement) document.exitFullscreen(); else $('main').requestFullscreen().catch(() => {});
}
document.addEventListener('fullscreenchange', () => {
  $('btn-full').setAttribute('aria-pressed', String(!!document.fullscreenElement));
  $('btn-full').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen';
});
$('btn-full').addEventListener('click', toggleFull);
$('btn-tab').addEventListener('click', () => { if (cur) window.open(location.href.split('#')[0] + '#d=' + encodeURIComponent(cur.id) + '&z=fit&side=0', '_blank', 'noopener'); });
$('btn-svg').addEventListener('click', () => {
  if (!svg || !cur) return;
  const copy = svg.cloneNode(true);
  copy.setAttribute('xmlns', 'http://www.w3.org/2000/svg'); copy.setAttribute('width', nat.w); copy.setAttribute('height', nat.h);
  copy.querySelectorAll('.dim').forEach(el => el.classList.remove('dim'));
  const blob = new Blob(['<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(copy)], { type: 'image/svg+xml' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = cur.id + '.svg'; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
});

// ---- keyboard
document.addEventListener('keydown', e => {
  if (e.target.matches('input, textarea')) { if (e.key === 'Escape') { e.target.value = ''; renderResults(''); e.target.blur(); } return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  if (k === '+' || k === '=') zoomCenter(1.25);
  else if (k === '-' || k === '_') zoomCenter(0.8);
  else if (k === '0') fit('fit');
  else if (k === 'f' || k === 'F') toggleFull();
  else if (k === 'ArrowLeft') panBy(e.shiftKey ? 300 : 80, 0);
  else if (k === 'ArrowRight') panBy(e.shiftKey ? -300 : -80, 0);
  else if (k === 'ArrowUp') panBy(0, e.shiftKey ? 300 : 80);
  else if (k === 'ArrowDown') panBy(0, e.shiftKey ? -300 : -80);
  else if (k === 'Escape') { if (!document.fullscreenElement) { if (!results.hidden) closeResults(); else if (!panel.hidden) closePanel(); else if (sideOpen && !wide()) setSide(false, false); } return; }
  else return;
  e.preventDefault();
});

// ---- tabs
function setTab(name) {
  tab = name;
  app.classList.toggle('tab-table', name === 'table');
  $('tab-diagram').setAttribute('aria-selected', String(name === 'diagram')); $('tab-table').setAttribute('aria-selected', String(name === 'table'));
  view.hidden = name !== 'diagram'; tableEl.hidden = name !== 'table';
  if (name === 'diagram' && cur && st.mode !== 'custom') fit(st.mode);
  writeHash();
}
$('tab-diagram').addEventListener('click', () => setTab('diagram'));
$('tab-table').addEventListener('click', () => setTab('table'));

// ---- node lookup, highlight, panel
function nodeIdOf(el) {
  if (!el || !el.closest || !idx) return null;
  const node = el.closest('g.node');
  if (node && idx.ids.has(node)) return idx.ids.get(node);
  const actor = el.closest('.actor, .actor-man, [name]');
  if (actor && idx.actors.has(actor)) return idx.actors.get(actor);
  return null;
}
function neighbours(id) {
  const keep = new Set([id]);
  for (const e of idx.edges) { if (e.a === id) keep.add(e.b); if (e.b === id) keep.add(e.a); }
  return keep;
}
function paint() {
  if (!idx) return;
  const focus = hovered || selected, keep = focus ? neighbours(focus) : null;
  for (const [id, els] of idx.nodes) for (const el of els) { el.classList.toggle('dim', !!keep && !keep.has(id)); el.classList.toggle('sel', id === selected); }
  for (const e of idx.edges) { const off = !!keep && !(e.a === focus || e.b === focus); for (const el of e.els) el.classList.toggle('dim', off); }
}
function link(text, id) { const a = document.createElement('a'); a.className = 'nb'; a.textContent = text; a.addEventListener('click', () => selectNode(id)); return a; }
function copyText(text, button) {
  const done = () => { const old = button.textContent; button.textContent = 'Copied'; setTimeout(() => { button.textContent = old; }, 1200); };
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text, done)); else fallbackCopy(text, done);
}
function fallbackCopy(text, done) { const t = document.createElement('textarea'); t.value = text; document.body.append(t); t.select(); try { document.execCommand('copy'); } catch (e) {} t.remove(); done(); }
function section(parent, title, items, fn) {
  if (!items || !items.length) return;
  const h = document.createElement('h3'); h.textContent = title; parent.append(h);
  const ul = document.createElement('ul');
  for (const item of items) { const li = document.createElement('li'); fn(li, item); ul.append(li); }
  parent.append(ul);
}
function editorHref(file, line) {
  if (!DATA.editor) return '';
  return DATA.editor.replace('{abs_path}', DATA.root + '/' + file).replace('{path}', file).replace('{line}', line);
}
function selectNode(id) {
  const info = cur.nodes[id];
  if (!info) return;
  selected = id; paint(); writeHash();
  panel.replaceChildren();
  const close = document.createElement('button'); close.className = 'x'; close.type = 'button'; close.textContent = '\u00d7'; close.setAttribute('aria-label', 'Close details'); close.addEventListener('click', closePanel);
  const h = document.createElement('h2'); h.textContent = info.name;
  const kind = document.createElement('div'); kind.className = 'small'; kind.textContent = { code: 'decided by code', config: 'decided by config', model: 'prompt or model', data: 'data store', stub: 'continues in another part' }[info.kind] || info.kind;
  const where = document.createElement('div'); where.className = 'where';
  const code = document.createElement('code'); code.textContent = `${info.file}:${info.line}`; where.append(code);
  const copy = document.createElement('button'); copy.type = 'button'; copy.id = 'btn-copy'; copy.textContent = 'Copy file:line'; copy.addEventListener('click', () => copyText(`${info.file}:${info.line}`, copy)); where.append(copy);
  const href = editorHref(info.file, info.line);
  if (href) { const a = document.createElement('a'); a.href = href; a.textContent = 'Open in editor'; a.className = 'nb'; where.append(a); }
  panel.append(close, h, kind, where);
  if (info.goto) { const b = document.createElement('button'); b.type = 'button'; b.textContent = 'Go to that part'; b.style.marginTop = '8px'; b.addEventListener('click', () => go(info.goto)); panel.append(b); }
  section(panel, 'Config key', info.cfg, (li, c) => { const k = document.createElement('code'); k.textContent = `${c.file}:${c.line} ${c.key}`; li.append(k); if (c.value) li.append(' = ' + c.value); });
  if (info.doc) { const hh = document.createElement('h3'); hh.textContent = 'What it does'; const p = document.createElement('p'); p.style.margin = '0'; p.textContent = info.doc; panel.append(hh, p); }
  section(panel, 'Called by', info.callers, (li, t) => { li.textContent = t; });
  section(panel, 'Calls', info.calls, (li, t) => { li.textContent = t; });
  const out = cur.edges.filter(e => e[0] === id), inn = cur.edges.filter(e => e[1] === id);
  section(panel, 'Arrows in this diagram', [...out.map(e => ['to', e[1], e[2]]), ...inn.map(e => ['from', e[0], e[2]])], (li, [dir, other, label]) => {
    li.append(dir === 'to' ? 'to ' : 'from ', link(cur.nodes[other] ? cur.nodes[other].name : other, other), label ? ` (${label})` : '');
  });
  panel.hidden = false;
}
function closePanel() { panel.hidden = true; selected = null; paint(); writeHash(); }

// ---- index of the rendered svg
function buildIndex(d) {
  const ids = new Map(), nodes = new Map(), edges = [], actors = new Map();
  const add = (id, el) => { ids.set(el, id); if (!nodes.has(id)) nodes.set(id, []); nodes.get(id).push(el); };
  if (d.kind === 'sequence') {
    // Participants are the actor boxes; a message belongs to the two participants whose lifelines its line touches.
    const centres = [];
    svg.querySelectorAll('rect.actor-top').forEach(rect => {
      const id = rect.getAttribute('name'); if (!id) return;
      const x = parseFloat(rect.getAttribute('x')) + parseFloat(rect.getAttribute('width')) / 2;
      centres.push({ id, x }); actors.set(rect, id);
      const texts = [...rect.parentNode.querySelectorAll('text')]; texts.forEach(text => actors.set(text, id));
      const group = rect.closest('g'); if (group) actors.set(group, id);
      nodes.set(id, [rect, ...texts]);
    });
    svg.querySelectorAll(`line.actor-line`).forEach(line => { const id = line.getAttribute('name'); if (id && nodes.has(id)) nodes.get(id).push(line); });
    const lines = [...svg.querySelectorAll('line.messageLine0, line.messageLine1, path.messageLine0, path.messageLine1')];
    const texts = [...svg.querySelectorAll('text.messageText')], numbers = [...svg.querySelectorAll('text.sequenceNumber')];
    lines.forEach((el, i) => {
      let xs;
      if (el.tagName === 'line') xs = [parseFloat(el.getAttribute('x1')), parseFloat(el.getAttribute('x2'))];
      else xs = (el.getAttribute('d').match(/-?\d+(\.\d+)?/g) || []).filter((_, k) => k % 2 === 0).map(Number);
      const near = x => { let best = null, gap = 1e9; for (const c of centres) { const g = Math.abs(c.x - x); if (g < gap) { gap = g; best = c.id; } } return gap < 30 ? best : null; };
      const a = near(xs[0]), b = near(xs[xs.length - 1]);
      if (a && b) edges.push({ a, b, els: [el, texts[i], numbers[i]].filter(Boolean) });
    });
  } else {
    svg.querySelectorAll('g.node').forEach(g => { const m = /^flowchart-(.+)-\d+$/.exec(g.id); if (m) add(m[1], g); });
    const labels = [...svg.querySelectorAll('g.edgeLabel')];
    // An edge path is called L_<from>_<to>_<n>; ids may hold underscores, so the pair is found among the known node ids.
    const known = Object.keys(d.nodes);
    svg.querySelectorAll('path.flowchart-link').forEach((p, i) => {
      const body = (/^L_(.+)_\d+$/.exec(p.id) || [])[1] || '';
      let a = null, b = null;
      for (const from of known) { if (body.startsWith(from + '_') && known.includes(body.slice(from.length + 1))) { a = from; b = body.slice(from.length + 1); break; } }
      edges.push({ a, b, els: [p, labels[i]].filter(Boolean) });
    });
  }
  idx = { ids, nodes, edges, actors };
}

// ---- show one diagram
function showError(d, err) {
  view.innerHTML = '';
  const pre = document.createElement('pre'); pre.className = 'err'; pre.textContent = 'Mermaid error in ' + d.id + ': ' + ((err && err.message) || err);
  view.append(pre); nat = { w: 600, h: 200 }; view.style.width = '600px'; view.style.height = '200px'; svg = null; idx = null;
  document.querySelectorAll('[id^="dmmd"]').forEach(el => el.remove());
  document.body.dataset.rendered = 'error'; document.body.dataset.diagram = d.id;
}
async function show(id, opts) {
  opts = opts || {};
  const d = byId.get(id) || DATA.diagrams[0], mine = ++token;
  cur = d; selected = null; hovered = null; idx = null;
  document.body.dataset.rendered = 'pending';
  $('title').textContent = d.part ? `${d.family} \u2014 part ${d.part.i} of ${d.part.n}: ${d.part.title}` : d.title; $('title').title = $('title').textContent;
  document.title = d.title + ' \u2014 code map';
  nav.querySelectorAll('a').forEach(a => { if (a.dataset.id === d.id) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  tableEl.innerHTML = '<p>' + d.intro.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c])) + '</p>' + d.table;
  panel.hidden = true;
  let text = svgCache.get(d.id);
  if (!text) {
    try { text = (await mermaid.render('mmd' + d.id.replace(/\W/g, '') + '_' + mine, d.mermaid)).svg; svgCache.set(d.id, text); }
    catch (err) { if (mine === token) showError(d, err); return; }
  }
  if (mine !== token) return;
  view.innerHTML = text; svg = view.querySelector('svg');
  const vb = svg.viewBox.baseVal;
  nat = { w: vb.width || svg.getBBox().width, h: vb.height || svg.getBBox().height };
  svg.setAttribute('width', nat.w); svg.setAttribute('height', nat.h); svg.style.maxWidth = 'none';
  view.style.width = nat.w + 'px'; view.style.height = nat.h + 'px';
  buildIndex(d);
  setTab(opts.t || 'diagram');
  if (opts.z && opts.z !== 'fit' && opts.z !== 'width' && !isNaN(parseFloat(opts.z)) && !isNaN(opts.x)) { st = { mode: 'custom', s: parseFloat(opts.z), x: opts.x, y: opts.y }; apply(); }
  else fit(opts.z === 'width' ? 'width' : 'fit');
  if (opts.n && d.nodes[opts.n]) selectNode(opts.n);
  document.body.dataset.rendered = 'done'; document.body.dataset.diagram = d.id;
}
function go(id) { location.hash = '#d=' + encodeURIComponent(id); }
function route() {
  const h = readHash();
  if (h.side === '1' || h.side === '0') { sideTouched = true; setSide(h.side === '1', true); }
  show(h.d || DATA.diagrams[0].id, { z: h.z, x: h.x, y: h.y, t: h.t, n: h.n });
}
window.addEventListener('hashchange', route);

// ---- search
function closeResults() { results.hidden = true; $('q').value = ''; }
const norm = s => String(s).toLowerCase().replace(/[\s\-.:\/]+/g, '_');
for (const item of DATA.search) { item.nn = norm(item.n); item.k = norm(item.n + ' ' + item.a); }
function find(query) {
  const q = norm(query.trim());
  if (!q) return [];
  const hits = [];
  for (const item of DATA.search) {
    const n = item.nn;
    const score = n === q ? 0 : n.endsWith('_' + q) ? 1 : n.startsWith(q) ? 2 : n.includes(q) ? 3 : item.k.includes(q) ? 4 : 9;
    if (score < 9) hits.push([score, item]);
  }
  hits.sort((a, b) => a[0] - b[0] || a[1].n.length - b[1].n.length);
  return hits.slice(0, 60).map(h => h[1]);
}
function cell(content, tag) { const td = document.createElement(tag || 'td'); if (content instanceof Node) td.append(content); else td.textContent = content; return td; }
function renderResults(query) {
  results.replaceChildren();
  if (!query.trim()) { results.hidden = true; return; }
  const rows = find(query);
  results.hidden = false;
  const h = document.createElement('h2'); h.textContent = rows.length ? `Search: ${rows.length}${rows.length === 60 ? '+' : ''} results for "${query}"` : `Nothing found for "${query}"`; h.style.fontSize = '16px'; results.append(h);
  if (!rows.length) return;
  const table = document.createElement('table'), head = table.createTHead().insertRow();
  for (const t of ['Type', 'Name', 'File:line', 'Called from, read by or used in', 'What', 'In diagrams']) head.append(cell(t, 'th'));
  const body = table.createTBody();
  for (const item of rows) {
    const tr = body.insertRow();
    const type = document.createElement('span'); type.className = 'type'; type.textContent = item.t; tr.append(cell(type));
    const name = document.createElement('code'); name.textContent = item.n; tr.append(cell(name));
    const where = document.createElement('code'); where.textContent = item.f ? `${item.f}:${item.l}` : ''; tr.append(cell(where));
    const calls = document.createElement('div');
    for (const c of item.c || []) { const line = document.createElement('div'); line.className = 'small'; line.textContent = c; calls.append(line); }
    if (!(item.c || []).length) { calls.className = 'small'; calls.textContent = '(no caller found: entry point, dynamic or unused)'; }
    tr.append(cell(calls)); tr.append(cell(item.d || ''));
    const dg = document.createElement('div');
    for (const [slug, node] of item.g || []) {
      const a = document.createElement('a'); a.className = 'nb'; a.style.display = 'block'; a.textContent = byId.get(slug).title.split('.')[0] + (byId.get(slug).part ? ' part ' + byId.get(slug).part.i : '');
      a.href = '#d=' + encodeURIComponent(slug) + '&n=' + encodeURIComponent(node); a.addEventListener('click', () => { results.hidden = true; }); dg.append(a);
    }
    tr.append(cell(dg));
  }
  results.append(table);
}
$('q').addEventListener('input', e => renderResults(e.target.value));

// ---- start
async function start() {
  mermaid.initialize({
    startOnLoad: false, securityLevel: 'loose', theme: 'neutral', fontSize: 16, maxTextSize: 2000000, maxEdges: 10000,
    themeVariables: { fontSize: '16px', fontFamily: 'system-ui, Segoe UI, Arial, sans-serif' },
    flowchart: { htmlLabels: false, useMaxWidth: false, curve: 'basis', nodeSpacing: 36, rankSpacing: 50, padding: 10 },
    sequence: { useMaxWidth: false, mirrorActors: false, wrap: false, actorFontSize: 16, noteFontSize: 16, messageFontSize: 16, width: 200, height: 60, boxMargin: 8, diagramMarginX: 24, diagramMarginY: 12, messageMargin: 36 },
  });
  setSide(readHash().side ? readHash().side === '1' : wide(), false);
  route();
}
window.__viewer = {
  diagrams: () => DATA.diagrams.map(d => d.id),
  state: () => ({ ...st, tab, nat, selected, id: cur && cur.id }),
  metrics() {
    let min = 1e9;
    if (svg) svg.querySelectorAll('text, tspan').forEach(el => { if (!el.textContent.trim()) return; const px = parseFloat(getComputedStyle(el).fontSize); if (px > 0 && px < min) min = px; });
    return { natW: nat.w, natH: nat.h, scale: st.s, minFont: min, effective: min * st.s, stage: size() };
  },
};
if (window.mermaid) start(); else { $('title').textContent = 'vendor/mermaid.min.js is missing. Save https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js as docs/diagrams/vendor/mermaid.min.js.'; document.body.dataset.rendered = 'error'; }
})();
</script>
</body></html>
"""


def render_html(cm: CodeMap, diagrams: list[Diagram], renderer: Renderer) -> str:
    """The viewer page: one self-contained file with the diagrams, the node details and the search index embedded."""
    data = json.dumps(viewer_data(cm, diagrams, renderer), separators=(',', ':'), default=list).replace('</', '<\\/')
    return HTML.replace('__DATA__', data)


def write_outputs(cm: CodeMap, diagrams: list[Diagram], renderer: Renderer) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob('[0-9][0-9]*.md'):
        old.unlink()
    written = []
    for d in diagrams:
        (OUT / f'{d.slug}.md').write_text(renderer.markdown(d), encoding='utf-8', newline='\n')
        written.append(f'{d.slug}.md')
    (OUT / 'code_index.json').write_text(json.dumps(export_index(cm), separators=(',', ':'), sort_keys=True, default=list), encoding='utf-8', newline='\n')
    (OUT / 'INDEX.md').write_text(index_markdown(cm), encoding='utf-8', newline='\n')
    (OUT / 'index.html').write_text(render_html(cm, diagrams, renderer), encoding='utf-8', newline='\n')
    return written


def resolve_all() -> list[tuple[str, str]]:
    """Every (diagram, anchor) that no longer resolves. The test calls this: an empty list means every box has a file and a line."""
    cm = CodeMap()
    renderer = Renderer(cm)
    for d in build_diagrams(cm):
        for anchor in d.anchors():
            if cm.resolve(anchor) is None:
                renderer.unresolved.append((d.slug, anchor))
        for item in d.items:
            if item[0] == 'edge' and (item[1] not in d.nodes or item[2] not in d.nodes):
                renderer.unresolved.append((d.slug, f'edge {item[1]} -> {item[2]}'))
    return sorted(set(renderer.unresolved))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true', help='only check that every diagram anchor resolves')
    args = parser.parse_args(argv)
    cm = CodeMap()
    renderer = Renderer(cm)
    diagrams = build_diagrams(cm)
    missing = resolve_all() if args.check else []
    if args.check:
        for slug, anchor in missing:
            print(f'UNRESOLVED {slug}: {anchor}')
        print('all anchors resolve' if not missing else f'{len(missing)} anchors do not resolve')
        return 1 if missing else 0
    written = write_outputs(cm, diagrams, renderer)
    declared = sum(1 for d in diagrams for item in d.items if item[0] == 'edge' and item[4] in {'call', 'import', 'prompt', 'http', 'data'} and renderer.verify(d.nodes[item[1]]['anchor'], d.nodes[item[2]]['anchor'], item[4])[1].startswith(('declared', 'no call found')))
    for slug, anchor in sorted(set(renderer.unresolved)):
        print(f'UNRESOLVED {slug}: {anchor}')
    print(f'wrote {len(written)} diagrams, INDEX.md, code_index.json, index.html to {OUT.relative_to(ROOT)}; '
          f'{len(cm.py.symbols)} symbols, {len(cm.py.calls)} call edges, {len(cm.config.keys)} config keys; {declared} call edges declared but not found in the call index')
    return 1 if renderer.unresolved else 0


if __name__ == '__main__':
    sys.exit(main())
