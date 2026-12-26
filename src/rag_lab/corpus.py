"""Build the corpus: docstrings from Python's own standard library.

Each public module, function, class and method with a useful docstring becomes one document whose
id is its dotted name, for example `pathlib.Path.mkdir`.
"""

import importlib
import inspect
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MODULES = """
builtins argparse asyncio base64 bisect calendar collections concurrent.futures configparser
contextlib copy csv dataclasses datetime decimal difflib enum fractions functools getpass glob gzip
hashlib heapq hmac html inspect itertools json logging math operator os os.path pathlib pickle
pprint queue random re secrets shlex shutil signal socket sqlite3 statistics string struct
subprocess tempfile textwrap threading time traceback types typing unittest.mock urllib.parse
urllib.request uuid warnings weakref zipfile
""".split()
MIN_DOC_CHARS = 40


@dataclass(frozen=True)
class Document:
    id: str
    kind: str  # 'module', 'class' or 'function'
    text: str


def _signature(obj) -> str:
    try:
        # Memory addresses in default values would make the corpus differ on every build.
        return re.sub(r" at 0x[0-9a-f]+", "", str(inspect.signature(obj)))
    except (ValueError, TypeError):
        return ""


def _public_names(module) -> list[str]:
    return sorted(getattr(module, "__all__", None) or [n for n in vars(module) if n[0] != "_"])


def build_corpus() -> list[Document]:
    documents: dict[str, Document] = {}
    seen_text: set[str] = set()

    def add(doc_id: str, kind: str, obj) -> None:
        body = inspect.getdoc(obj) or ""
        if len(body) < MIN_DOC_CHARS or body in seen_text or doc_id in documents:
            return
        seen_text.add(body)
        documents[doc_id] = Document(doc_id, kind, f"{doc_id}{_signature(obj)}\n{body}")

    for module_name in MODULES:
        module = importlib.import_module(module_name)
        prefix = "" if module_name == "builtins" else f"{module_name}."
        add(module_name, "module", module)
        for name in _public_names(module):
            obj = getattr(module, name, None)
            if prefix and getattr(obj, "__module__", None) == "builtins" and inspect.isclass(obj):
                continue  # an alias such as typing.Text, already indexed as `str`
            if inspect.isclass(obj):
                add(f"{prefix}{name}", "class", obj)
                for method, value in sorted(vars(obj).items()):
                    if method[0] != "_" and (callable(value) or isinstance(value, classmethod)):
                        add(f"{prefix}{name}.{method}", "function", getattr(obj, method))
            elif inspect.isroutine(obj):
                add(f"{prefix}{name}", "function", obj)
    return list(documents.values())


def save_corpus(documents: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(d)) + "\n" for d in documents))


def load_corpus(path: Path) -> list[Document]:
    return [Document(**json.loads(line)) for line in path.read_text().splitlines()]
