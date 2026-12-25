"""Raw-byte tokenization and directory preservation."""
from hashlib import sha256
from pathlib import Path, PurePosixPath

CHUNK = 1024 * 1024


def sorted_paths(root):
    if root.is_symlink():
        raise ValueError(f"Symbolic links are unsupported: {root}")
    if root.is_file():
        return root.parent, [], [root.name]
    if not root.is_dir():
        raise ValueError(f"Input does not exist: {root}")
    dirs, files = [], []
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        validate_path(name)
        if path.is_symlink():
            raise ValueError(f"Symbolic links are unsupported: {path}")
        if path.is_dir():
            dirs.append(name)
        elif path.is_file():
            files.append(name)
        else:
            raise ValueError(f"Unsupported file type: {path}")
    return root, sorted(dirs), sorted(files)


def validate_path(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or path.as_posix() != name or "\0" in name or "\\" in name):
        raise ValueError(f"Invalid archive path: {name!r}")


def tokenize(root):
    root, dirs, names = sorted_paths(root)
    files = []
    data = bytearray()
    for name in names:
        validate_path(name)
        with (root / name).open("rb") as source:
            digest = sha256()
            offset = len(data)
            while chunk := source.read(CHUNK):
                digest.update(chunk)
                data.extend(chunk)
        files.append(dict(path=name, offset=offset, length=len(data) - offset,
                          sha256=digest.hexdigest()))
    return dict(dirs=dirs, files=files, bytes=len(data), sha256=sha256(data).hexdigest()), data


def compare(source, restored):
    root, dirs, names = sorted_paths(source)
    if not restored.is_dir():
        raise ValueError("Restore root must be a directory")
    _, actual_dirs, actual_names = sorted_paths(restored)
    if (dirs, names) != (actual_dirs, actual_names):
        raise ValueError("Restored paths differ from source")
    digest = sha256()
    size = 0
    for name in names:
        with (root / name).open("rb") as left, (restored / name).open("rb") as right:
            while True:
                chunk = left.read(CHUNK)
                if chunk != right.read(CHUNK):
                    raise ValueError(f"Byte comparison failed at {name}: {left.tell() - len(chunk)}")
                if not chunk:
                    break
                digest.update(chunk)
                size += len(chunk)
    return dict(verified=True, bytes=size, files=len(names), sha256=digest.hexdigest())
