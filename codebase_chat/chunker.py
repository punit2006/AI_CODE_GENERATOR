"""Safe zip ingestion and Python AST chunking by function and class."""

from __future__ import annotations

import ast
import io
import posixpath
import zipfile
from pathlib import PurePosixPath

from pydantic import BaseModel, Field

import config

_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "__MACOSX",
    "node_modules",
    ".pytest_cache",
}

_SECRET_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".crt", ".der"}
_SECRET_NAME_FRAGMENTS = ("secret", "credential", "id_rsa", "id_ed25519")
_MAX_CHUNK_CHARS = 4000


class CodeChunk(BaseModel):
    """A single indexed unit of code or documentation from an uploaded zip."""

    file_path: str
    symbol_name: str
    chunk_type: str  # "function" | "class" | "module" | "text"
    start_line: int
    end_line: int
    content: str


class ZipLoadResult(BaseModel):
    """Result of validating and chunking an uploaded zip archive."""

    chunks: list[CodeChunk] = Field(default_factory=list)
    indexed_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)


def is_secret_or_ignored_path(rel_path: str) -> bool:
    """Return True if a zip member path is unsafe, ignored, or likely a secret."""
    normalized = rel_path.replace("\\", "/").strip("/")
    if not normalized or normalized.startswith("/"):
        return True

    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        return True

    if any(part in _IGNORED_DIRS for part in parts):
        return True

    filename = parts[-1].lower()
    if filename.startswith(".env") and filename != ".env.example":
        return True
    if filename in ("secrets.toml", ".htpasswd", ".npmrc", ".pypirc"):
        return True
    if any(filename.endswith(ext) for ext in _SECRET_EXTENSIONS):
        return True
    if any(frag in filename for frag in _SECRET_NAME_FRAGMENTS):
        return True

    return False


def chunk_python_source(file_path: str, source: str) -> list[CodeChunk]:
    """Chunk a Python file by top-level functions and classes using AST."""
    lines = source.splitlines()
    if not lines:
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [
            CodeChunk(
                file_path=file_path,
                symbol_name="<module>",
                chunk_type="module",
                start_line=1,
                end_line=len(lines),
                content=source[:_MAX_CHUNK_CHARS],
            )
        ]

    chunks: list[CodeChunk] = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", start) or start
            for ln in range(start, end + 1):
                covered_lines.add(ln)
            snippet = "\n".join(lines[start - 1 : end])[:_MAX_CHUNK_CHARS]
            ctype = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    symbol_name=node.name,
                    chunk_type=ctype,
                    start_line=start,
                    end_line=end,
                    content=snippet,
                )
            )

    # Capture remaining module-level statements if meaningful
    leftover = [
        lines[i - 1]
        for i in range(1, len(lines) + 1)
        if i not in covered_lines and lines[i - 1].strip()
    ]
    if leftover or not chunks:
        module_text = "\n".join(leftover) if leftover else source
        chunks.append(
            CodeChunk(
                file_path=file_path,
                symbol_name="<module>",
                chunk_type="module",
                start_line=1,
                end_line=len(lines),
                content=module_text[:_MAX_CHUNK_CHARS],
            )
        )

    return chunks


def _chunk_text_file(file_path: str, text: str) -> list[CodeChunk]:
    lines = text.splitlines()
    if not lines:
        return []
    return [
        CodeChunk(
            file_path=file_path,
            symbol_name=posixpath.basename(file_path),
            chunk_type="text",
            start_line=1,
            end_line=len(lines),
            content=text[:_MAX_CHUNK_CHARS],
        )
    ]


def load_chunks_from_zip(
    zip_bytes: bytes,
    max_zip_bytes: int = config.MAX_ZIP_BYTES,
    max_uncompressed_bytes: int = config.MAX_UNCOMPRESSED_BYTES,
    max_files: int = config.MAX_ZIP_FILES,
    allowed_extensions: tuple[str, ...] = config.ALLOWED_CODE_EXTENSIONS,
) -> ZipLoadResult:
    """Validate and chunk an uploaded zip archive into CodeChunks."""
    if len(zip_bytes) > max_zip_bytes:
        raise ValueError(
            f"Zip file exceeds {max_zip_bytes // (1024 * 1024)} MB limit."
        )

    chunks: list[CodeChunk] = []
    indexed_files: list[str] = []
    skipped_files: list[str] = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(infos) > max_files:
            raise ValueError(f"Zip contains too many files ({len(infos)} > {max_files}).")

        total_uncompressed = sum(info.file_size for info in infos)
        if total_uncompressed > max_uncompressed_bytes:
            raise ValueError(
                f"Uncompressed size exceeds {max_uncompressed_bytes // (1024 * 1024)} MB limit."
            )

        for info in infos:
            rel_path = info.filename.replace("\\", "/")
            if is_secret_or_ignored_path(rel_path):
                skipped_files.append(rel_path)
                continue

            ext = PurePosixPath(rel_path).suffix.lower()
            if ext not in allowed_extensions:
                skipped_files.append(rel_path)
                continue

            raw_bytes = zf.read(info.filename)
            text = raw_bytes.decode("utf-8", errors="replace")

            if ext == ".py":
                file_chunks = chunk_python_source(rel_path, text)
            else:
                file_chunks = _chunk_text_file(rel_path, text)

            if file_chunks:
                chunks.extend(file_chunks)
                indexed_files.append(rel_path)

    return ZipLoadResult(
        chunks=chunks,
        indexed_files=indexed_files,
        skipped_files=skipped_files,
    )
