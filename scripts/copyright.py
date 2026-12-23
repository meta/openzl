#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.


import argparse
import os
import re
import sys
from typing import Optional, Tuple

COPYRIGHT = "Copyright (c) Meta Platforms, Inc. and affiliates."
NVIDIA_COPYRIGHT_PREFIX = "contrib/gpu/"
NVIDIA_COPYRIGHT_PATTERN = (
    r"Copyright \(c\) [0-9]{4}, NVIDIA CORPORATION & AFFILIATES\."
)

ROOT = os.path.join(os.path.dirname(__file__), "..")

SUFFIX_TO_COMMENT = {
    "CMakeLists.txt": "#",
    ".cmake": "#",
    ".cmake.in": "#",
    ".h.cmake": "//",
    ".cpp": "//",
    ".hpp": "//",
    ".c": "//",
    ".h": "//",
    ".cu": "//",
    ".cuh": "//",
    ".cjs": "//",
    ".py": "#",
    ".pyi": "#",
    ".sh": "#",
    ".js": "//",
    ".ts": "//",
    ".yml": "#",
    ".toml": "#",
    ".tsx": "//",
    ".css": ("/*", "*/"),
    ".html.jinja": ("{#-", "-#}"),
    ".html": ("<!--", "-->"),
    "Makefile": "#",
    ".make": "#",
    ".thrift": "//",
    ".bzl": "#",
    "PACKAGE": "#",
    ".bat": "::",
    ".ps1": "#",
    "Doxyfile": "#",
    "static_docs_build_script": "#",
    "BUCK": "#",
    ".proto": "//",
}

DIRS = [
    "benchmark",
    "cli",
    "contrib",
    "cpp",
    "custom_parsers",
    "custom_transforms",
    "deps",
    "doc",
    "examples",
    "include",
    "py",
    "scripts",
    "src",
    "tests",
    "tools",
    ".github",
]

FILES = [
    "BUCK",
    "CMakeLists.txt",
    "Makefile",
    "defs.bzl",
]

# Internal-only files are absent from the GitHub checkout.
OPTIONAL_FILES = ["PACKAGE"]

EXCLUDE_PREFIXES = {
    "src/openzl/fse/",
    "examples/compress_data/",
    "cli/tests/sample_files/",
    "deps/",
    "doc/mkdocs/mkdocstrings-zstd/",
}

EXCLUDE_SUFFIXES = [
    "PACKAGE",
    "CODING_STYLE",
    ".md",
    ".gitignore",
    ".pyc",
    ".json",
    ".csv",
    ".svg",
    ".png",
    ".jpg",
    ".ai",
    ".eps",
    ".txt",
    "pdqsort-inl.h",
    "/xxhash.h",
    ".zlc",
    ".bin",
    ".prettierignore",
    ".prettierrc",
    "yarn.lock",
]


def exclude_file(file: str) -> bool:
    file = os.path.relpath(file, ROOT)

    for prefix in EXCLUDE_PREFIXES:
        if file.startswith(prefix):
            return True

    for suffix in EXCLUDE_SUFFIXES:
        if file.endswith(suffix):
            return True

    return False


def get_comment_syntax(file: str) -> Optional[Tuple[str, str]]:
    best_suffix = ""
    for suffix in SUFFIX_TO_COMMENT.keys():
        if file.endswith(suffix) and len(suffix) > len(best_suffix):
            best_suffix = suffix
    if best_suffix != "":
        syntax = SUFFIX_TO_COMMENT[best_suffix]
        if isinstance(syntax, str):
            return (syntax, None)
        else:
            return syntax
    else:
        return None


def format_copyright_line(comment_begin: str, comment_end: Optional[str]) -> str:
    line = f"{comment_begin} {COPYRIGHT}"
    if comment_end is not None:
        line += f" {comment_end}"
    return f"{line}\n"


def is_accepted_gpu_copyright_line(
    file: str, line: str, comment_begin: str, comment_end: Optional[str]
) -> bool:
    relpath = os.path.relpath(file, ROOT).replace(os.sep, "/")
    if not relpath.startswith(NVIDIA_COPYRIGHT_PREFIX):
        return False
    suffix = f" {re.escape(comment_end)}" if comment_end is not None else ""
    pattern = f"{re.escape(comment_begin)} {NVIDIA_COPYRIGHT_PATTERN}{suffix}\n"
    return re.fullmatch(pattern, line) is not None


def handle_file(file: str, check: bool) -> bool:
    """
    Gives the file the copyright header. In check mode, the file is left as
    is. Returns False if the file's header was or would be changed.
    """
    with open(file, "rb") as f:
        src = f.read()

    try:
        src = src.decode()
    except UnicodeDecodeError:
        if not check:
            print(f"Skipping {file} due to UnicodeDecodeError")
        return True

    comment_syntax = get_comment_syntax(file)
    if comment_syntax is None:
        if not check:
            print(f"Skipping {file} due to unknown suffix")
        return True
    comment_begin, comment_end = comment_syntax
    original = src

    dst = ""

    # Skip shebang
    if src.startswith("#!"):
        newline = src.find("\n")
        dst = src[: newline + 1]
        src = src[newline + 1 :]

    newline = src.find("\n")
    maybe_copyright = src[: newline + 1]
    src = src[newline + 1 :]

    if is_accepted_gpu_copyright_line(
        file, maybe_copyright, comment_begin, comment_end
    ):
        return True

    has_copyright = (
        "Copyright" in maybe_copyright
        or "(c)" in maybe_copyright
        or "(C)" in maybe_copyright
        or "Meta" in maybe_copyright
        or "Facebook" in maybe_copyright
    )
    if has_copyright and not maybe_copyright.startswith(comment_begin):
        print(
            f"Skipping {file} due to incorrect comment character in copyright line: {maybe_copyright}"
        )
        return False

    dst += format_copyright_line(comment_begin, comment_end)
    if not has_copyright:
        dst += "\n"
        dst += maybe_copyright
    dst += src

    assert COPYRIGHT in dst

    if dst == original:
        return True

    if check:
        print(f"Missing or incorrect copyright header: {file}")
    else:
        with open(file, "w") as f:
            f.write(dst)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"Gives every OpenZL source file the header: {COPYRIGHT}"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report files without the header instead of fixing them, and exit 1 if there are any",
    )
    args = parser.parse_args()

    paths = [os.path.join(ROOT, file) for file in FILES]
    for file in OPTIONAL_FILES:
        path = os.path.join(ROOT, file)
        if os.path.exists(path):
            paths.append(path)

    for directory in DIRS:
        for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, directory)):
            for file in filenames:
                path = os.path.join(dirpath, file)
                if not exclude_file(path):
                    paths.append(path)

    ok = True
    for path in paths:
        ok = handle_file(path, args.check) and ok

    if args.check and not ok:
        print(
            "Run `python3 scripts/copyright.py` to fix the headers, and fix skipped files by hand."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
