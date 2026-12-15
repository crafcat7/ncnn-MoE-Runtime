#!/usr/bin/env python3
"""Check first-argument placement and clang-format without changing source files."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".comp"}

# Treat literals and comments as single tokens, including custom raw delimiters.
# This keeps embedded JSON/GLSL and commented-out examples out of the check.
LEXEMES = (
    r'(?P<raw>(?:u8|u|U|L)?R"(?P<delimiter>[^\s()\\]{0,16})\([\s\S]*?\)(?P=delimiter)")'
    r'|(?P<comment>//(?:\\\r?\n|[^\n])*|/\*[\s\S]*?\*/)'
    r'|(?P<literal>(?:u8|u|U|L)?(?:"(?:\\[\s\S]|[^"\\])*"|\'(?:\\[\s\S]|[^\'\\])*\'))'
    r'|(?P<number>(?:\d|\.\d)(?:[\w.]|\'\w|(?<=[eEpP])[+-])*)'
    r'|(?P<word>[A-Za-z_]\w*)'
    r'|(?P<splice>\\\r?\n)'
    r'|(?P<punctuation>[^\s])'
)
TOKENS = re.compile(r'(?P<directive>^[ \t]*\#(?:\\\r?\n|[^\n])*)|' + LEXEMES, re.MULTILINE)
MACRO_TOKENS = re.compile(LEXEMES, re.MULTILINE)


def source_tokens(text: str):
    for token in TOKENS.finditer(text):
        if token.lastgroup == "directive" and re.match(r"[ \t]*#[ \t]*define\b", token[0]):
            # Check macro bodies too; escaped newlines retain their physical lines.
            start = text.index("#", token.start(), token.end()) + 1
            yield from MACRO_TOKENS.finditer(text, start, token.end())
        else:
            yield token


def first_argument_breaks(text: str) -> list[tuple[int, int]]:
    errors = []
    opening = None
    for token in source_tokens(text):
        if token.lastgroup == "splice":
            continue
        if opening is not None and token.lastgroup not in {"comment", "directive"} and token[0] != ")":
            if "\n" in text[opening.end():token.start()]:
                offset = opening.start()
                line = text.count("\n", 0, offset) + 1
                column = offset - text.rfind("\n", 0, offset)
                errors.append((line, column))
        opening = token if token.lastgroup == "punctuation" and token[0] == "(" else None
    return errors


def source_files(root: Path) -> list[Path]:
    return sorted(path for directory in ("include", "src", "examples", "tests")
                  for path in (root / directory).rglob("*")
                  if path.is_file() and path.suffix in SOURCE_SUFFIXES)


def _is_function_local_type_header(tokens: list[tuple[str, str, int]]) -> int | None:
    """Return the keyword offset if tokens before '{' define a struct/class/union."""
    idx = 0
    # Skip leading template<...> or typedef qualifiers.
    if idx < len(tokens) and tokens[idx][1] == "template":
        idx += 1
        if idx < len(tokens) and tokens[idx][1] == "<":
            depth = 1
            idx += 1
            while idx < len(tokens) and depth > 0:
                if tokens[idx][1] == "<":
                    depth += 1
                elif tokens[idx][1] == ">":
                    depth -= 1
                idx += 1
    while idx < len(tokens) and tokens[idx][1] == "typedef":
        idx += 1

    if idx >= len(tokens):
        return None
    kind, word, offset = tokens[idx]
    if kind != "word" or word not in {"struct", "class", "union"}:
        return None

    # Ignore variable initializers, pointers/references, and functions returning struct/class.
    tail = tokens[idx + 1:]
    for t_kind, t_word, _ in tail:
        if t_word == "=":
            return None
        if t_kind == "punctuation" and t_word in {"*", "&", "()"}:
            # Allow alignas()/declspec()/attribute() immediately after the keyword, but not function params.
            pass

    header = []
    pos = 0
    while pos < len(tail):
        t_kind, t_word, _ = tail[pos]
        if t_word == ":":
            if pos + 1 < len(tail) and tail[pos + 1][1] == ":":
                header.append((t_kind, "::"))
                pos += 2
                continue
            break
        if t_word in {"=", "*", "&"}:
            return None
        if t_word in {"alignas", "__declspec", "__attribute__"} and pos + 1 < len(tail) and tail[pos + 1][1] == "()":
            pos += 2
            continue
        if t_word == "()":
            return None
        header.append((t_kind, t_word))
        pos += 1

    # Skip template specialization arguments <...> in header if present.
    words_no_tpl = []
    tpos = 0
    while tpos < len(header):
        if header[tpos][1] == "<":
            depth = 1
            tpos += 1
            while tpos < len(header) and depth > 0:
                if header[tpos][1] == "<":
                    depth += 1
                elif header[tpos][1] == ">":
                    depth -= 1
                tpos += 1
            continue
        words_no_tpl.append(header[tpos])
        tpos += 1

    if words_no_tpl and words_no_tpl[-1][1] == "final":
        words_no_tpl.pop()

    # Count distinct identifier runs separated by '::' (excluding uppercase export macros).
    name_runs = 0
    expect_cont = False
    for t_kind, t_word in words_no_tpl:
        if t_word == "::":
            expect_cont = True
            continue
        if t_kind == "word":
            if t_word.isupper() and "_" in t_word:
                continue
            if not expect_cont:
                name_runs += 1
            expect_cont = False
    if name_runs > 1:
        return None
    return offset


def _classify_scope(stmt_tokens: list[tuple[str, str, int]]) -> tuple[str, int | None]:
    if not stmt_tokens:
        return "block", None
    first_kind, first_word, _ = stmt_tokens[0]
    if first_word == "namespace":
        return "namespace", None
    if first_word == "extern" and len(stmt_tokens) >= 2 and stmt_tokens[1][0] == "literal":
        return "namespace", None
    for _, word, _ in stmt_tokens:
        if word == "enum":
            return "enum", None
        if word in {"namespace"}:
            return "namespace", None
        if word in {"=", "()"}:
            break
    type_offset = _is_function_local_type_header(stmt_tokens)
    if type_offset is not None:
        return "type", type_offset
    return "block", None


def function_local_types(text: str) -> list[tuple[int, int]]:
    errors = []
    scopes: list[str] = []
    stmt_tokens: list[tuple[str, str, int]] = []
    paren_depth = 0
    for token in TOKENS.finditer(text):
        kind = token.lastgroup
        if kind in {"comment", "directive", "splice"}:
            continue
        lexeme = token[0]
        if kind == "punctuation" and lexeme in {"(", "["}:
            if paren_depth == 0:
                stmt_tokens.append(("punctuation", "()", token.start()))
            paren_depth += 1
            continue
        if kind == "punctuation" and lexeme in {")", "]"}:
            if paren_depth > 0:
                paren_depth -= 1
            continue
        if paren_depth > 0:
            continue
        if kind == "punctuation" and lexeme == ";":
            stmt_tokens.clear()
            continue
        if kind == "punctuation" and lexeme == "{":
            scope_kind, type_offset = _classify_scope(stmt_tokens)
            if type_offset is not None and "block" in scopes:
                line = text.count("\n", 0, type_offset) + 1
                column = type_offset - text.rfind("\n", 0, type_offset)
                errors.append((line, column))
            scopes.append(scope_kind)
            stmt_tokens.clear()
            continue
        if kind == "punctuation" and lexeme == "}":
            if scopes:
                scopes.pop()
            stmt_tokens.clear()
            continue
        stmt_tokens.append((kind or "", lexeme, token.start()))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--clang-format", default="clang-format")
    args = parser.parse_args()
    root = args.source_dir.resolve()
    files = source_files(root)
    if not files:
        parser.error(f"no C/C++ or shader sources found in {root}")

    failed = False
    for path in files:
        text = path.read_text(encoding="utf-8")
        for line, column in first_argument_breaks(text):
            print(f"{path.relative_to(root)}:{line}:{column}: "
                  "keep the first argument on the opening-parenthesis line", file=sys.stderr)
            failed = True
        if path.suffix != ".comp":
            for line, column in function_local_types(text):
                print(f"{path.relative_to(root)}:{line}:{column}: "
                      "move struct/class definition out of function scope", file=sys.stderr)
                failed = True

    formatter = shutil.which(args.clang_format)
    if formatter is None:
        print(f"{args.clang_format} was not found; install clang-format 10 or newer", file=sys.stderr)
        return 1

    # clang-format owns continuation alignment; avoid duplicating its C++ parser.
    # Small batches keep the command below the Windows command-line limit.
    for start in range(0, len(files), 32):
        result = subprocess.run(
            [formatter, "--style=file", "--dry-run", "--Werror",
             *(str(path.relative_to(root)) for path in files[start:start + 32])],
            cwd=root,
            check=False,
        )
        failed |= result.returncode != 0

    if failed:
        return 1
    print(f"Format check passed: {len(files)} C/C++ and shader files; "
          "first arguments and continuation alignment are correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
