#!/usr/bin/env python3
"""No instruction in a `pure` asm! block.   scripts/pure_asm.py [DIR ..]   (default: src and lab)

The compiler may run a `pure` block where its result is not needed yet, so also in front of the
look at whether the CPU has the instruction: this encoder once died that way on every ARM CPU
without SVE. Which instructions all CPUs have is not for this script to know, so a `pure`
block may hold none: only comments, to hide a value from the compiler."""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|r(#*)".*?"\1|"(?:\\.|[^"\\])*"|' + r"'(?:\\.|[^'\\])'", re.S)


def split(src):
    """The code with comments blanked and strings as "", at the same offsets; and the strings."""
    strings, out, at = {}, [], 0
    for m in TOKEN.finditer(src):
        out.append(src[at:m.start()])
        t = m[0]
        if t[0] in '"r':
            strings[m.start()] = t.lstrip("r#").rstrip("#")[1:-1]
            out.append('"' + " " * (len(t) - 2) + '"')
        else:
            out.append("".join(c if c == "\n" else " " for c in t))
        at = m.end()
    return "".join(out) + src[at:], strings


def blocks(code):
    """(start, end) of every asm! in the code."""
    for m in re.finditer(r"\basm!\s*[(\[{]", code):
        yield m.start(), body(code, m.end())


def body(code, at):
    """The end of the bracket that is open before `at`."""
    depth = 1
    while depth:
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(code[at], 0)
        at += 1
    return at


OPERAND = re.compile(r"\s*(\$\(\s*)?(\w+\s*=\s*)?(in|out|inout|lateout|inlateout|const|sym|label|options|clobber_abi)\b\s*[({\s]")


def template(code, a, b):
    """The arguments of the block in front of its first operand: (start, end) of each."""
    at = start = code.index("!", a) + 1
    while code[at - 1] not in "([{":
        at = start = at + 1
    depth = 0
    for i in range(at, b):
        c = code[i]
        if c == "," and depth == 0 or i == b - 1:
            if OPERAND.match(code[start:i]):
                return
            if code[start:i].strip():
                yield start, i
            start = i + 1
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(c, 0)


def text(code, strings, a, b):
    """What the argument [a, b) puts into the block; None if this file does not say."""
    out = [s for at, s in strings.items() if a <= at < b]
    rest = re.sub(r'"[^"]*"', "", code[a:b])
    for name in set(re.findall(r"\b(\w+)!", rest)) - {"concat", "stringify"}:
        m = re.search(r"macro_rules!\s*" + name + r"\s*\{", code)
        if not m:
            return None
        out += [s for at, s in strings.items() if m.end() <= at < body(code, m.end())]
        rest = re.sub(r"\b" + name + r"!\s*\([^()]*\)", "", rest)
    return None if re.search(r"\$\w|\w", rest.replace("concat!", "")) else out


def check(path):
    """(asm! blocks, `pure` ones, what is wrong)"""
    src = open(path, encoding="utf-8").read()
    code, strings = split(src)
    all_, pure, bad = list(blocks(code)), 0, []
    seen = set()
    for a, b in all_:
        words = {a + m.start() for m in re.finditer(r"\bpure\b", code[a:b])}
        if not words:
            continue
        pure += 1
        seen |= words
        texts = [text(code, strings, *t) for t in template(code, a, b)]
        left = [s for t in texts if t for x in t for s in [re.sub(r"/\*.*?\*/", "", x, flags=re.S).strip()] if s]
        line = src.count("\n", 0, a) + 1
        if left:
            bad.append((line, "a `pure` block with " + "; ".join(left)))
        elif None in texts or not texts:
            bad.append((line, "a `pure` block whose text is not in sight: write it out"))
    for m in re.finditer(r"\boptions\s*\([^)]*?\bpure\b", code):
        if m.end() - len("pure") not in seen:
            bad.append((src.count("\n", 0, m.end()) + 1, "options(pure) outside an asm!: cannot tell what for"))
    return len(all_), pure, bad


def main():
    dirs = sys.argv[1:] or [os.path.join(ROOT, d) for d in ("src", "lab")]
    n = p = 0
    wrong = []
    for d in dirs:
        for at, sub, files in os.walk(d):
            sub[:] = [s for s in sub if s != "target"]
            for f in sorted(files):
                if f.endswith(".rs"):
                    path = os.path.join(at, f)
                    a, b, bad = check(path)
                    n, p = n + a, p + b
                    wrong += [f"{os.path.relpath(path, ROOT)}:{l}: {w}" for l, w in bad]
    for w in wrong:
        print(w)
    ok = not wrong and n > 0
    print(json.dumps({"gate": "pure_asm", "pass": ok, "asm_blocks": n, "pure": p, "wrong": len(wrong)}))
    sys.exit(not ok)


if __name__ == "__main__":
    main()
