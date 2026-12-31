"""Small differential test program copied to each development exercise."""
from random import Random
import sys

import candidate
import reference
from settings import PROJECT, CASE, SEED


def vectors():
    words = ["map", "Elm", " elm ", "  ", "ß", "ss", "QUAY", "quay", "Abc", "cab",
             "", "field", "fieldwork", "hills", "sea", "bookend", " a", "é", "MOSS",
             "bay", "fall", "fog", "pine", "a,b", 'a"b', "lake\tview", "sky\nline"]
    for batch, kind in enumerate(["typical", "short", "seams", "plateau", "reversed",
                                  "sparse", "alternating", "mixed", "cluster", "repeat"]):
        rng = Random(SEED * 127 + batch)
        for index in range(16):
            k = 1 + (index * 3 + batch) % 7
            n = 1 + index % 4 if kind == "short" else rng.randint(4, 14)
            if PROJECT == "wordwheel":
                n = min(n, 9)
                x = rng.choices(words, k=n)
                lo, hi, zero = "ß", "ss", ""
                edge = ["a", "ab", "ac", "a", "ab", "ad", "a"]
            else:
                lo, hi = {"wavekit": (-14, 14), "tileworks": (0, 18),
                          "meadow": (-490, 490)}[PROJECT]
                x = [rng.randint(lo, hi) for _ in range(n)]
                zero = 0
                edge = [0, k, k, k-1, k+1, 0, 1, 2, k*2]
            if kind == "seams":
                x = (edge * 3)[index % 5:][:n]
            elif kind == "plateau":
                x[1:-1] = [x[1]] * (n-2)
            elif kind == "reversed":
                x = sorted(x, reverse=True)
            elif kind == "sparse":
                x = [v if i % 4 == 1 else zero for i,v in enumerate(x)]
            elif kind == "alternating":
                x = [hi if i % 2 else lo for i in range(n)]
                x[index % n] = x[0] if index % 2 else zero
            elif kind == "mixed":
                x[:3] = [zero, hi, lo]
            elif kind == "cluster":
                x = sorted(x[:n//2]) + sorted(x[n//2:])
            elif kind == "repeat":
                x = (x[:2] + [x[0]]) * (1 + index % 4)
            if CASE in ("capacity", "sprouts"):
                x = list(map(abs, x))
            yield kind, index, x, k


def evaluate():
    for name, index, x, k in vectors():
        desired = reference.transform(x.copy(), k)
        actual = candidate.transform(x.copy(), k)
        yield name, index, x, k, desired, actual


def listings(phase):
    out = []
    count = {}
    for name, index, x, k, desired, actual in evaluate():
        passed = desired == actual
        count.setdefault(name, [0, 0])[int(passed)] += 1
        if phase == "diagnose" and not passed:
            out.append(f"{name} sample {index:02d}  x={x!r} k={k}\n"
                       f"  expected {desired!r}\n  observed {actual!r}\n")
        if phase == "test":
            badge = "ok" if passed else "failed"
            if SEED % 3 == 0:
                out.append(f"{badge} {name}/{index:02d} | width={k} data={x!r} | result={actual!r}\n")
            elif SEED % 3 == 1:
                out.append(f"{name}.{index:02d}  {CASE}({x!r}, {k}) -> {actual!r}  [{badge}]\n")
            else:
                out.append(f"{badge}  {name} case {index:02d}  k={k}\n   source {x!r}\n   calculated {actual!r}\n")
    failed = sum(a for a,b in count.values())
    passed = sum(b for a,b in count.values())
    overview = f"{PROJECT}/{CASE}  {passed} passed, {failed} failed\n"
    overview += "".join(f"{n:14s} {b:2d} ok   {a:2d} failed\n" for n,(a,b) in count.items())
    if phase == "summary":
        return [overview], failed
    # A diagnosis shows a bounded sample of failures, one per input family.
    if phase == "diagnose":
        groups = {}
        for line in out:
            groups.setdefault(line.split()[0], line)
        out = list(groups.values())
    pages = []
    buf = ""
    for line in out:
        if len(buf) + len(line) > 2400:
            pages.append(buf)
            buf = ""
        buf += line
    if buf:
        pages.append(buf)
    return pages, failed


if __name__ == "__main__":
    phase = sys.argv[1]
    pages, failed = listings(phase)
    if phase == "check":
        if failed:
            raise SystemExit(1)
        print(f"{PROJECT}/{CASE}: all 160 cases match the independent implementation.")
    else:
        page = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        print(f"{PROJECT}/{CASE} {phase} | page {page} of {len(pages)}")
        print(pages[page-1], end="")
