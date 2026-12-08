# SPDX-License-Identifier: Apache-2.0
"""Code tasks of the practice set (practice test). All content written for this repo.

Each task: the model gets a prompt (optionally with a given file `solution.py`) and must reply with the
complete file in one ```python block. The checker writes it as `solution.py` next to the task's pytest
file and runs pytest. `reference` is a known-good solution (used by the fake server self-test).
"""

import textwrap


def _d(s):
    return textwrap.dedent(s).lstrip("\n")


FILE_PROMPT = (
    "You are given the Python file `solution.py` below.\n\n```python\n{given}```\n\n{instruction}\n\n"
    "Reply with the complete new content of `solution.py` in exactly one ```python code block and nothing else."
)
SPEC_PROMPT = (
    "{instruction}\n\nPut everything in one module `solution.py`. Use only the Python standard library. "
    "Reply with the complete content of `solution.py` in exactly one ```python code block and nothing else."
)

TASKS = []


def task(tid, kind, instruction, tests, reference, given=None):
    prompt = (FILE_PROMPT.format(given=_d(given), instruction=_d(instruction).strip()) if given
              else SPEC_PROMPT.format(instruction=_d(instruction).strip()))
    TASKS.append({"id": tid, "category": "code", "kind": kind, "prompt": prompt,
                  "tests": _d(tests), "reference": _d(reference)})


# --- bugfix -------------------------------------------------------------------------------------------
task("code_bugfix_median", "bugfix",
     "`median` returns wrong results for lists with an even number of elements (it must return the mean of "
     "the two middle values) and it must not modify the caller's list. Fix the bugs; keep the signature.",
     given='''
def median(values):
    """Median of a non-empty list of numbers."""
    values.sort()
    mid = len(values) // 2
    return values[mid]
''',
     tests='''
import pytest
from solution import median

def test_odd():
    assert median([3, 1, 2]) == 2

def test_even():
    assert median([4, 1, 3, 2]) == 2.5

def test_no_mutation():
    xs = [5, 1, 4]
    median(xs)
    assert xs == [5, 1, 4]

def test_single_and_floats():
    assert median([7]) == 7
    assert median([1.5, 0.5]) == 1.0
''',
     reference='''
def median(values):
    """Median of a non-empty list of numbers."""
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
''')

task("code_bugfix_rle", "bugfix",
     "`rle_encode` loses the last run (e.g. 'aabccc' gives [('a', 2), ('b', 1)]). Fix it. "
     "An empty string must give an empty list. `rle_decode` must stay the inverse.",
     given='''
def rle_encode(s):
    """'aabccc' -> [('a', 2), ('b', 1), ('c', 3)]"""
    out = []
    if not s:
        return out
    cur, n = s[0], 1
    for ch in s[1:]:
        if ch == cur:
            n += 1
        else:
            out.append((cur, n))
            cur, n = ch, 1
    return out


def rle_decode(pairs):
    return "".join(ch * n for ch, n in pairs)
''',
     tests='''
from solution import rle_encode, rle_decode

def test_basic():
    assert rle_encode("aabccc") == [("a", 2), ("b", 1), ("c", 3)]

def test_empty_and_single():
    assert rle_encode("") == []
    assert rle_encode("x") == [("x", 1)]

def test_roundtrip():
    for s in ["", "a", "abab", "zzzzzzzzzzzzq", "mississippi"]:
        assert rle_decode(rle_encode(s)) == s
''',
     reference='''
def rle_encode(s):
    """'aabccc' -> [('a', 2), ('b', 1), ('c', 3)]"""
    out = []
    if not s:
        return out
    cur, n = s[0], 1
    for ch in s[1:]:
        if ch == cur:
            n += 1
        else:
            out.append((cur, n))
            cur, n = ch, 1
    out.append((cur, n))
    return out


def rle_decode(pairs):
    return "".join(ch * n for ch, n in pairs)
''')

task("code_bugfix_bsearch", "bugfix",
     "`find_index` should return the index of `target` in the sorted list `xs`, or -1 if it is absent. "
     "It misses elements at the end of the list and can loop forever. Fix it.",
     given='''
def find_index(xs, target):
    lo, hi = 0, len(xs) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid
        else:
            hi = mid - 1
    return -1
''',
     tests='''
from solution import find_index

def test_all_positions():
    xs = [1, 3, 5, 7, 9, 11]
    for i, v in enumerate(xs):
        assert find_index(xs, v) == i

def test_absent():
    xs = [1, 3, 5, 7]
    for v in [0, 2, 4, 8, 100]:
        assert find_index(xs, v) == -1
    assert find_index([], 3) == -1

def test_single():
    assert find_index([4], 4) == 0
    assert find_index([4], 5) == -1
''',
     reference='''
def find_index(xs, target):
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''')

task("code_bugfix_duration", "bugfix",
     "`parse_duration` must turn strings like '1h30m', '45s', '2h5s', '1H2M3S' (case-insensitive, units h/m/s, "
     "each at most once, in this order) into seconds and raise ValueError for anything else, including the "
     "empty string and numbers without a unit. Fix the function.",
     given='''
import re

def parse_duration(text):
    m = re.match(r"(\\d+h)?(\\d+m)?(\\d+s)?", text)
    total = 0
    for part, mult in ((m.group(1), 3600), (m.group(2), 60)):
        if part:
            total += int(part[:-1]) * mult
    return total
''',
     tests='''
import pytest
from solution import parse_duration

@pytest.mark.parametrize("s,v", [("1h30m", 5400), ("45s", 45), ("2h5s", 7205), ("1H2M3S", 3723), ("0m", 0)])
def test_ok(s, v):
    assert parse_duration(s) == v

@pytest.mark.parametrize("s", ["", "10", "5x", "1h1h", "3m2h", "h", "1h 2m"])
def test_bad(s):
    with pytest.raises(ValueError):
        parse_duration(s)
''',
     reference='''
import re

def parse_duration(text):
    m = re.fullmatch(r"(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", text.lower())
    if not m or not text or not any(m.groups()):
        raise ValueError(text)
    h, mi, s = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mi * 60 + s
''')

task("code_bugfix_dedupe", "bugfix",
     "`dedupe` must remove duplicates while keeping the order of first occurrence, and it must work for "
     "unhashable items such as lists too. Fix it.",
     given='''
def dedupe(items):
    return list(set(items))
''',
     tests='''
from solution import dedupe

def test_order():
    assert dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]

def test_strings():
    assert dedupe(list("banana")) == ["b", "a", "n"]

def test_unhashable():
    assert dedupe([[1], [2], [1], [3], [2]]) == [[1], [2], [3]]

def test_empty():
    assert dedupe([]) == []
''',
     reference='''
def dedupe(items):
    out, seen = [], set()
    for x in items:
        try:
            if x in seen:
                continue
            seen.add(x)
        except TypeError:
            if x in out:
                continue
        out.append(x)
    return out
''')

# --- function from spec --------------------------------------------------------------------------------
task("code_spec_roman", "spec",
     "Write `to_roman(n)` (1 <= n <= 3999, subtractive notation, e.g. 1994 -> 'MCMXCIV') and "
     "`from_roman(s)` (the inverse; raise ValueError for an empty string or characters other than IVXLCDM). "
     "`to_roman` raises ValueError outside 1..3999.",
     tests='''
import pytest
from solution import to_roman, from_roman

def test_known():
    for n, s in [(1, "I"), (4, "IV"), (9, "IX"), (14, "XIV"), (40, "XL"), (90, "XC"), (400, "CD"),
                 (1994, "MCMXCIV"), (2024, "MMXXIV"), (3999, "MMMCMXCIX")]:
        assert to_roman(n) == s
        assert from_roman(s) == n

def test_roundtrip():
    for n in range(1, 4000):
        assert from_roman(to_roman(n)) == n

def test_errors():
    for bad in [0, 4000, -1]:
        with pytest.raises(ValueError):
            to_roman(bad)
    for bad in ["", "ABC"]:
        with pytest.raises(ValueError):
            from_roman(bad)
''',
     reference='''
_V = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
      (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
_D = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}

def to_roman(n):
    if not 1 <= n <= 3999:
        raise ValueError(n)
    out = []
    for v, s in _V:
        while n >= v:
            out.append(s)
            n -= v
    return "".join(out)

def from_roman(s):
    if not s or any(c not in _D for c in s):
        raise ValueError(s)
    total = 0
    for i, c in enumerate(s):
        v = _D[c]
        if i + 1 < len(s) and _D[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total
''')

task("code_spec_intervals", "spec",
     "Write `merge_intervals(intervals)`: takes a list of (start, end) tuples with start <= end, in any order, "
     "and returns a new list of merged tuples sorted by start. Intervals that overlap or touch (end == next "
     "start) are merged. Do not modify the input.",
     tests='''
from solution import merge_intervals

def test_basic():
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]

def test_touching_unsorted():
    assert merge_intervals([(5, 7), (1, 5)]) == [(1, 7)]

def test_contained_and_empty():
    assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
    assert merge_intervals([]) == []

def test_no_mutation():
    xs = [(3, 4), (1, 2)]
    merge_intervals(xs)
    assert xs == [(3, 4), (1, 2)]
''',
     reference='''
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
''')

task("code_spec_lru", "spec",
     "Write a class `LRUCache(capacity)` with `get(key, default=None)` and `put(key, value)`. When a put of a "
     "new key exceeds the capacity, the least recently used key is evicted; both `get` (on a hit) and `put` "
     "count as a use. `len(cache)` gives the number of stored keys. capacity < 1 raises ValueError.",
     tests='''
import pytest
from solution import LRUCache

def test_eviction_order():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 1 and c.get("c") == 3
    assert len(c) == 2

def test_update_counts_as_use():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2); c.put("a", 10); c.put("c", 3)
    assert c.get("a") == 10 and c.get("b", "x") == "x"

def test_bad_capacity():
    with pytest.raises(ValueError):
        LRUCache(0)
''',
     reference='''
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError(capacity)
        self.capacity = capacity
        self._d = OrderedDict()

    def get(self, key, default=None):
        if key not in self._d:
            return default
        self._d.move_to_end(key)
        return self._d[key]

    def put(self, key, value):
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.capacity:
            self._d.popitem(last=False)

    def __len__(self):
        return len(self._d)
''')

task("code_spec_slugify", "spec",
     "Write `slugify(text)`: lower-case; German umlauts become ae/oe/ue and ß becomes ss; every run of "
     "characters that are not a-z or 0-9 becomes a single '-'; no leading or trailing '-'. "
     "Example: 'Größe & Maß: 10 Äpfel!' -> 'groesse-mass-10-aepfel'.",
     tests='''
from solution import slugify

def test_example():
    assert slugify("Größe & Maß: 10 Äpfel!") == "groesse-mass-10-aepfel"

def test_runs_and_edges():
    assert slugify("  Hello,   World  ") == "hello-world"
    assert slugify("--a--b--") == "a-b"
    assert slugify("") == ""
    assert slugify("Über_Öl") == "ueber-oel"
''',
     reference='''
import re

def slugify(text):
    t = text.lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        t = t.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")
''')

task("code_spec_topwords", "spec",
     "Write `top_words(text, k)`: split the text into words (runs of letters a-z, case-insensitive, compare "
     "lower-case), count them and return the k most frequent as a list of (word, count) tuples, sorted by "
     "count descending and, on equal counts, alphabetically ascending. Fewer than k distinct words: return all.",
     tests='''
from solution import top_words

def test_ties():
    assert top_words("b a c b a d", 3) == [("a", 2), ("b", 2), ("c", 1)]

def test_case_and_punct():
    assert top_words("The cat; the CAT. A dog!", 2) == [("cat", 2), ("the", 2)]

def test_small():
    assert top_words("one", 5) == [("one", 1)]
    assert top_words("", 2) == []
''',
     reference='''
import re
from collections import Counter

def top_words(text, k):
    c = Counter(re.findall(r"[a-z]+", text.lower()))
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
''')

# --- refactor without behaviour change ---------------------------------------------------------------
task("code_refactor_invoice", "refactor",
     "Refactor: the price computation of a line item is duplicated. Extract it into a module-level function "
     "`line_total(item)` and make both `invoice_total` and `most_expensive_line` call it. The behaviour of "
     "both functions must stay exactly the same.",
     given='''
def invoice_total(items):
    total = 0.0
    for it in items:
        price = it["qty"] * it["unit_price"]
        if it.get("discount_pct"):
            price = price * (100 - it["discount_pct"]) / 100
        total += round(price, 2)
    return round(total, 2)


def most_expensive_line(items):
    best, best_price = None, -1.0
    for it in items:
        price = it["qty"] * it["unit_price"]
        if it.get("discount_pct"):
            price = price * (100 - it["discount_pct"]) / 100
        price = round(price, 2)
        if price > best_price:
            best, best_price = it["sku"], price
    return best
''',
     tests='''
import solution
from solution import invoice_total, most_expensive_line

ITEMS = [
    {"sku": "A", "qty": 3, "unit_price": 9.99},
    {"sku": "B", "qty": 1, "unit_price": 30.0, "discount_pct": 10},
    {"sku": "C", "qty": 2, "unit_price": 13.5, "discount_pct": 0},
]

def test_behaviour():
    assert invoice_total(ITEMS) == 83.97
    assert most_expensive_line(ITEMS) == "A"
    assert invoice_total([]) == 0.0
    assert most_expensive_line([]) is None

def test_line_total():
    assert solution.line_total(ITEMS[1]) == 27.0

def test_helper_is_used(monkeypatch):
    calls = []
    orig = solution.line_total
    monkeypatch.setattr(solution, "line_total", lambda it: calls.append(it["sku"]) or orig(it))
    invoice_total(ITEMS)
    most_expensive_line(ITEMS)
    assert calls == ["A", "B", "C", "A", "B", "C"]
''',
     reference='''
def line_total(item):
    price = item["qty"] * item["unit_price"]
    if item.get("discount_pct"):
        price = price * (100 - item["discount_pct"]) / 100
    return round(price, 2)


def invoice_total(items):
    total = 0.0
    for it in items:
        total += line_total(it)
    return round(total, 2)


def most_expensive_line(items):
    best, best_price = None, -1.0
    for it in items:
        price = line_total(it)
        if price > best_price:
            best, best_price = it["sku"], price
    return best
''')

_GRADE_ORIG = '''
def grade(points, max_points, late=False):
    if max_points <= 0:
        raise ValueError("max_points")
    pct = points * 100 / max_points
    if late:
        pct = pct - 10
    if pct >= 90:
        return "A"
    else:
        if pct >= 80:
            return "B"
        else:
            if pct >= 65:
                return "C"
            else:
                if pct >= 50:
                    return "D"
                else:
                    return "F"
'''
task("code_refactor_grade", "refactor",
     "Refactor `grade` so that it has no nested if/else blocks (use a table of thresholds and a loop, or early "
     "returns). Its results for every input, including the ValueError, must stay exactly the same.",
     given=_GRADE_ORIG,
     tests='''
import ast, inspect
import pytest
import solution

ORIG = """''' + _d(_GRADE_ORIG) + '''"""
ns = {}
exec(ORIG, ns)

def test_same_results():
    for mp in [1, 7, 40, 100]:
        for p in range(0, mp + 1):
            for late in (False, True):
                assert solution.grade(p, mp, late) == ns["grade"](p, mp, late), (p, mp, late)

def test_error():
    with pytest.raises(ValueError):
        solution.grade(5, 0)

def test_not_nested():
    tree = ast.parse(inspect.getsource(solution.grade))
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for child in node.orelse:
                assert not isinstance(child, ast.If), "nested else-if remains"
''',
     reference='''
_THRESHOLDS = ((90, "A"), (80, "B"), (65, "C"), (50, "D"))


def grade(points, max_points, late=False):
    if max_points <= 0:
        raise ValueError("max_points")
    pct = points * 100 / max_points
    if late:
        pct = pct - 10
    for limit, letter in _THRESHOLDS:
        if pct >= limit:
            return letter
    return "F"
''')
