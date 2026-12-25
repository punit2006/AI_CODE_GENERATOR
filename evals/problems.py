"""Benchmark suite of 22 Python coding problems with hidden test suites,
reference solutions, and deliberately wrong solutions.
"""

from __future__ import annotations

from pydantic import BaseModel


class EvalProblem(BaseModel):
    """A single coding benchmark task with hidden verification tests."""

    id: str
    title: str
    prompt: str
    hidden_tests: str
    reference_solution: str = ""
    wrong_solution: str = ""


EVAL_PROBLEMS: list[EvalProblem] = [
    EvalProblem(
        id="two_sum",
        title="Two Sum Indices",
        prompt="Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int] | None` that returns the 0-based indices `(i, j)` with `i < j` of two numbers adding up to `target`, or `None` if no pair exists.",
        hidden_tests=(
            "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\n"
            "assert two_sum([3, 2, 4], 6) == (1, 2)\n"
            "assert two_sum([3, 3], 6) == (0, 1)\n"
            "assert two_sum([1, 2, 3], 10) is None\n"
            "assert two_sum([], 0) is None\n"
        ),
        reference_solution=(
            "def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n"
            "    seen: dict[int, int] = {}\n"
            "    for i, n in enumerate(nums):\n"
            "        need = target - n\n"
            "        if need in seen:\n"
            "            return (seen[need], i)\n"
            "        seen[n] = i\n"
            "    return None\n"
        ),
        wrong_solution="def two_sum(nums, target):\n    return (0, 1)\n",
    ),
    EvalProblem(
        id="valid_parentheses",
        title="Valid Parentheses",
        prompt="Write a Python function `is_valid_parens(s: str) -> bool` that checks if a string containing `()[]{}` has properly matched and nested brackets.",
        hidden_tests=(
            "assert is_valid_parens('()[]{}') is True\n"
            "assert is_valid_parens('([{}])') is True\n"
            "assert is_valid_parens('(]') is False\n"
            "assert is_valid_parens('([)]') is False\n"
            "assert is_valid_parens('') is True\n"
            "assert is_valid_parens('((') is False\n"
        ),
        reference_solution=(
            "def is_valid_parens(s: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack: list[str] = []\n"
            "    for ch in s:\n"
            "        if ch in pairs.values():\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack.pop() != pairs[ch]:\n"
            "                return False\n"
            "    return not stack\n"
        ),
        wrong_solution="def is_valid_parens(s: str) -> bool:\n    return len(s) % 2 == 0\n",
    ),
    EvalProblem(
        id="merge_intervals",
        title="Merge Overlapping Intervals",
        prompt="Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping `[start, end]` intervals and returns them sorted by start.",
        hidden_tests=(
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "assert merge_intervals([[5, 7], [1, 3]]) == [[1, 3], [5, 7]]\n"
            "assert merge_intervals([]) == []\n"
        ),
        reference_solution=(
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda x: x[0])\n"
            "    merged = [list(ordered[0])]\n"
            "    for s, e in ordered[1:]:\n"
            "        if s <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "        else:\n"
            "            merged.append([s, e])\n"
            "    return merged\n"
        ),
        wrong_solution="def merge_intervals(intervals):\n    return intervals\n",
    ),
    EvalProblem(
        id="lru_cache",
        title="LRU Cache",
        prompt="Write a Python class `LRUCache` initialized with `LRUCache(capacity: int)` supporting `get(key: int) -> int` (returning `-1` if missing) and `put(key: int, value: int) -> None` with O(1) eviction.",
        hidden_tests=(
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1\n"
            "assert c.get(3) == 3\n"
            "assert c.get(4) == 4\n"
        ),
        reference_solution=(
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        self.cap = capacity\n"
            "        self.cache: OrderedDict[int, int] = OrderedDict()\n\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self.cache:\n"
            "            return -1\n"
            "        self.cache.move_to_end(key)\n"
            "        return self.cache[key]\n\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n"
            "        if len(self.cache) > self.cap:\n"
            "            self.cache.popitem(last=False)\n"
        ),
        wrong_solution=(
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n        self.d = {}\n"
            "    def get(self, key: int) -> int:\n        return self.d.get(key, -1)\n"
            "    def put(self, key: int, value: int) -> None:\n        self.d[key] = value\n"
        ),
    ),
    EvalProblem(
        id="binary_search",
        title="Binary Search",
        prompt="Write a Python function `binary_search(nums: list[int], target: int) -> int` that returns the index of `target` in a sorted list `nums`, or `-1` if not found.",
        hidden_tests=(
            "assert binary_search([-1, 0, 3, 5, 9, 12], 9) == 4\n"
            "assert binary_search([-1, 0, 3, 5, 9, 12], 2) == -1\n"
            "assert binary_search([], 1) == -1\n"
            "assert binary_search([5], 5) == 0\n"
        ),
        reference_solution=(
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
        wrong_solution="def binary_search(nums, target):\n    return 0\n",
    ),
    EvalProblem(
        id="longest_unique_substring",
        title="Longest Substring Without Repeating Characters",
        prompt="Write a Python function `length_of_longest_substring(s: str) -> int` returning the length of the longest substring without repeating characters.",
        hidden_tests=(
            "assert length_of_longest_substring('abcabcbb') == 3\n"
            "assert length_of_longest_substring('bbbbb') == 1\n"
            "assert length_of_longest_substring('pwwkew') == 3\n"
            "assert length_of_longest_substring('') == 0\n"
        ),
        reference_solution=(
            "def length_of_longest_substring(s: str) -> int:\n"
            "    last: dict[str, int] = {}\n"
            "    start = best = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        if ch in last and last[ch] >= start:\n"
            "            start = last[ch] + 1\n"
            "        last[ch] = i\n"
            "        best = max(best, i - start + 1)\n"
            "    return best\n"
        ),
        wrong_solution="def length_of_longest_substring(s: str) -> int:\n    return len(s)\n",
    ),
    EvalProblem(
        id="group_anagrams",
        title="Group Anagrams",
        prompt="Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` that groups anagrams together. Each group and the outer list may be in any order.",
        hidden_tests=(
            "res = group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat'])\n"
            "normalized = sorted(sorted(g) for g in res)\n"
            "assert normalized == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\n"
            "assert group_anagrams([]) == []\n"
        ),
        reference_solution=(
            "from collections import defaultdict\n\n"
            "def group_anagrams(words: list[str]) -> list[list[str]]:\n"
            "    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)\n"
            "    for w in words:\n"
            "        groups[tuple(sorted(w))].append(w)\n"
            "    return list(groups.values())\n"
        ),
        wrong_solution="def group_anagrams(words):\n    return [words] if words else []\n",
    ),
    EvalProblem(
        id="top_k_frequent",
        title="Top K Frequent Elements",
        prompt="Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the `k` most frequent elements.",
        hidden_tests=(
            "assert set(top_k_frequent([1, 1, 1, 2, 2, 3], 2)) == {1, 2}\n"
            "assert top_k_frequent([1], 1) == [1]\n"
            "assert set(top_k_frequent([4, 4, 4, 5, 5, 6], 1)) == {4}\n"
        ),
        reference_solution=(
            "from collections import Counter\n\n"
            "def top_k_frequent(nums: list[int], k: int) -> list[int]:\n"
            "    return [item for item, _ in Counter(nums).most_common(k)]\n"
        ),
        wrong_solution="def top_k_frequent(nums, k):\n    return nums[:k]\n",
    ),
    EvalProblem(
        id="climb_stairs",
        title="Climbing Stairs",
        prompt="Write a Python function `climb_stairs(n: int) -> int` returning the number of distinct ways to climb `n` stairs taking 1 or 2 steps at a time (for `n >= 0`, with `climb_stairs(0) == 1`).",
        hidden_tests=(
            "assert climb_stairs(0) == 1\n"
            "assert climb_stairs(1) == 1\n"
            "assert climb_stairs(2) == 2\n"
            "assert climb_stairs(3) == 3\n"
            "assert climb_stairs(5) == 8\n"
            "assert climb_stairs(10) == 89\n"
        ),
        reference_solution=(
            "def climb_stairs(n: int) -> int:\n"
            "    a, b = 1, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
        ),
        wrong_solution="def climb_stairs(n: int) -> int:\n    return n\n",
    ),
    EvalProblem(
        id="coin_change",
        title="Minimum Coin Change",
        prompt="Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or `-1` if impossible.",
        hidden_tests=(
            "assert coin_change([1, 2, 5], 11) == 3\n"
            "assert coin_change([2], 3) == -1\n"
            "assert coin_change([1], 0) == 0\n"
            "assert coin_change([1, 3, 4], 6) == 2\n"
        ),
        reference_solution=(
            "def coin_change(coins: list[int], amount: int) -> int:\n"
            "    dp = [amount + 1] * (amount + 1)\n"
            "    dp[0] = 0\n"
            "    for a in range(1, amount + 1):\n"
            "        for c in coins:\n"
            "            if c <= a:\n"
            "                dp[a] = min(dp[a], dp[a - c] + 1)\n"
            "    return dp[amount] if dp[amount] <= amount else -1\n"
        ),
        wrong_solution="def coin_change(coins, amount):\n    return -1\n",
    ),
    EvalProblem(
        id="max_subarray",
        title="Maximum Subarray Sum (Kadane)",
        prompt="Write a Python function `max_subarray(nums: list[int]) -> int` returning the maximum sum of a non-empty contiguous subarray.",
        hidden_tests=(
            "assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\n"
            "assert max_subarray([1]) == 1\n"
            "assert max_subarray([-5, -2, -8]) == -2\n"
        ),
        reference_solution=(
            "def max_subarray(nums: list[int]) -> int:\n"
            "    cur = best = nums[0]\n"
            "    for n in nums[1:]:\n"
            "        cur = max(n, cur + n)\n"
            "        best = max(best, cur)\n"
            "    return best\n"
        ),
        wrong_solution="def max_subarray(nums):\n    return sum(nums)\n",
    ),
    EvalProblem(
        id="product_except_self",
        title="Product of Array Except Self",
        prompt="Write a Python function `product_except_self(nums: list[int]) -> list[int]` returning a list where each element `i` is the product of all elements except `nums[i]`, without using division.",
        hidden_tests=(
            "assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]\n"
            "assert product_except_self([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]\n"
            "assert product_except_self([2, 3]) == [3, 2]\n"
        ),
        reference_solution=(
            "def product_except_self(nums: list[int]) -> list[int]:\n"
            "    n = len(nums)\n"
            "    out = [1] * n\n"
            "    pref = 1\n"
            "    for i in range(n):\n"
            "        out[i] = pref\n"
            "        pref *= nums[i]\n"
            "    suff = 1\n"
            "    for i in range(n - 1, -1, -1):\n"
            "        out[i] *= suff\n"
            "        suff *= nums[i]\n"
            "    return out\n"
        ),
        wrong_solution="def product_except_self(nums):\n    return nums\n",
    ),
    EvalProblem(
        id="flatten_nested_list",
        title="Flatten Nested List",
        prompt="Write a Python function `flatten(nested: list) -> list` that recursively flattens arbitrarily nested lists into a single flat list.",
        hidden_tests=(
            "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\n"
            "assert flatten([]) == []\n"
            "assert flatten([[['a']], 'b']) == ['a', 'b']\n"
        ),
        reference_solution=(
            "def flatten(nested: list) -> list:\n"
            "    out: list = []\n"
            "    for item in nested:\n"
            "        if isinstance(item, list):\n"
            "            out.extend(flatten(item))\n"
            "        else:\n"
            "            out.append(item)\n"
            "    return out\n"
        ),
        wrong_solution="def flatten(nested):\n    return nested\n",
    ),
    EvalProblem(
        id="run_length_encode",
        title="Run-Length Encoding",
        prompt="Write a Python function `rle_encode(s: str) -> str` that performs run-length encoding (e.g. `'aaabbc'` -> `'a3b2c1'`, `''` -> `''`).",
        hidden_tests=(
            "assert rle_encode('aaabbc') == 'a3b2c1'\n"
            "assert rle_encode('') == ''\n"
            "assert rle_encode('abcd') == 'a1b1c1d1'\n"
        ),
        reference_solution=(
            "def rle_encode(s: str) -> str:\n"
            "    if not s:\n"
            "        return ''\n"
            "    parts: list[str] = []\n"
            "    cur, count = s[0], 1\n"
            "    for ch in s[1:]:\n"
            "        if ch == cur:\n"
            "            count += 1\n"
            "        else:\n"
            "            parts.append(f'{cur}{count}')\n"
            "            cur, count = ch, 1\n"
            "    parts.append(f'{cur}{count}')\n"
            "    return ''.join(parts)\n"
        ),
        wrong_solution="def rle_encode(s: str) -> str:\n    return s\n",
    ),
    EvalProblem(
        id="is_palindrome_alnum",
        title="Alphanumeric Palindrome",
        prompt="Write a Python function `is_palindrome(s: str) -> bool` that checks if `s` is a palindrome considering only alphanumeric characters and ignoring case.",
        hidden_tests=(
            "assert is_palindrome('A man, a plan, a canal: Panama') is True\n"
            "assert is_palindrome('race a car') is False\n"
            "assert is_palindrome(' ') is True\n"
        ),
        reference_solution=(
            "def is_palindrome(s: str) -> bool:\n"
            "    cleaned = [c.lower() for c in s if c.isalnum()]\n"
            "    return cleaned == cleaned[::-1]\n"
        ),
        wrong_solution="def is_palindrome(s: str) -> bool:\n    return s == s[::-1]\n",
    ),
    EvalProblem(
        id="gcd_lcm",
        title="GCD and LCM",
        prompt="Write Python functions `gcd(a: int, b: int) -> int` and `lcm(a: int, b: int) -> int` for non-negative integers (with `lcm(0, x) == 0`).",
        hidden_tests=(
            "assert gcd(12, 18) == 6\n"
            "assert gcd(7, 13) == 1\n"
            "assert gcd(0, 5) == 5\n"
            "assert lcm(4, 6) == 12\n"
            "assert lcm(0, 5) == 0\n"
        ),
        reference_solution=(
            "def gcd(a: int, b: int) -> int:\n"
            "    while b:\n"
            "        a, b = b, a % b\n"
            "    return a\n\n"
            "def lcm(a: int, b: int) -> int:\n"
            "    if a == 0 or b == 0:\n"
            "        return 0\n"
            "    return (a // gcd(a, b)) * b\n"
        ),
        wrong_solution="def gcd(a, b):\n    return 1\ndef lcm(a, b):\n    return a * b\n",
    ),
    EvalProblem(
        id="matrix_transpose",
        title="Matrix Transpose",
        prompt="Write a Python function `transpose(matrix: list[list[int]]) -> list[list[int]]` returning the transpose of a rectangular 2D matrix (returning `[]` for empty input).",
        hidden_tests=(
            "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n"
            "assert transpose([[1]]) == [[1]]\n"
            "assert transpose([]) == []\n"
        ),
        reference_solution=(
            "def transpose(matrix: list[list[int]]) -> list[list[int]]:\n"
            "    if not matrix:\n"
            "        return []\n"
            "    return [list(row) for row in zip(*matrix)]\n"
        ),
        wrong_solution="def transpose(matrix):\n    return matrix\n",
    ),
    EvalProblem(
        id="word_frequency",
        title="Top Word Frequency",
        prompt="Write a Python function `word_frequencies(text: str) -> dict[str, int]` that counts lowercase word frequencies (splitting on non-alphabetic characters, ignoring empty tokens).",
        hidden_tests=(
            "assert word_frequencies('Hello, hello world!') == {'hello': 2, 'world': 1}\n"
            "assert word_frequencies('') == {}\n"
            "assert word_frequencies('a-b a') == {'a': 2, 'b': 1}\n"
        ),
        reference_solution=(
            "import re\nfrom collections import Counter\n\n"
            "def word_frequencies(text: str) -> dict[str, int]:\n"
            "    tokens = [t for t in re.split(r'[^a-zA-Z]+', text.lower()) if t]\n"
            "    return dict(Counter(tokens))\n"
        ),
        wrong_solution="def word_frequencies(text: str) -> dict[str, int]:\n    return {}\n",
    ),
    EvalProblem(
        id="kth_largest",
        title="Kth Largest Element",
        prompt="Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the `k`-th largest element (1-indexed) in `nums`.",
        hidden_tests=(
            "assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5\n"
            "assert kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4\n"
            "assert kth_largest([1], 1) == 1\n"
        ),
        reference_solution=(
            "def kth_largest(nums: list[int], k: int) -> int:\n"
            "    return sorted(nums, reverse=True)[k - 1]\n"
        ),
        wrong_solution="def kth_largest(nums, k):\n    return nums[k - 1]\n",
    ),
    EvalProblem(
        id="roman_to_int",
        title="Roman Numeral to Integer",
        prompt="Write a Python function `roman_to_int(s: str) -> int` converting a valid uppercase Roman numeral string (`I, V, X, L, C, D, M`) to an integer.",
        hidden_tests=(
            "assert roman_to_int('III') == 3\n"
            "assert roman_to_int('LVIII') == 58\n"
            "assert roman_to_int('MCMXCIV') == 1994\n"
        ),
        reference_solution=(
            "def roman_to_int(s: str) -> int:\n"
            "    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
            "    total = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        v = vals[ch]\n"
            "        if i + 1 < len(s) and v < vals[s[i + 1]]:\n"
            "            total -= v\n"
            "        else:\n"
            "            total += v\n"
            "    return total\n"
        ),
        wrong_solution="def roman_to_int(s: str) -> int:\n    return len(s)\n",
    ),
    EvalProblem(
        id="spiral_matrix",
        title="Spiral Matrix Traversal",
        prompt="Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of `matrix` in clockwise spiral order.",
        hidden_tests=(
            "assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\n"
            "assert spiral_order([[1, 2, 3, 4]]) == [1, 2, 3, 4]\n"
            "assert spiral_order([]) == []\n"
        ),
        reference_solution=(
            "def spiral_order(matrix: list[list[int]]) -> list[int]:\n"
            "    if not matrix:\n"
            "        return []\n"
            "    res: list[int] = []\n"
            "    top, bottom, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1\n"
            "    while top <= bottom and left <= right:\n"
            "        for c in range(left, right + 1):\n"
            "            res.append(matrix[top][c])\n"
            "        top += 1\n"
            "        for r in range(top, bottom + 1):\n"
            "            res.append(matrix[r][right])\n"
            "        right -= 1\n"
            "        if top <= bottom:\n"
            "            for c in range(right, left - 1, -1):\n"
            "                res.append(matrix[bottom][c])\n"
            "            bottom -= 1\n"
            "        if left <= right:\n"
            "            for r in range(bottom, top - 1, -1):\n"
            "                res.append(matrix[r][left])\n"
            "            left += 1\n"
            "    return res\n"
        ),
        wrong_solution="def spiral_order(matrix):\n    return [x for row in matrix for x in row]\n",
    ),
    EvalProblem(
        id="edit_distance",
        title="Levenshtein Edit Distance",
        prompt="Write a Python function `edit_distance(a: str, b: str) -> int` computing the minimum number of single-character insertions, deletions, or substitutions to transform `a` into `b`.",
        hidden_tests=(
            "assert edit_distance('horse', 'ros') == 3\n"
            "assert edit_distance('intention', 'execution') == 5\n"
            "assert edit_distance('', 'abc') == 3\n"
            "assert edit_distance('abc', 'abc') == 0\n"
        ),
        reference_solution=(
            "def edit_distance(a: str, b: str) -> int:\n"
            "    m, n = len(a), len(b)\n"
            "    dp = list(range(n + 1))\n"
            "    for i in range(1, m + 1):\n"
            "        prev = dp[0]\n"
            "        dp[0] = i\n"
            "        for j in range(1, n + 1):\n"
            "            cur = dp[j]\n"
            "            if a[i - 1] == b[j - 1]:\n"
            "                dp[j] = prev\n"
            "            else:\n"
            "                dp[j] = 1 + min(prev, dp[j], dp[j - 1])\n"
            "            prev = cur\n"
            "    return dp[n]\n"
        ),
        wrong_solution="def edit_distance(a: str, b: str) -> int:\n    return abs(len(a) - len(b))\n",
    ),
]
