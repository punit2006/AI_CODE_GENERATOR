"""Benchmark suite of 22 Python coding problems with hidden test suites."""

from __future__ import annotations

from pydantic import BaseModel


class EvalProblem(BaseModel):
    """A single coding benchmark task with hidden verification tests."""

    id: str
    title: str
    prompt: str
    hidden_tests: str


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
    ),
]
