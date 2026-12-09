"""Exact 0/1 knapsack solver (diagnostic fixed version).

Fix vs the submitted version: in the packed value DP, fields below an
item's value were masked to 0, and 0 wins a parallel minimum, so
phantom zero-weight value leaked into the table (the public edge case
answered 7 instead of 6).  Masked fields are now filled with the
unreachable sentinel instead.

Speed: a Lagrangian reduced-cost core reduction first.  Items are
sorted by value per weight; the fractional-knapsack bound and a greedy
lower bound fix every item whose reduced cost reaches the bound gap
(exact integer arithmetic), leaving a small core that is solved by a
SWAR packed DP over capacities or values, or meet in the middle,
whichever fits its shape.  Cases too small for the core step go
straight to the packed DP / meet in the middle.
"""

from bisect import bisect_right
from os import listdir, makedirs
from os.path import join

_PACK_CACHE = {}
_RANGE_CACHE = {}


def pack_constants(dimension, bits):
    key = (dimension, bits)
    cached = _PACK_CACHE.get(key)
    if cached is not None:
        return cached
    fields = dimension + 1
    field_mask = (1 << bits) - 1
    ones = ((1 << (fields * bits)) - 1) // field_mask
    constants = (ones, ones << (bits - 1), (1 << (fields * bits)) - 1)
    if len(_PACK_CACHE) < 64:
        _PACK_CACHE[key] = constants
    return constants


def range_mask(dimension, bits, first, full):
    key = (dimension, bits, first)
    cached = _RANGE_CACHE.get(key)
    if cached is None:
        cached = full ^ ((1 << (first * bits)) - 1)
        if len(_RANGE_CACHE) < 8192:
            _RANGE_CACHE[key] = cached
    return cached


def capacity_dp(items, capacity, total_value, value_bound=None):
    """Maximum value with total weight at most capacity (packed DP).

    value_bound, when given, bounds every feasible subset value (the
    core step supplies one), so fields can be narrower than the total.
    """
    if value_bound is not None and value_bound < total_value:
        total_value = value_bound
    bits = total_value.bit_length() + 1
    ones, highs, full = pack_constants(capacity, bits)
    guard = bits - 1
    cache = _RANGE_CACHE
    dp = 0
    for weight, value in items:
        key = (capacity, bits, weight)
        mask_range = cache.get(key)
        if mask_range is None:
            mask_range = full ^ ((1 << (weight * bits)) - 1)
            if len(cache) < 8192:
                cache[key] = mask_range
        candidate = ((dp << (weight * bits)) + value * ones) & mask_range
        # Parallel unsigned max.  keep has a bit at each field start
        # where dp >= candidate; expanding it gives the low-bits mask
        # (the guard bit of every field is always zero).
        keep = (((dp | highs) - candidate) & highs) >> guard
        mask = (keep << guard) - keep
        dp = candidate ^ ((dp ^ candidate) & mask)
    return (dp >> (capacity * bits)) & ((1 << bits) - 1)


def value_dp(items, capacity, total_value, max_weight):
    """Maximum value whose minimum total weight fits (packed DP)."""
    # A field holds a minimum weight, at most capacity + 1 once stored;
    # a candidate adds one item weight on top of that.
    bits = max(16, ((capacity + 1 + max_weight).bit_length() + 8) // 8 * 8)
    field_mask = (1 << bits) - 1
    ones, highs, full = pack_constants(total_value, bits)
    guard = bits - 1
    infinity = capacity + 1
    inf_packed = infinity * ones
    dp = inf_packed & ~field_mask  # dp[0] = 0, the rest unreachable
    low_fill = {}
    for weight, value in items:
        shifted = (dp << (value * bits)) + weight * ones
        fill = low_fill.get(value)
        if fill is None:
            keep_range = range_mask(total_value, bits, value, full)
            fill = (keep_range, inf_packed & (full ^ keep_range))
            low_fill[value] = fill
        # Fields below `value` cannot take this item: they must lose
        # the parallel minimum, so fill them with the sentinel, not 0.
        candidate = (shifted & fill[0]) | fill[1]
        keep = (((candidate | highs) - dp) & highs) >> guard
        mask = (keep << guard) - keep
        dp = candidate ^ ((dp ^ candidate) & mask)
    # Minimum weight is not monotone in value, so scan from the top
    # for the largest value whose minimum weight fits.
    width = bits // 8
    raw = dp.to_bytes((total_value + 1) * width, "little")
    for value in range(total_value, -1, -1):
        start = value * width
        if int.from_bytes(raw[start:start + width], "little") <= capacity:
            return value
    return 0


def meet_in_the_middle(items, capacity, total_value):
    shift = total_value.bit_length()
    value_mask = (1 << shift) - 1
    middle = len(items) // 2
    left = [0]
    for weight, value in items[:middle]:
        code = (weight << shift) | value
        left += [subset + code for subset in left
                 if (subset >> shift) + weight <= capacity]
    right = [0]
    for weight, value in items[middle:]:
        code = (weight << shift) | value
        right += [subset + code for subset in right
                  if (subset >> shift) + weight <= capacity]
    right.sort()
    frontier_weights = []
    frontier_values = []
    best_value = -1
    for subset in right:
        value = subset & value_mask
        if value > best_value:
            frontier_weights.append(subset >> shift)
            frontier_values.append(value)
            best_value = value
    answer = 0
    for subset in left:
        index = bisect_right(frontier_weights,
                             capacity - (subset >> shift)) - 1
        total = (subset & value_mask) + frontier_values[index]
        if total > answer:
            answer = total
    return answer


def trim_by_weight(items, capacity):
    # Only called with a small capacity, so index groups by weight.
    groups = [[] for _ in range(capacity + 1)]
    for weight, value in items:
        groups[weight].append(value)
    trimmed = []
    for weight in range(1, capacity + 1):
        values = groups[weight]
        if not values:
            continue
        keep = capacity // weight
        if len(values) > keep:
            values.sort(reverse=True)
            del values[keep:]
        trimmed.extend((weight, value) for value in values)
    return trimmed


def direct_solve(items, capacity, total_value, total_weight,
                 value_bound=None):
    """Solve without core reduction, by the cheapest exact shape."""
    if total_weight <= capacity:
        return total_value
    count = len(items)
    capacity_cost = count * (capacity + 24) if capacity <= 70000 else None
    value_cost = count * (total_value + 24) if total_value <= 70000 else None
    if capacity_cost is None and value_cost is None:
        return meet_in_the_middle(items, capacity, total_value)
    if value_cost is None or (capacity_cost is not None
                              and capacity_cost <= value_cost):
        return capacity_dp(items, capacity, total_value, value_bound)
    max_weight = 0
    for weight, _ in items:
        if weight > max_weight:
            max_weight = weight
    return value_dp(items, capacity, total_value, max_weight)


def core_solve(items, capacity):
    """Lagrangian reduced-cost fixing, then solve the remaining core.

    Returns None if the efficiency order cannot be trusted (caller
    falls back to a direct solve); otherwise the exact answer.
    """
    items = sorted(items, key=lambda item: -item[1] / item[0])
    # One pass: verify the float order is the true efficiency order
    # (exact adjacent cross products; the bound proof needs it), run
    # the greedy lower bound, and note the break item -- the first
    # item greedy cannot take, since everything before it fits whole.
    greedy_weight = 0
    lower = 0
    best_single = 0
    break_index = None
    prefix_weight = 0
    prefix_value = 0
    prev_weight, prev_value = items[0]
    for i, (weight, value) in enumerate(items):
        if i and prev_value * weight < value * prev_weight:
            return None
        prev_weight, prev_value = weight, value
        if value > best_single:
            best_single = value
        if greedy_weight + weight <= capacity:
            greedy_weight += weight
            lower += value
        elif break_index is None:
            break_index = i
            prefix_weight = greedy_weight
            prefix_value = lower
    if break_index is None:
        return lower
    remainder = capacity - prefix_weight
    if remainder == 0:
        return prefix_value
    break_weight, break_value = items[break_index]
    if best_single > lower:
        lower = best_single
    # Fix item i when its reduced cost exceeds the LP gap (strictly:
    # at equality the greedy optimum itself may use the opposite
    # choice, so fixing several such items at once can lose it):
    #   |v_i*w_b - v_b*w_i| / w_b > (prefix_value - lower)
    #                                + break_value*remainder / w_b
    threshold = (prefix_value - lower) * break_weight \
        + break_value * remainder
    if threshold <= 0:
        return lower
    fixed_weight = 0
    fixed_value = 0
    core = []
    core_value = 0
    core_weight = 0
    for i, (weight, value) in enumerate(items):
        reduced = value * break_weight - break_value * weight
        if reduced < 0:
            reduced = -reduced
        if i != break_index and reduced > threshold:
            if i < break_index:
                fixed_weight += weight
                fixed_value += value
        else:
            core.append((weight, value))
            core_value += value
            core_weight += weight
    core_capacity = capacity - fixed_weight
    if any(weight > core_capacity for weight, _ in core):
        core = [(weight, value) for weight, value in core
                if weight <= core_capacity]
        core_value = sum(value for _, value in core)
        core_weight = sum(weight for weight, _ in core)
    # Any core subset plus the fixed items is feasible, so its value
    # is at most the LP bound minus the fixed value.
    gap_ceil = -(-threshold // break_weight)
    value_bound = lower - fixed_value + gap_ceil
    return fixed_value + direct_solve(
        core, core_capacity, core_value, core_weight, value_bound)


def solve_case(items, capacity):
    """items: usable only (value > 0, weight <= capacity)."""
    total_weight = 0
    total_value = 0
    for weight, value in items:
        total_weight += weight
        total_value += value
    return solve_with_totals(items, capacity, total_weight, total_value)


def solve_with_totals(items, capacity, total_weight, total_value):
    if total_weight <= capacity:
        return total_value
    if len(items) > 2000 and capacity <= 5000:
        items = trim_by_weight(items, capacity)
        total_weight = 0
        total_value = 0
        for weight, value in items:
            total_weight += weight
            total_value += value
        if total_weight <= capacity:
            return total_value
    if len(items) >= 24:
        answer = core_solve(items, capacity)
        if answer is not None:
            return answer
    return direct_solve(items, capacity, total_value, total_weight)


def main():
    names = listdir("/input")
    name = names[0]
    with open(join("/input", name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    position = 0
    cases = numbers[position] if numbers else 0
    position += 1
    answers = []
    for _ in range(cases):
        count = numbers[position]
        capacity = numbers[position + 1]
        position += 2
        items = []
        append = items.append
        total_weight = 0
        total_value = 0
        for _ in range(count):
            weight = numbers[position]
            value = numbers[position + 1]
            position += 2
            if value and weight <= capacity:
                append((weight, value))
                total_weight += weight
                total_value += value
        answers.append(str(solve_with_totals(
            items, capacity, total_weight, total_value)))
    makedirs("/output", exist_ok=True)
    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(join("/output", output_name), "w", encoding="ascii") as handle:
        handle.write("\n".join(answers))
        if answers:
            handle.write("\n")


if __name__ == "__main__":
    main()
