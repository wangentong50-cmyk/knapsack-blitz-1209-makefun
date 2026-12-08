"""Exact 0/1 knapsack solver.

The batch is read from the sole file in /input and answers are written to
the matching file in /output.  Each case is dispatched to the cheapest
exact method for its shape:

* all usable items fit: their total value;
* at most 30 usable items and no cheap DP dimension: meet in the middle;
* otherwise a SWAR (packed-field) DP over capacities or over values,
  whichever dimension is cheaper.  Packing 64-bit fields into one Python
  big integer lets the C implementation update every DP cell at once.
"""

from bisect import bisect_right
from os import listdir, makedirs
from os.path import join

# (dimension, field bits) -> (ones per field, high bit per field, full mask)
_PACK_CACHE = {}
# (dimension, field bits, first kept field) -> mask of kept fields
_RANGE_CACHE = {}


def field_bits(maximum):
    """Smallest byte-multiple field width holding maximum plus a guard bit."""
    bits = maximum.bit_length() + 1
    return max(16, (bits + 7) // 8 * 8)


def pack_constants(dimension, bits):
    """Return packed-field constants for fields 0..dimension."""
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
        if len(_RANGE_CACHE) < 4096:
            _RANGE_CACHE[key] = cached
    return cached


def capacity_dp(items, capacity, total_value):
    """Maximum value with total weight at most capacity (packed DP)."""
    bits = field_bits(total_value)
    field_mask = (1 << bits) - 1
    ones, highs, full = pack_constants(capacity, bits)
    dp = 0
    for weight, value in items:
        shifted = (dp << (weight * bits)) + value * ones
        # Fields below `weight` cannot take this item; fields above the
        # capacity are outside the table.
        candidate = shifted & range_mask(capacity, bits, weight, full)
        # Parallel unsigned max: the high bit of (dp|highs)-candidate is
        # set exactly in fields where dp >= candidate (the guard bit in
        # every field stops borrows between neighbours).
        keep_dp = (((dp | highs) - candidate) & highs) >> (bits - 1)
        mask = keep_dp * field_mask
        dp = (dp & mask) | (candidate & ~mask)
    return (dp >> (capacity * bits)) & field_mask


def value_dp(items, capacity, total_value, total_weight):
    """Maximum value whose minimum total weight fits (packed DP)."""
    # A field holds a minimum weight, capped in effect at capacity + 1
    # plus whatever positive weights a losing path adds afterwards.
    bits = field_bits(capacity + 1 + total_weight)
    field_mask = (1 << bits) - 1
    ones, highs, full = pack_constants(total_value, bits)
    infinity = capacity + 1
    dp = infinity * ones & ~field_mask  # dp[0] = 0, the rest unreachable
    for weight, value in items:
        shifted = (dp << (value * bits)) + weight * ones
        candidate = shifted & range_mask(total_value, bits, value, full)
        # Parallel unsigned min, the mirror image of capacity_dp.  A
        # field may exceed the capacity; positive weights keep it above
        # the capacity forever, and the field width keeps it exact.
        keep_dp = (((candidate | highs) - dp) & highs) >> (bits - 1)
        mask = keep_dp * field_mask
        dp = (dp & mask) | (candidate & ~mask)
    width = bits // 8
    raw = dp.to_bytes((total_value + 1) * width, "little")
    for value in range(total_value, -1, -1):
        start = value * width
        if int.from_bytes(raw[start:start + width], "little") <= capacity:
            return value
    return 0


def meet_in_the_middle(items, capacity, total_value):
    """Exact solver for at most about thirty usable items.

    A subset is one integer, weight above value, so enumerating a half
    is a single integer addition per subset.
    """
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
    # Pareto frontier of the right half: increasing weight, strictly
    # increasing best value.  Sorting the codes sorts by weight first.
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
    """Drop items that can never be chosen together with better twins.

    For one weight w at most capacity//w items can be taken, so only
    that many highest-value items of weight w can ever matter.
    """
    groups = {}
    for weight, value in items:
        groups.setdefault(weight, []).append(value)
    trimmed = []
    for weight, values in groups.items():
        keep = capacity // weight
        if len(values) > keep:
            values.sort(reverse=True)
            del values[keep:]
        trimmed.extend((weight, value) for value in values)
    return trimmed


def trim_by_value(items, total_value):
    """Mirror of trim_by_weight for the value DP."""
    groups = {}
    for weight, value in items:
        groups.setdefault(value, []).append(weight)
    trimmed = []
    for value, weights in groups.items():
        keep = total_value // value
        if len(weights) > keep:
            weights.sort()
            del weights[keep:]
        trimmed.extend((weight, value) for weight in weights)
    return trimmed


def solve_case(items, capacity):
    total_weight = 0
    total_value = 0
    for weight, value in items:
        total_weight += weight
        total_value += value
    if total_weight <= capacity:
        return total_value

    count = len(items)
    capacity_cost = count * (capacity + 24) if capacity <= 70000 else None
    value_cost = count * (total_value + 24) if total_value <= 70000 else None

    if capacity_cost is None and value_cost is None:
        # The stated bounds leave only the meet-in-the-middle shape.
        return meet_in_the_middle(items, capacity, total_value)
    if value_cost is None or (capacity_cost is not None
                              and capacity_cost <= value_cost):
        if count > 2000 and capacity <= 5000:
            items = trim_by_weight(items, capacity)
            total_value = sum(value for _, value in items)
        return capacity_dp(items, capacity, total_value)
    if count > 2000 and total_value <= 5000:
        items = trim_by_value(items, total_value)
        total_value = sum(value for _, value in items)
        total_weight = sum(weight for weight, _ in items)
    return value_dp(items, capacity, total_value, total_weight)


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
        for _ in range(count):
            weight = numbers[position]
            value = numbers[position + 1]
            position += 2
            if value and weight <= capacity:
                append((weight, value))
        answers.append(str(solve_case(items, capacity)))
    makedirs("/output", exist_ok=True)
    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(join("/output", output_name), "w", encoding="ascii") as handle:
        handle.write("\n".join(answers))
        if answers:
            handle.write("\n")


if __name__ == "__main__":
    main()
