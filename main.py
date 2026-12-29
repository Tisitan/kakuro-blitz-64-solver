"""Exact Kakuro solver. A digit d is represented by bit d-1."""

import os


def make_tables():
    sets = [[()] * 46 for _ in range(10)]
    unions = [[0] * 46 for _ in range(10)]
    sums = [0] * 512
    reverse = [0] * 512
    digits = [()] * 512
    sizes = [0] * 512
    for digit in range(1, 10):
        bit = 1 << (digit - 1)
        reflected = 1 << (16 - digit)
        entry = ((bit, digit),)
        for prev in range(bit):
            mask = prev + bit
            digits[mask] = digits[prev] + entry
            reverse[mask] = reverse[prev] | reflected
            sizes[mask] = size = sizes[prev] + 1
            sums[mask] = total = sums[prev] + digit
            sets[size][total] += (mask,)
            unions[size][total] |= mask

    # For a triple with one digit chosen, the pair cannot use that
    # digit on either side. Remove it and its reflection in advance.
    triples = [[(0, 0)] * 10 for _ in range(46)]
    for total in range(6, 25):
        for bit, digit in digits[unions[3][total]]:
            rest = total - digit
            shift = 17 - rest
            excluded = bit | (reverse[bit] >> shift)
            triples[total][digit] = (unions[2][rest] & ~excluded, shift)
    return sets, unions, reverse, sums, digits, sizes, triples


SETS, UNIONS, REVERSE, SUMS, BITS, SIZES, TRIPLES = make_tables()
DIGITS = {1 << d: bytes((49 + d,)) for d in range(9)}


def solve(grid, width):
    groups = []
    across = [0] * len(grid)
    down = across.copy()
    initial = [511] * len(grid)
    whites = []
    # The first column already stops horizontal scans. Supply a bottom
    # border for vertical scans, including runs ending on the last row.
    grid.extend([b'#'] * width)
    for i, token in enumerate(grid):
        if token == b'.':
            whites.append(i)
        elif token != b'#':
            d, a = token.split(b'\\')
            for step, clue, own, other in ((width, d, down, across), (1, a, across, down)):
                if clue == b'-':
                    continue
                total = int(clue)
                start = i + step
                cells = [start, start + step]
                j = start + step * 2
                while grid[j] == b'.':
                    cells.append(j)
                    j += step
                allowed = UNIONS[len(cells)][total]
                rid = len(groups)
                for cell in cells:
                    initial[cell] &= allowed
                    own[cell] = rid
                groups.append((cells, other, total))

    result = search(initial, set(range(len(groups))), groups, whites, across, down)
    for i in whites:
        grid[i] = DIGITS[result[i]]


def search(domains, queue, groups, whites, across, down):
    # A changed cell schedules its crossing run. The set merges updates
    # arriving from several neighbors before that run is processed.
    while queue:
        rid = queue.pop()
        cells, other, total = groups[rid]
        available = 511
        if len(cells) > 3:
            # Subtract confirmed digits before looking up smaller sums.
            fixed = union = 0
            unknown = []
            for cell in cells:
                mask = domains[cell]
                if SIZES[mask] > 1:
                    union |= mask
                    unknown.append(cell)
                elif fixed & mask:
                    return
                else:
                    fixed |= mask
            total -= SUMS[fixed]
            if total < 0:
                return
            count = len(unknown)
            if count == 0:
                if total:
                    return
                continue
            available = union & ~fixed
            if count == 1:
                x = UNIONS[1][total] & available
                if not x:
                    return
                j = unknown[0]
                domains[j] = x
                queue.add(other[j])
                continue
            if count > 3:
                # Keep every digit in a feasible set. A new singleton
                # changes the residual sum, so revisit this run too.
                if not fixed and union == UNIONS[count][total]:
                    continue
                allowed = 0
                for choice in SETS[count][total]:
                    if choice & available == choice:
                        allowed |= choice
                if allowed == union:
                    continue
                if not allowed:
                    return
                for cell in unknown:
                    old = domains[cell]
                    new = old & allowed
                    if not new:
                        return
                    if old != new:
                        domains[cell] = new
                        queue.add(other[cell])
                        if SIZES[new] == 1:
                            queue.add(rid)
                continue
            cells = unknown
            if count == 2:
                available &= UNIONS[2][total]
                if not available:
                    return

        if len(cells) == 2:
            # Reflection maps d to total - d. The initial intersection
            # or residual pair mask already excludes equal digits.
            i, j = cells
            shift = 17 - total
            a, b = domains[i], domains[j]
            x = a & available & (REVERSE[b & available] >> shift)
            if not x:
                return
            y = REVERSE[x] >> shift
        else:
            # For triples, condition on the smallest domain and
            # accumulate exactly the supported pairs.
            i, j, k = cells
            a, b, c = domains[i], domains[j], domains[k]
            if SIZES[a] < SIZES[c]:
                i, k = k, i
                a, c = c, a
            if SIZES[b] < SIZES[c]:
                j, k = k, j
                b, c = c, b
            x = y = z = 0
            complement = TRIPLES[total]
            first = a & available
            reflected = REVERSE[b & available]
            for bit, digit in BITS[c & available]:
                valid, shift = complement[digit]
                left = first & valid & (reflected >> shift)
                if left:
                    x |= left
                    y |= REVERSE[left] >> shift
                    z |= bit
            if not z:
                return
            if z != c:
                domains[k] = z
                queue.add(other[k])
        if x != a:
            domains[i] = x
            queue.add(other[i])
        if y != b:
            domains[j] = y
            queue.add(other[j])

    # Exhaust the smallest domain first, copying just the flat mask list.
    smallest = 10
    for i in whites:
        size = SIZES[domains[i]]
        if 1 < size < smallest:
            best = i
            smallest = size
            if size == 2:
                break
    if smallest == 10:
        return domains
    for digit, _ in BITS[domains[best]]:
        trial = domains.copy()
        trial[best] = digit
        result = search(trial, {across[best], down[best]}, groups, whites, across, down)
        if result:
            return result


def main():
    src = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    dst = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = os.listdir(src)[0]
    with open(src + '/' + name, 'rb') as f:
        data = f.read().split()
    lines = []
    pos = 1
    for _ in range(int(data[0])):
        h, w = int(data[pos]), int(data[pos + 1])
        pos += 2
        grid = data[pos:pos + h * w]
        pos += h * w
        solve(grid, w)
        for row in range(0, h * w, w):
            lines.append(b' '.join(grid[row:row + w]))
    with open(dst + '/' + name[:-3] + '.out', 'wb') as f:
        f.write(b'\n'.join(lines) + b'\n')


if __name__ == '__main__':
    main()
