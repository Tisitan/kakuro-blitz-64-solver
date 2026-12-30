"""Exact Kakuro solver. A digit d is represented by bit d-1."""

import os


def make_tables():
    unions = [[0] * 46 for _ in range(10)]
    sums = [0] * 512
    reverse = [0] * 512
    digits = [()] * 512
    sizes = list(map(int.bit_count, range(512)))
    # Build every subset once, with central digits first for branching.
    # A reflected digit shifted right by 17 - sum gives its partner.
    masks = [0]
    for digit in (5, 6, 4, 7, 3, 8, 2, 9, 1):
        bit = 1 << (digit - 1)
        reflected = 1 << (16 - digit)
        entry = (bit,)
        for prev in masks.copy():
            mask = prev + bit
            masks.append(mask)
            digits[mask] = digits[prev] + entry
            reverse[mask] = reverse[prev] | reflected
            sums[mask] = total = sums[prev] + digit
            unions[sizes[mask]][total] |= mask

    # For a triple with one digit chosen, the pair cannot use that
    # digit on either side. Remove it and its reflection in advance.
    triples = [[(0, 0)] * 257 for _ in range(25)]
    for total in range(6, 25):
        row = triples[total]
        for bit in digits[unions[3][total]]:
            rest = total - sums[bit]
            shift = 17 - rest
            excluded = bit | (reverse[bit] >> shift)
            row[bit] = (unions[2][rest] & ~excluded, shift)
    return unions, reverse, digits, sizes, triples


UNIONS, REVERSE, BITS, SIZES, TRIPLES = make_tables()
DIGITS = {1 << d: str(d + 1) for d in range(9)}
CLUES = {}
for total in range(3, 46):
    label = str(total)
    CLUES[label + '\\-'] = (total, 0)
    CLUES['-\\' + label] = (0, total)


def solve(grid, width):
    end = len(grid)
    groups = []
    across = [0] * end
    down = across.copy()
    initial = across.copy()
    whites = []
    queue = []
    wake = []
    # A sentinel row stops vertical scans. Each across clue consumes the
    # entire white run, so the outer loop only visits non-white cells.
    grid += ['#'] * width
    i = 0
    down_step = width - 1
    while i < end:
        token = grid[i]
        i += 1
        if token == '#':
            continue
        try:
            d, a = CLUES[token]
        except KeyError:
            d, a = map(int, token.split('\\'))
        if d:
            x = i + down_step
            y = x + width
            cells = [x, y]
            j = y + width
            while grid[j] == '.':
                cells.append(j)
                j += width
            n = len(cells)
            allowed = UNIONS[n][d]
            rid = len(groups)
            for cell in cells:
                initial[cell] = allowed
                down[cell] = rid
            groups.append((cells, across, 17 - d if n == 2 else d, n))
            queue.append(rid)
            wake.append(0)
        if a:
            rid = len(groups)
            j = i + 2
            if grid[j] != '.':
                # Both down clues precede this pair. Intersect their
                # domains here, leaving only the down runs to revisit.
                shift = 17 - a
                y = i + 1
                bits = initial[i] & UNIONS[2][a] & (REVERSE[initial[y]] >> shift)
                initial[i] = bits
                initial[y] = REVERSE[bits] >> shift
                across[i] = across[y] = rid
                cells = (i, y)
                groups.append((cells, down, shift, 2))
                wake.append(9)
            else:
                cells = [i, i + 1, j]
                j += 1
                while grid[j] == '.':
                    cells.append(j)
                    j += 1
                n = len(cells)
                allowed = UNIONS[n][a]
                for cell in cells:
                    initial[cell] &= allowed
                    across[cell] = rid
                groups.append((cells, down, a, n))
                queue.append(rid)
                wake.append(0)
            whites.extend(cells)
            i = j

    result = search(initial, queue, groups, wake, (whites, across, down))
    for i in whites:
        grid[i] = DIGITS[result[i]]


def search(domains, queue, groups, wake, layout, sizes=SIZES, reverse=REVERSE):
    # Each run stores its cells, crossings, sum (shift for pairs), and length.
    # Wake on domains of at most wake[rid] digits. Zero means already queued.
    # List iteration includes runs appended during propagation.
    for rid in queue:
        cells, other, total, count = groups[rid]
        available = 511
        if count > 3:
            # Eliminate one fixed digit at a time. Requeue below if the
            # residual run has another singleton. Copies isolate branches.
            for i in cells:
                mask = domains[i]
                if sizes[mask] == 1:
                    break
            else:
                wake[rid] = 1
                continue
            # Each cell was restricted by the union for this size and
            # sum. Removing one of its digits leaves a valid smaller sum.
            total -= mask.bit_length()
            count -= 1
            cells = cells.copy()
            cells.remove(i)
            available ^= mask
            groups[rid] = (cells, other, total, count)
            if count > 3:
                wake[rid] = 1
                # A cheap necessary condition until three cells remain.
                # Prior eliminations already excluded their digits from
                # every remaining domain. Exclude the latest one now.
                allowed = UNIONS[count][total] & available
                for cell in cells:
                    old = domains[cell]
                    new = old & allowed
                    if not new:
                        return
                    if sizes[new] <= wake[rid]:
                        queue.append(rid)
                        wake[rid] = 0
                    if old != new:
                        domains[cell] = new
                        target = other[cell]
                        if sizes[new] <= wake[target]:
                            wake[target] = 0
                            queue.append(target)
                continue
        wake[rid] = 9
        if count == 2:
            # Reverse the partner's bits about the sum. A pair's domains
            # already exclude repeated digits, including in reduced runs.
            i, j = cells
            a, b = domains[i], domains[j]
            x = a & (reverse[b] >> total)
            if not x:
                return
            y = reverse[x] >> total
        else:
            i, j, k = cells
            a, b, c = domains[i], domains[j], domains[k]
            if sizes[a] < sizes[c]:
                i, k = k, i
                a, c = c, a
            if sizes[b] < sizes[c]:
                j, k = k, j
                b, c = c, b
            # Fixing the smallest domain turns the other two into a
            # pair. Keep that reduction when the choice is forced.
            if sizes[c] == 1:
                valid, shift = TRIPLES[total][c]
                x = a & available & valid & (reverse[b & available] >> shift)
                if not x or not c & available:
                    return
                y = reverse[x] >> shift
                groups[rid] = ((i, j), other, shift, 2)
            elif sizes[c] > 3 and available == 511:
                # Defer broad triples until a cell has at most three
                # choices. Always apply a just-eliminated digit now.
                wake[rid] = 3
                continue
            else:
                x = y = z = 0
                complement = TRIPLES[total]
                first = a & available
                reflected = reverse[b & available]
                for bit in BITS[c & available]:
                    valid, shift = complement[bit]
                    left = first & valid & (reflected >> shift)
                    if left:
                        x |= left
                        y |= reverse[left] >> shift
                        z |= bit
                if not z:
                    return
                if z != c:
                    domains[k] = z
                    target = other[k]
                    if sizes[z] <= wake[target]:
                        wake[target] = 0
                        queue.append(target)
        if x != a:
            domains[i] = x
            target = other[i]
            if sizes[x] <= wake[target]:
                wake[target] = 0
                queue.append(target)
        if y != b:
            domains[j] = y
            target = other[j]
            if sizes[y] <= wake[target]:
                wake[target] = 0
                queue.append(target)

    # Minimum remaining values with ties broken in reading order.
    whites, across, down = layout
    smallest = 10
    for i in whites:
        size = sizes[domains[i]]
        if 1 < size < smallest:
            best = i
            smallest = size
            if size == 2:
                break
    if smallest == 10:
        return domains
    a, b = across[best], down[best]
    wake[a] = wake[b] = 0
    choices = BITS[domains[best]]
    # Runs are replaced as units, so branches only need shallow copies.
    # The final alternative can reuse all three lists.
    for digit in choices[:-1]:
        trial = domains.copy()
        trial[best] = digit
        result = search(trial, [a, b], groups.copy(), wake.copy(), layout)
        if result:
            return result
    domains[best] = choices[-1]
    return search(domains, [a, b], groups, wake, layout)


def main():
    src = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    dst = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = os.listdir(src)[0]
    with open(src + '/' + name, 'rb') as f:
        data = f.read().decode().split()
    lines = []
    pos = 1
    for _ in range(int(data[0])):
        h, w = int(data[pos]), int(data[pos + 1])
        pos += 2
        grid = data[pos:pos + h * w]
        pos += h * w
        solve(grid, w)
        for row in range(0, h * w, w):
            lines.append(' '.join(grid[row:row + w]))
    with open(dst + '/' + name[:-3] + '.out', 'wb') as f:
        f.write(('\n'.join(lines) + '\n').encode())


if __name__ == '__main__':
    main()
    # Both files have been closed. No buffered writes or callbacks remain.
    os._exit(0)
