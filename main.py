"""Exact Kakuro solver. A digit d is represented by bit d-1."""

import os


def make_tables():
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
    return unions, reverse, sums, digits, sizes, triples


UNIONS, REVERSE, SUMS, BITS, SIZES, TRIPLES = make_tables()
DIGITS = {1 << d: bytes((49 + d,)) for d in range(9)}
CLUES = {}


def solve(grid, width):
    groups = []
    across = [0] * len(grid)
    down = across.copy()
    initial = across.copy()
    whites = []
    queue = []
    dirs = ((width, across), (1, down))
    # The first column already stops horizontal scans. Supply a bottom
    # border for vertical scans, including runs ending on the last row.
    grid += [b'#'] * width
    for i, token in enumerate(grid):
        if token == b'.':
            whites.append(i)
        elif token != b'#':
            clues = CLUES.get(token)
            if not clues:
                d, a = token.split(b'\\')
                if d == b'-':
                    clues = ((1, int(a)),)
                elif a == b'-':
                    clues = ((0, int(d)),)
                else:
                    clues = ((0, int(d)), (1, int(a)))
                CLUES[token] = clues
            for direction, total in clues:
                step, other = dirs[direction]
                start = i + step
                second = start + step
                cells = [start, second]
                j = second + step
                while grid[j] == b'.':
                    cells.append(j)
                    j += step
                count = len(cells)
                allowed = UNIONS[count][total]
                rid = len(groups)
                groups.append((cells, other, total, count))
                if not direction:
                    for cell in cells:
                        initial[cell] = allowed
                        down[cell] = rid
                elif count == 2:
                    # Both vertical clues precede this across clue. Project
                    # the two domains now, before visiting either down run.
                    x, y = cells
                    shift = 17 - total
                    bits = initial[x] & allowed & (REVERSE[initial[y]] >> shift)
                    initial[x] = bits
                    initial[y] = REVERSE[bits] >> shift
                    across[x] = across[y] = rid
                    continue
                else:
                    for cell in cells:
                        initial[cell] &= allowed
                        across[cell] = rid
                queue.append(rid)

    # Retain a consistent spatial order for ties in the search.
    whites.reverse()
    result = search(initial, queue, groups, whites, across, down)
    for i in whites:
        grid[i] = DIGITS[result[i]]


def search(domains, queue, groups, whites, across, down):
    # Iterating a list also visits entries appended during propagation.
    # Short runs use every change. Long runs need only singleton events.
    for rid in queue:
        cells, other, total, count = groups[rid]
        available = 511
        if count > 3:
            # Eliminate one fixed digit at a time. Requeue below if the
            # residual run has another singleton. Copies isolate branches.
            for i in cells:
                mask = domains[i]
                if SIZES[mask] == 1:
                    break
            else:
                continue
            total -= SUMS[mask]
            if total < 0:
                return
            count -= 1
            cells = cells.copy()
            cells.remove(i)
            available ^= mask
            groups[rid] = (cells, other, total, count)
            if count > 3:
                # A cheap necessary condition until three cells remain.
                # Prior eliminations already excluded their digits from
                # every remaining domain. Exclude the latest one now.
                allowed = UNIONS[count][total] & available
                for cell in cells:
                    old = domains[cell]
                    new = old & allowed
                    if not new:
                        return
                    if SIZES[new] == 1:
                        queue.append(rid)
                    if old != new:
                        domains[cell] = new
                        if SIZES[new] == 1 or groups[other[cell]][3] <= 3:
                            queue.append(other[cell])
                continue
        if count == 2:
            # Reverse the partner's bits about the sum. A pair's domains
            # already exclude repeated digits, including in reduced runs.
            i, j = cells
            shift = 17 - total
            a, b = domains[i], domains[j]
            x = a & (REVERSE[b] >> shift)
            if not x:
                return
            y = REVERSE[x] >> shift
        else:
            i, j, k = cells
            a, b, c = domains[i], domains[j], domains[k]
            if SIZES[a] < SIZES[c]:
                i, k = k, i
                a, c = c, a
            if SIZES[b] < SIZES[c]:
                j, k = k, j
                b, c = c, b
            # Fixing the smallest domain turns the other two into a
            # pair. Keep that reduction when the choice is forced.
            if SIZES[c] == 1:
                valid, shift = TRIPLES[total][SUMS[c]]
                x = a & available & valid & (REVERSE[b & available] >> shift)
                if not x or not c & available:
                    return
                y = REVERSE[x] >> shift
                groups[rid] = ((i, j), other, 17 - shift, 2)
            else:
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
                    queue.append(other[k])
        if x != a:
            domains[i] = x
            if SIZES[x] == 1 or groups[other[i]][3] <= 3:
                queue.append(other[i])
        if y != b:
            domains[j] = y
            if SIZES[y] == 1 or groups[other[j]][3] <= 3:
                queue.append(other[j])

    # Branch on the smallest domain. Runs are replaced, never edited,
    # so each branch needs only shallow copies of the two state lists.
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
        result = search(trial, [across[best], down[best]], groups.copy(), whites, across, down)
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
    # Both files have been closed. No buffered writes or callbacks remain.
    os._exit(0)
