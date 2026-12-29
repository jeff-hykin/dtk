"""The order to label keyframes in: thirds, then ninths, then 27ths, ... of the walk (a base-3 space-filling order).

At any moment the labelled keyframes are spread evenly over the whole walk, so the label frequency map is fair
early and the labelling can stop at any time. A target that is already labelled takes the nearest unlabelled
keyframe instead. Keyframes no level reaches (e.g. the very first one) go last, in walk order.

    python order.py 27          # prints the order for 27 keyframes
    python order.py 20 --levels # also shows which level each pick came from
"""

import argparse


def labelling_order(count: int) -> list[tuple[int, int]]:
    """[(keyframe index, level)] for keyframes 0..count-1; level 1 = thirds, 2 = ninths, ..., 0 = the leftovers."""
    labelled = [False] * count
    order = []

    def nearest_unlabelled(target: int) -> int | None:
        for step in range(count):
            for index in (target - step, target + step):
                if 0 <= index < count and not labelled[index]:
                    return index
        return None

    level = 1
    while 3 ** (level - 1) < count and len(order) < count:
        parts = 3**level
        for k in range(1, parts):
            # a multiple of 3 is a target a coarser level already had
            if k % 3 == 0:
                continue
            target = min(count - 1, int(k * count / parts + 0.5))
            index = nearest_unlabelled(target)
            if index is None:
                break
            labelled[index] = True
            order.append((index, level))
        level += 1
    order += [(index, 0) for index in range(count) if not labelled[index]]
    return order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("count", type=int, help="number of keyframes")
    parser.add_argument("--levels", action="store_true", help="print index:level")
    args = parser.parse_args()
    order = labelling_order(args.count)
    if args.levels:
        print(" ".join(f"{index}:{level}" for index, level in order))
    else:
        print(" ".join(str(index) for index, _ in order))


if __name__ == "__main__":
    main()
