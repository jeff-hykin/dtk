"""A facade with open stretches at street level (parking under the building, a dock, an arcade) as wall pieces: the
facade's length cut at each open stretch's ends, full height outside them, starting `open` m up inside them.
Shared by build_objects.py (collision check) and facade_model.py (the model)."""


def merge_spans(spans):
    """Overlapping open stretches as one: [(s0, s1, open_height)] sorted, the taller opening winning where they meet."""
    out = []
    for s0, s1, h in sorted(spans):
        if out and s0 <= out[-1][1]:
            p0, p1, ph = out[-1]
            out[-1] = (p0, max(p1, s1), max(ph, h))
        else:
            out.append((s0, s1, h))
    return out


def pieces(length, spans):
    """[(s0, s1, open_height)] covering 0..length: open_height 0 where the wall reaches the ground."""
    cuts, s = [], 0.0
    for s0, s1, h in merge_spans((max(0.0, a), min(length, b), h) for a, b, h in spans if b > 0 and a < length):
        if s0 > s:
            cuts.append((s, s0, 0.0))
        cuts.append((s0, s1, h))
        s = s1
    if s < length:
        cuts.append((s, length, 0.0))
    return [c for c in cuts if c[1] - c[0] > 0.05]
