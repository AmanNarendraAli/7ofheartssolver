"""Independent exact check of a K=3 strategy profile, in rational arithmetic.

Own minimal engine (not the C code): 4 suits x K ranks around the 7, the 7H holder starts
(seat 0), legal = cards adjacent to the runs or 7s of closed suits (only 7H first), must play
if able, first out wins. The profile comes from the C dump (each infoset's player, dealt hand
and its unique full history) plus a strategy file; float32 probabilities are exact dyadic
rationals, so values and best-response gains below are exact for that profile.

usage: pypy3 exact_verify.py K DUMP STRAT SEAT    (prints value, best response, gain as fractions)
"""
import sys, struct
from fractions import Fraction
from itertools import combinations
sys.setrecursionlimit(10000)
K = int(sys.argv[1]); N = 4 * K; R7 = (K - 1) // 2
dump, strat, seat = sys.argv[2], sys.argv[3], int(sys.argv[4])
f = open(dump, "rb"); kk, NI, NA = struct.unpack("<3q", f.read(24)); assert kk == K
player = f.read(NI); depth = f.read(NI); nact = f.read(NI)
hand = struct.unpack(f"<{NI}I", f.read(4 * NI)); f.read(NI); off = struct.unpack(f"<{NI}I", f.read(4 * NI))
card = f.read(NA); f.read(NA); f.read(16 * NI); hist = f.read(64 * NI)
g = open(strat, "rb"); assert struct.unpack("<3q", g.read(24)) == (K, NI, NA)
probs = struct.unpack(f"<{NA}f", g.read(4 * NA))
table = {}
for i in range(NI):
    h = hist[64 * i: 64 * i + 64]; toks = bytes(t for t in h if t != 255)
    table[(player[i], hand[i], toks)] = i

def legal(lo, hi, started):
    if not started: return 1 << R7
    m = 0
    for s in range(4):
        b = s * K
        if lo[s] < 0: m |= 1 << (b + R7)
        else:
            if lo[s] > 0: m |= 1 << (b + lo[s] - 1)
            if hi[s] < K - 1: m |= 1 << (b + hi[s] + 1)
    return m

def after(lo, hi, c):
    s, r = divmod(c, K); lo = list(lo); hi = list(hi)
    if lo[s] < 0: lo[s] = hi[s] = r
    elif r == lo[s] - 1: lo[s] = r
    else: hi[s] = r
    return tuple(lo), tuple(hi)

P = {}   # infoset -> list of (card, Fraction prob)
def policy(i):
    if i not in P:
        P[i] = [(card[off[i] + a], Fraction(probs[off[i] + a])) for a in range(nact[i])]
    return P[i]

term = {}; parent = {}; root = [Fraction(0)]; value = [Fraction(0)]
def walk(hands, dealt, lo, hi, started, cur, toks, w_opp, w_all, g):
    """w_opp: chance x others' probabilities (for the best response); w_all also includes seat's own."""
    while True:
        lm = legal(lo, hi, started) & hands[cur]
        if lm == 0:
            toks += bytes([N]); cur = (cur + 1) & 3; continue
        if lm & (lm - 1) == 0:
            c = lm.bit_length() - 1
            hands = hands[:cur] + (hands[cur] & ~(1 << c),) + hands[cur + 1:]
            lo, hi = after(lo, hi, c); started = True; toks += bytes([c])
            if hands[cur] == 0:
                if cur == seat:
                    value[0] += w_all
                    if g is None: root[0] += w_opp
                    else: term[g] = term.get(g, 0) + w_opp
                return
            cur = (cur + 1) & 3; continue
        break
    i = table[(cur, dealt[cur], toks)]
    if cur == seat:
        if i in parent: assert parent[i] == g, "perfect recall"
        else: parent[i] = g
    for a, (c, p) in enumerate(policy(i)):
        if cur != seat and p == 0: continue
        if cur == seat and p == 0 and w_opp == 0: continue
        nh = hands[:cur] + (hands[cur] & ~(1 << c),) + hands[cur + 1:]
        nlo, nhi = after(lo, hi, c); nt = toks + bytes([c])
        nw_opp = w_opp if cur == seat else w_opp * p
        nw_all = w_all * p
        ng = (i, a) if cur == seat else g
        if nh[cur] == 0:
            if cur == seat:
                value[0] += nw_all
                if ng is None: root[0] += nw_opp
                else: term[ng] = term.get(ng, 0) + nw_opp
            continue
        walk(nh, dealt, nlo, nhi, True, (cur + 1) & 3, nt, nw_opp, nw_all, ng)

allc = (1 << N) - 1
cards = list(range(N))
seven = 1 << R7
deals = 0
for h0 in combinations([c for c in cards if c != R7], K - 1):
    H0 = seven | sum(1 << c for c in h0)
    rest = [c for c in cards if not H0 >> c & 1]
    for h1 in combinations(rest, K):
        H1 = sum(1 << c for c in h1)
        rest2 = [c for c in rest if not H1 >> c & 1]
        for h2 in combinations(rest2, K):
            H2 = sum(1 << c for c in h2); H3 = allc & ~H0 & ~H1 & ~H2
            deals += 1
            dealt = (H0, H1, H2, H3)
            walk(dealt, dealt, (-1,) * 4, (-1,) * 4, False, 0, b"", Fraction(1), Fraction(1), None)
cw = Fraction(1, deals)
# backward induction over the seat's infosets, deepest first
q = {}
order = sorted(parent, key=lambda i: -depth[i])
best = {}
for i in order:
    vals = [term.get((i, a), 0) + q.get((i, a), 0) for a in range(nact[i])]
    best[i] = max(vals)
    if parent[i] is None: root[0] += best[i]
    else: q[parent[i]] = q.get(parent[i], 0) + best[i]
br = root[0] * cw; val = value[0] * cw; gain = br - val
print(f"seat {seat}: deals {deals} value {float(val):.9f} best response {float(br):.9f} gain {gain} (= {float(gain):.3e})")
