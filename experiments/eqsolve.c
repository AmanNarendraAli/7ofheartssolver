/* Exact equilibrium computation and verification for small-deck Sevens.

   Deck: 4 suits x K ranks around the 7 (reduced_deck in seven_hearts.py), K cards each.
   The holder of the 7 of hearts plays it first, so who starts is public from move one
   and we fix the starter as seat 0 without loss of generality. Seats 0-3 are the four
   roles (starter, next, ...). Objective: first player out wins (payoff 1, others 0).

   Information set of player p = (p, p's dealt hand, full public history), so perfect
   recall holds. Only nodes with two or more legal cards are decisions.

   SYM=1 (environment) solves the game up to relabelling of the three non-heart suits:
   strategies are suit-symmetric, an infoset is stored once per relabelling class
   (suits are labelled in order of first appearance; unplayed suits by the player's
   cards in them), opening one of two suits that are interchangeable for the player
   is a single action that picks either with probability 1/2, and only one deal per
   relabelling class is traversed, weighted by its class size. Best responses against
   a symmetric profile are attained by symmetric strategies, so exploitability is
   exact for the real game. `expand` maps a symmetric strategy to the full game so
   this can be checked on K=3.

   usage:
     eqsolve K count
     eqsolve K solve OUT.strat [--iters N] [--method cfr|cfrplus|dcfr] [--seed S]
             [--threads T] [--every E] [--init A.strat] [--force F.txt] [--pin REF.strat] [--bonus REF.strat L]
             (a force line "ID -2" pins that infoset to REF's mixed strategy)
     eqsolve K br A.strat                     exact best response gain of every seat
     eqsolve K brd IN.strat|random OUT.strat [--force F.txt] [--rounds R] [--seed S]
     eqsolve K stats A.strat OUT.bin          per-infoset reach, counterfactual reach, action values
     eqsolve K dump OUT.dump                  infoset table (KEEP_HIST=1 adds a sample history)
     eqsolve K uniform OUT.strat
     eqsolve K expand SYM.dump SYM.strat OUT.strat   (SYM unset) symmetric strategy -> full game

   Strategy files hold one float per action in the deterministic discovery order, so any
   two runs with the same K and SYM index infosets identically.
*/
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef COMPACT
typedef float acc_t;
#else
typedef double acc_t;
#endif

#define MAXH 64
static int K, N, R7;
static int THREADS = 8;
static int SYM = 0;
static int CARDS = 0;   /* PAYOFF=cards: everyone scores minus the cards left in hand when someone goes out */

/* ---------- hashing ---------- */
static inline uint64_t mix1(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static inline uint64_t mix2(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

typedef struct {
    uint32_t hand[4];
    int8_t lo[4], hi[4];
    uint8_t cur, started, winner, len;  /* winner 255 while running */
    uint8_t depth[4];                    /* decisions taken so far by each player */
    uint8_t lab[4], nt;                  /* canonical suit labels (255 = untouched) */
    uint64_t h1, h2;                     /* raw history hash */
    uint64_t c1, c2;                     /* canonical history hash */
} St;

static inline uint32_t legal_mask(const St *s) {
    if (!s->started) return 1u << R7;
    uint32_t m = 0;
    for (int su = 0; su < 4; su++) {
        int b = su * K;
        if (s->lo[su] < 0) m |= 1u << (b + R7);
        else {
            if (s->lo[su] > 0) m |= 1u << (b + s->lo[su] - 1);
            if (s->hi[su] < K - 1) m |= 1u << (b + s->hi[su] + 1);
        }
    }
    return m;
}

static inline void push(St *s, int tok, int ctok) {
    s->h1 = mix1(s->h1 + (uint64_t)tok + 1);
    s->h2 = mix2(s->h2 ^ ((uint64_t)tok * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull));
    s->c1 = mix1(s->c1 + (uint64_t)ctok + 1);
    s->c2 = mix2(s->c2 ^ ((uint64_t)ctok * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull));
    s->len++;
}

static inline void play(St *s, int c) {
    int p = s->cur, su = c / K, r = c % K;
    s->hand[p] &= ~(1u << c);
    if (s->lab[su] == 255) s->lab[su] = ++s->nt;
    if (s->lo[su] < 0) s->lo[su] = s->hi[su] = (int8_t)r;
    else if (r == s->lo[su] - 1) s->lo[su] = (int8_t)r;
    else s->hi[su] = (int8_t)r;
    s->started = 1;
    push(s, c, s->lab[su] * K + r);
    if (!s->hand[p]) s->winner = (uint8_t)p;
    s->cur = (uint8_t)((p + 1) & 3);
}

static inline double pay(const St *s, int q) {
    return CARDS ? -(double)__builtin_popcount(s->hand[q]) : (double)(s->winner == q);
}

static inline void pass(St *s) { push(s, N, N); s->cur = (uint8_t)((s->cur + 1) & 3); }

/* Decision view: the real legal cards, the stored action each maps to, and the key. */
typedef struct {
    int n, nc;                 /* real legal cards, stored actions */
    uint8_t real[8], j[8];     /* real card, its action index */
    uint8_t ccard[8], mult[8]; /* stored action card (canonical labels) and how many real cards it covers */
    uint32_t hand;             /* dealt hand in stored labels */
    uint64_t k1, k2;
} View;

static inline void make_view(const St *s, int p, uint32_t dealt, uint32_t lm, View *v, int sym) {
    v->n = 0;
    for (int c = 0; c < N; c++) if (lm >> c & 1) v->real[v->n++] = (uint8_t)c;
    uint64_t a, b;
    if (!sym) {
        v->nc = v->n;
        for (int i = 0; i < v->n; i++) { v->j[i] = (uint8_t)i; v->ccard[i] = v->real[i]; v->mult[i] = 1; }
        v->hand = dealt; a = s->h1; b = s->h2;
    } else {
        uint32_t km = (1u << K) - 1;
        int lab[4], lead[4], un[3], nu = 0;
        for (int su = 0; su < 4; su++) lab[su] = s->lab[su];
        lab[0] = 0;
        for (int su = 1; su < 4; su++) if (s->lab[su] == 255) un[nu++] = su;
        /* untouched suits by the player's cards in them, descending; stable on ties */
        for (int i = 1; i < nu; i++)
            for (int k = i; k > 0 && ((dealt >> (un[k] * K)) & km) > ((dealt >> (un[k - 1] * K)) & km); k--) {
                int t = un[k]; un[k] = un[k - 1]; un[k - 1] = t;
            }
        for (int i = 0; i < nu; i++) {
            lab[un[i]] = s->nt + 1 + i;
            lead[un[i]] = lab[un[i]];
            if (i > 0 && ((dealt >> (un[i] * K)) & km) == ((dealt >> (un[i - 1] * K)) & km)) lead[un[i]] = lead[un[i - 1]];
        }
        uint32_t h = 0;
        for (int su = 0; su < 4; su++) h |= ((dealt >> (su * K)) & km) << (lab[su] * K);
        v->hand = h;
        v->nc = 0;
        uint8_t cc[8];
        for (int i = 0; i < v->n; i++) {
            int c = v->real[i], su = c / K, r = c % K;
            int L = (s->lab[su] == 255 && su) ? lead[su] : lab[su];
            cc[i] = (uint8_t)(L * K + r);
            int k;
            for (k = 0; k < v->nc; k++) if (v->ccard[k] == cc[i]) break;
            if (k == v->nc) { v->ccard[v->nc] = cc[i]; v->mult[v->nc] = 0; v->nc++; }
            v->mult[k]++;
        }
        /* stored actions in ascending canonical card order */
        for (int i = 1; i < v->nc; i++)
            for (int k = i; k > 0 && v->ccard[k] < v->ccard[k - 1]; k--) {
                uint8_t t = v->ccard[k]; v->ccard[k] = v->ccard[k - 1]; v->ccard[k - 1] = t;
                t = v->mult[k]; v->mult[k] = v->mult[k - 1]; v->mult[k - 1] = t;
            }
        for (int i = 0; i < v->n; i++)
            for (int k = 0; k < v->nc; k++) if (v->ccard[k] == cc[i]) { v->j[i] = (uint8_t)k; break; }
        a = s->c1; b = s->c2;
    }
    v->k1 = mix1(a ^ ((((uint64_t)p) << 40) | v->hand));
    v->k2 = mix2(b + (((uint64_t)v->hand << 3) | (uint64_t)p) * 0xD6E8FEB86659FD93ull);
    if (v->k1 == 0) v->k1 = 1;
}

/* ---------- infoset table ---------- */
typedef struct { uint64_t k1; uint32_t chk; int32_t id; } Slot;
static Slot *HT; static uint64_t HCAP;
static int64_t NI = 0, NA = 0, CAPI = 0, CAPA = 0;
static uint32_t *I_off; static uint8_t *I_player, *I_nact, *I_depth; static uint32_t *I_hand;
static uint8_t *I_sym;      /* raw mode: bit a set if action a is a suit-swap image of a lower action */
static uint8_t *A_card, *A_mult;
static uint8_t *I_hist; static int KEEP_HIST = 0;
static int EXPAND = 0;      /* raw mode: also record each infoset's symmetric key and action map */
static uint64_t *I_ck1, *I_ck2; static uint8_t *A_cj, *A_cm;

static inline uint64_t slot_of(uint64_t k1) { return (uint64_t)(((unsigned __int128)k1 * HCAP) >> 64); }
static void ht_alloc(uint64_t cap) {
    HCAP = cap;
    HT = calloc(cap, sizeof(Slot));
    if (!HT) { fprintf(stderr, "out of memory (hash)\n"); exit(1); }
}
static inline int32_t ht_find(uint64_t k1, uint64_t k2) {
    uint64_t i = slot_of(k1); uint32_t chk = (uint32_t)k2;
    for (;;) {
        if (HT[i].k1 == 0) return -1;
        if (HT[i].k1 == k1 && HT[i].chk == chk) return HT[i].id;
        if (++i == HCAP) i = 0;
    }
}
static void ht_put(uint64_t k1, uint64_t k2, int32_t v) {
    uint64_t i = slot_of(k1);
    while (HT[i].k1) if (++i == HCAP) i = 0;
    HT[i].k1 = k1; HT[i].chk = (uint32_t)k2; HT[i].id = v;
}
static void ht_grow(void) {
    Slot *o = HT; uint64_t oc = HCAP;
    ht_alloc(oc * 2);
    for (uint64_t i = 0; i < oc; i++) if (o[i].k1) {
        uint64_t j = slot_of(o[i].k1);
        while (HT[j].k1) if (++j == HCAP) j = 0;
        HT[j] = o[i];
    }
    free(o);
}
static void *grow(void *p, int64_t n, size_t sz) {
    void *q = realloc(p, (size_t)n * sz);
    if (!q) { fprintf(stderr, "out of memory\n"); exit(1); }
    return q;
}
static void grow_infosets(void) {
    CAPI = CAPI ? CAPI * 2 : (getenv("NI_HINT") ? atoll(getenv("NI_HINT")) : 1 << 16);
    I_off = grow(I_off, CAPI, 4); I_player = grow(I_player, CAPI, 1);
    I_nact = grow(I_nact, CAPI, 1); I_depth = grow(I_depth, CAPI, 1);
    I_hand = grow(I_hand, CAPI, 4); I_sym = grow(I_sym, CAPI, 1);
    if (KEEP_HIST) I_hist = grow(I_hist, CAPI, MAXH);
    if (EXPAND) { I_ck1 = grow(I_ck1, CAPI, 8); I_ck2 = grow(I_ck2, CAPI, 8); }
}
static void grow_actions(void) {
    CAPA = CAPA ? CAPA * 2 : (getenv("NA_HINT") ? atoll(getenv("NA_HINT")) : 1 << 18);
    A_card = grow(A_card, CAPA, 1); A_mult = grow(A_mult, CAPA, 1);
    if (EXPAND) { A_cj = grow(A_cj, CAPA, 1); A_cm = grow(A_cm, CAPA, 1); }
}

/* ---------- deals: seat 0 holds the 7 of hearts ---------- */
static int NC0;                 /* hands for seat 0 */
static uint32_t *H0;            /* seat-0 hands */
static double CW;               /* 1 / number of deals */
static int64_t NDEALS;
static __thread double DW;      /* chance weight of the deal being traversed */
static const int PERM[6][4] = {{0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1}};

static int choose(int n, int k) {
    if (k < 0 || k > n) return 0;
    double r = 1; for (int i = 1; i <= k; i++) r = r * (n - k + i) / i;
    return (int)(r + 0.5);
}
static int subsets(uint32_t mask, int k, uint32_t *out) {
    int bits[32], m = 0, n = 0;
    for (int c = 0; c < N; c++) if (mask >> c & 1) bits[m++] = c;
    int idx[16];
    for (int i = 0; i < k; i++) idx[i] = i;
    for (;;) {
        uint32_t h = 0; for (int i = 0; i < k; i++) h |= 1u << bits[idx[i]];
        out[n++] = h;
        int i = k - 1;
        while (i >= 0 && idx[i] == m - k + i) i--;
        if (i < 0) break;
        idx[i]++;
        for (int j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
    }
    return n;
}
static inline uint32_t perm_hand(uint32_t h, int q) {
    uint32_t o = 0, km = (1u << K) - 1;
    for (int su = 0; su < 4; su++) o |= ((h >> (su * K)) & km) << (PERM[q][su] * K);
    return o;
}
/* 0 if the deal is not the smallest of its relabelling class, else the class size */
static int orbit(const uint32_t H[4]) {
    uint32_t img[6][4]; int distinct = 0;
    for (int q = 0; q < 6; q++) {
        for (int p = 0; p < 4; p++) img[q][p] = perm_hand(H[p], q);
        int cmp = 0;
        for (int p = 0; p < 4 && !cmp; p++) cmp = (img[q][p] < H[p]) ? -1 : (img[q][p] > H[p]);
        if (cmp < 0) return 0;
        int dup = 0;
        for (int r = 0; r < q && !dup; r++) dup = !memcmp(img[r], img[q], sizeof img[q]);
        distinct += !dup;
    }
    return distinct;
}
static void setup(int k) {
    K = k; N = 4 * K; R7 = (K - 1) / 2;
    uint32_t all = (N == 32) ? 0xffffffffu : ((1u << N) - 1);
    uint32_t rest = all & ~(1u << R7);
    uint32_t *tmp = malloc(sizeof(uint32_t) * choose(N - 1, K - 1));
    NC0 = subsets(rest, K - 1, tmp);
    H0 = malloc(sizeof(uint32_t) * NC0);
    for (int i = 0; i < NC0; i++) H0[i] = tmp[i] | (1u << R7);
    free(tmp);
    NDEALS = (int64_t)NC0 * choose(N - K, K) * choose(N - 2 * K, K);
    CW = 1.0 / (double)NDEALS;
}
static St root_state(const uint32_t h[4]) {
    St s; memset(&s, 0, sizeof s);
    for (int p = 0; p < 4; p++) s.hand[p] = h[p];
    for (int su = 0; su < 4; su++) { s.lo[su] = s.hi[su] = -1; s.lab[su] = 255; }
    s.lab[0] = 0;
    s.winner = 255; s.h1 = s.c1 = 0x1234; s.h2 = s.c2 = 0x5678;
    return s;
}
#define FOR_DEALS(i0, H)                                                                  \
    uint32_t all_ = (N == 32) ? 0xffffffffu : ((1u << N) - 1);                              \
    uint32_t H[4]; H[0] = H0[i0];                                                         \
    int n1_ = choose(N - K, K), n2_ = choose(N - 2 * K, K);                                \
    uint32_t *s1_ = malloc(4 * n1_), *s2_ = malloc(4 * n2_);                                \
    subsets(all_ & ~H[0], K, s1_);                                                         \
    for (int a_ = 0; a_ < n1_; a_++) {                                                     \
        H[1] = s1_[a_];                                                                    \
        subsets(all_ & ~H[0] & ~H[1], K, s2_);                                             \
        for (int b_ = 0; b_ < n2_; b_++) {                                                 \
            H[2] = s2_[b_]; H[3] = all_ & ~H[0] & ~H[1] & ~H[2];                           \
            if (SYM) { int o_ = orbit(H); if (!o_) continue; DW = CW * o_; } else DW = CW;
#define END_DEALS }} free(s1_); free(s2_);

/* ---------- discovery ---------- */
static int64_t NODES = 0, DECISIONS = 0, TRAVERSED = 0;
static int MAXLEN = 0;
static uint8_t hist[MAXH];

static void discover(St *s, const uint32_t *dealt) {
    NODES++;
    if (s->len > MAXLEN) MAXLEN = s->len;
    if (s->winner != 255) return;
    int p = s->cur;
    uint32_t lm = legal_mask(s) & s->hand[p];
    if (!lm) { St c = *s; hist[s->len] = (uint8_t)N; pass(&c); discover(&c, dealt); return; }
    if (lm & (lm - 1)) {
        DECISIONS++;
        View v; make_view(s, p, dealt[p], lm, &v, SYM);
        int32_t id = ht_find(v.k1, v.k2);
        if (id < 0) {
            if (NI >= CAPI) grow_infosets();
            while (NA + v.nc > CAPA) grow_actions();
            if ((double)NI >= 0.8 * (double)HCAP) ht_grow();
            id = (int32_t)NI++;
            ht_put(v.k1, v.k2, id);
            I_off[id] = (uint32_t)NA; I_player[id] = (uint8_t)p; I_nact[id] = (uint8_t)v.nc;
            I_depth[id] = s->depth[p]; I_hand[id] = v.hand;
            for (int a = 0; a < v.nc; a++) { A_card[NA + a] = v.ccard[a]; A_mult[NA + a] = v.mult[a]; }
            NA += v.nc;
            uint8_t sym = 0;
            if (!SYM) {   /* two untouched non-heart suits with the same ranks in hand */
                uint32_t touched = 0;
                for (int i = 0; i < s->len; i++) if (hist[i] < N) touched |= 1u << (hist[i] / K);
                for (int x = 0; x < v.nc; x++) {
                    int cx = v.ccard[x], sx = cx / K;
                    for (int y = 0; y < x; y++) {
                        int cy = v.ccard[y], sy = cy / K;
                        if (cx % K != R7 || cy % K != R7 || sx == 0 || sy == 0) continue;
                        if ((touched >> sx & 1) || (touched >> sy & 1)) continue;
                        if (((s->hand[p] >> (sx * K)) & ((1u << K) - 1)) == ((s->hand[p] >> (sy * K)) & ((1u << K) - 1)))
                            sym |= (uint8_t)(1u << x);
                    }
                }
            }
            I_sym[id] = sym;
            if (KEEP_HIST) { memset(I_hist + (size_t)id * MAXH, 255, MAXH); memcpy(I_hist + (size_t)id * MAXH, hist, s->len); }
            if (EXPAND) {
                View w; make_view(s, p, dealt[p], lm, &w, 1);
                I_ck1[id] = w.k1; I_ck2[id] = w.k2;
                for (int a = 0; a < v.n; a++) { A_cj[I_off[id] + a] = w.j[a]; A_cm[I_off[id] + a] = w.mult[w.j[a]]; }
            }
        } else {
            int bad = I_player[id] != p || I_nact[id] != v.nc || I_depth[id] != s->depth[p];
            for (int a = 0; a < v.nc && !bad; a++) bad = A_card[I_off[id] + a] != v.ccard[a] || A_mult[I_off[id] + a] != v.mult[a];
            if (bad) { fprintf(stderr, "infoset inconsistency at %d\n", id); exit(2); }
        }
        for (int a = 0; a < v.n; a++) {
            St ch = *s; ch.depth[p]++; hist[s->len] = v.real[a]; play(&ch, v.real[a]); discover(&ch, dealt);
        }
        return;
    }
    int c = __builtin_ctz(lm);
    St ch = *s; hist[s->len] = (uint8_t)c; play(&ch, c); discover(&ch, dealt);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static void build_table(int verbose) {
    ht_alloc(getenv("HCAP") ? atoll(getenv("HCAP")) : 1 << 20);
    double t0 = now();
    for (int i0 = 0; i0 < NC0; i0++) {
        FOR_DEALS(i0, H)
            TRAVERSED++;
            St s = root_state(H); discover(&s, H);
        END_DEALS
    }
    if (verbose)
        printf("K=%d sym=%d deals=%lld traversed=%lld infosets=%lld actions=%lld nodes=%lld decisions=%lld maxlen=%d (%.1fs)\n",
               K, SYM, (long long)NDEALS, (long long)TRAVERSED, (long long)NI, (long long)NA, (long long)NODES,
               (long long)DECISIONS, MAXLEN, now() - t0);
    fflush(stdout);
}

/* ---------- strategy arrays ---------- */
static acc_t *R; static _Atomic acc_t *AVG; static _Atomic acc_t *DEL;
static float *S;          /* current strategy, read-only during an iteration */
static int8_t *FORCE;     /* per infoset: -1 free, -2 pinned to PIN_REF, else forced action */
static float *PIN_REF;    /* --pin: mixed strategy that infosets forced with action -2 copy */
static float *BONUS_REF; static double BONUS = 0;
static double WAVG = 1;   /* weight of this iteration in the average strategy */

static inline void atomic_add(_Atomic acc_t *x, acc_t v) {
    acc_t old = atomic_load_explicit(x, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(x, &old, old + v, memory_order_relaxed, memory_order_relaxed)) {}
}
static inline void atomic_addd(_Atomic double *x, double v) {
    double old = atomic_load_explicit(x, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(x, &old, old + v, memory_order_relaxed, memory_order_relaxed)) {}
}

static inline int32_t lookup(const St *s, uint32_t dealt, int p, uint32_t lm, View *v) {
    make_view(s, p, dealt, lm, v, SYM);
    int32_t id = ht_find(v->k1, v->k2);
    if (id < 0) { fprintf(stderr, "unknown infoset\n"); exit(3); }
    return id;
}

/* simultaneous-update CFR traversal: r = own reach of each player; returns utilities */
static void cfr(const St *s, const uint32_t *dealt, const double r[4], double u[4]) {
    if (s->winner != 255) { for (int q = 0; q < 4; q++) u[q] = pay(s, q); return; }
    int p = s->cur;
    uint32_t lm = legal_mask(s) & s->hand[p];
    if (!lm) { St c = *s; pass(&c); cfr(&c, dealt, r, u); return; }
    if (!(lm & (lm - 1))) { St c = *s; play(&c, __builtin_ctz(lm)); cfr(&c, dealt, r, u); return; }
    View v; int32_t id = lookup(s, dealt[p], p, lm, &v);
    uint32_t off = I_off[id];
    double val[8][4]; double rr[4] = {r[0], r[1], r[2], r[3]};
    u[0] = u[1] = u[2] = u[3] = 0;
    for (int a = 0; a < v.n; a++) {
        double pa = (double)S[off + v.j[a]] / v.mult[v.j[a]];
        St c = *s; play(&c, v.real[a]);
        rr[p] = r[p] * pa;
        cfr(&c, dealt, rr, val[a]);
        for (int q = 0; q < 4; q++) u[q] += pa * val[a][q];
    }
    if (FORCE && FORCE[id] != -1) return;   /* forced and pinned infosets keep no regrets */
    double opp = DW;
    for (int q = 0; q < 4; q++) if (q != p) opp *= r[q];
    if (opp > 0) {
        double vj[8] = {0};
        for (int a = 0; a < v.n; a++) vj[v.j[a]] += val[a][p] / v.mult[v.j[a]];
        for (int j = 0; j < v.nc; j++) {
            double g = vj[j] - u[p];
            if (BONUS > 0) g += BONUS * (1.0 - BONUS_REF[off + j]);
            atomic_add(&DEL[off + j], (acc_t)(opp * g));
        }
    }
    if (r[p] > 0) for (int j = 0; j < v.nc; j++) atomic_add(&AVG[off + j], (acc_t)(WAVG * r[p] * S[off + j]));
}

/* ---------- evaluation and best response ---------- */
static _Atomic double ROOTU[4];
static _Atomic double *PREACH;     /* per infoset: probability it occurs in play under P */
static void evaluate(const St *s, const uint32_t *dealt, const float *P, double w) {
    if (s->winner != 255) { for (int q = 0; q < 4; q++) if (pay(s, q) != 0) atomic_addd(&ROOTU[q], w * pay(s, q)); return; }
    int p = s->cur;
    uint32_t lm = legal_mask(s) & s->hand[p];
    if (!lm) { St c = *s; pass(&c); evaluate(&c, dealt, P, w); return; }
    if (!(lm & (lm - 1))) { St c = *s; play(&c, __builtin_ctz(lm)); evaluate(&c, dealt, P, w); return; }
    View v; int32_t id = lookup(s, dealt[p], p, lm, &v);
    if (PREACH) atomic_addd(&PREACH[id], w);
    uint32_t off = I_off[id];
    for (int a = 0; a < v.n; a++) {
        double pa = (double)P[off + v.j[a]] / v.mult[v.j[a]];
        if (pa <= 0) continue;
        St c = *s; play(&c, v.real[a]); evaluate(&c, dealt, P, w * pa);
    }
}

static int BRP;                         /* the best-responding seat */
static _Atomic acc_t *TERM;             /* per action of BRP: win mass before BRP's next decision */
static _Atomic acc_t *CFREACH;          /* per infoset of BRP: counterfactual reach */
static _Atomic int32_t *PARENT;         /* per infoset: parent action, -1 root, -2 unset */
static _Atomic double BRROOT;
static void br(const St *s, const uint32_t *dealt, const float *P, double opp, int32_t g) {
    if (s->winner != 255) {
        double u = pay(s, BRP);
        if (u != 0) { if (g >= 0) atomic_add(&TERM[g], (acc_t)(opp * u)); else atomic_addd(&BRROOT, opp * u); }
        return;
    }
    int p = s->cur;
    uint32_t lm = legal_mask(s) & s->hand[p];
    if (!lm) { St c = *s; pass(&c); br(&c, dealt, P, opp, g); return; }
    if (!(lm & (lm - 1))) { St c = *s; play(&c, __builtin_ctz(lm)); br(&c, dealt, P, opp, g); return; }
    View v; int32_t id = lookup(s, dealt[p], p, lm, &v);
    uint32_t off = I_off[id];
    if (p == BRP) {
        int32_t expect = -2;
        if (!atomic_compare_exchange_strong(&PARENT[id], &expect, g) && expect != g) {
            fprintf(stderr, "perfect recall violated at %d\n", id); exit(4);
        }
        atomic_add(&CFREACH[id], (acc_t)opp);
        for (int a = 0; a < v.n; a++) {
            St c = *s; play(&c, v.real[a]);
            br(&c, dealt, P, opp / v.mult[v.j[a]], (int32_t)(off + v.j[a]));
        }
    } else {
        for (int a = 0; a < v.n; a++) {
            double pa = (double)P[off + v.j[a]] / v.mult[v.j[a]];
            if (pa <= 0) continue;
            St c = *s; play(&c, v.real[a]); br(&c, dealt, P, opp * pa, g);
        }
    }
}

/* ---------- threads ---------- */
static int JOBMODE; static const float *JOBP; static _Atomic int NEXT;
static void *worker(void *arg) {
    (void)arg;
    for (;;) {
        int i0 = atomic_fetch_add(&NEXT, 1);
        if (i0 >= NC0) break;
        FOR_DEALS(i0, H)
            St s = root_state(H);
            if (JOBMODE == 0) { double u[4]; double r[4] = {1, 1, 1, 1}; cfr(&s, H, r, u); }
            else if (JOBMODE == 1) evaluate(&s, H, JOBP, DW);
            else br(&s, H, JOBP, DW, -1);
        END_DEALS
    }
    return NULL;
}
static void run(int mode, const float *P) {
    JOBMODE = mode; JOBP = P; atomic_store(&NEXT, 0);
    pthread_t th[64];
    for (int t = 0; t < THREADS; t++) pthread_create(&th[t], NULL, worker, NULL);
    for (int t = 0; t < THREADS; t++) pthread_join(th[t], NULL);
}

static void values(const float *P, double out[4]) {
    for (int q = 0; q < 4; q++) atomic_store(&ROOTU[q], 0);
    run(1, P);
    for (int q = 0; q < 4; q++) out[q] = atomic_load(&ROOTU[q]);
}

static acc_t *QBR;   /* per action: value of the action with best responses afterwards (unnormalised) */
static double best_response(int p, const float *P) {
    BRP = p;
    for (int64_t a = 0; a < NA; a++) { atomic_store(&TERM[a], 0); QBR[a] = 0; }
    for (int64_t i = 0; i < NI; i++) { atomic_store(&CFREACH[i], 0); atomic_store(&PARENT[i], -2); }
    atomic_store(&BRROOT, 0);
    run(2, P);
    int maxd = 0; for (int64_t i = 0; i < NI; i++) if (I_player[i] == p && I_depth[i] > maxd) maxd = I_depth[i];
    double total = atomic_load(&BRROOT);
    for (int d = maxd; d >= 0; d--)
        for (int64_t i = 0; i < NI; i++) {
            if (I_player[i] != p || I_depth[i] != d) continue;
            int32_t par = atomic_load(&PARENT[i]);
            if (par == -2) continue;   /* never reached */
            double best = -1e300;
            for (int a = 0; a < I_nact[i]; a++) {
                QBR[I_off[i] + a] += atomic_load(&TERM[I_off[i] + a]);
                if (QBR[I_off[i] + a] > best) best = QBR[I_off[i] + a];
            }
            if (par >= 0) QBR[par] += (acc_t)best; else total += best;
        }
    return total;
}

static void alloc_br(void) {
    if (!TERM) TERM = calloc(NA, sizeof(acc_t));
    QBR = calloc(NA, sizeof(acc_t));
    CFREACH = calloc(NI, sizeof(acc_t)); PARENT = calloc(NI, sizeof(int32_t));
    if (!TERM || !QBR || !CFREACH || !PARENT) { fprintf(stderr, "out of memory (br)\n"); exit(1); }
}

static double exploitability(const float *P, double gains[4], double vals[4]) {
    values(P, vals);
    double conv = 0;
    for (int p = 0; p < 4; p++) { gains[p] = best_response(p, P) - vals[p]; conv += gains[p]; }
    return conv;
}

/* ---------- strategy files ---------- */
static void save_strategy(const char *path, const float *P) {
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    int64_t hdr[3] = {K + 100 * SYM, NI, NA};
    fwrite(hdr, 8, 3, f); fwrite(P, 4, NA, f); fclose(f);
    rename(tmp, path);
}
static float *load_strategy_as(const char *path, int64_t k, int64_t ni, int64_t na) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    int64_t hdr[3];
    if (fread(hdr, 8, 3, f) != 3 || hdr[0] != k || hdr[1] != ni || hdr[2] != na) { fprintf(stderr, "bad strategy %s\n", path); exit(1); }
    float *P = malloc(4 * na);
    if (fread(P, 4, na, f) != (size_t)na) { fprintf(stderr, "short strategy %s\n", path); exit(1); }
    fclose(f);
    return P;
}
static float *load_strategy(const char *path) { return load_strategy_as(path, K + 100 * SYM, NI, NA); }

static void average_strategy(float *out) {
    for (int64_t i = 0; i < NI; i++) {
        uint32_t off = I_off[i]; int na = I_nact[i]; double t = 0;
        if (FORCE && FORCE[i] >= 0) { for (int a = 0; a < na; a++) out[off + a] = (a == FORCE[i]); continue; }
        if (FORCE && FORCE[i] == -2) { for (int a = 0; a < na; a++) out[off + a] = PIN_REF[off + a]; continue; }
        for (int a = 0; a < na; a++) t += AVG[off + a];
        for (int a = 0; a < na; a++) out[off + a] = t > 0 ? (float)(AVG[off + a] / t) : 1.0f / na;
    }
}
static void regret_match(void) {
    for (int64_t i = 0; i < NI; i++) {
        uint32_t off = I_off[i]; int na = I_nact[i]; double t = 0;
        if (FORCE && FORCE[i] >= 0) { for (int a = 0; a < na; a++) S[off + a] = (a == FORCE[i]); continue; }
        if (FORCE && FORCE[i] == -2) { for (int a = 0; a < na; a++) S[off + a] = PIN_REF[off + a]; continue; }
        for (int a = 0; a < na; a++) t += R[off + a] > 0 ? R[off + a] : 0;
        for (int a = 0; a < na; a++) S[off + a] = t > 0 ? (float)((R[off + a] > 0 ? R[off + a] : 0) / t) : 1.0f / na;
    }
}

static uint64_t rng_state;
static double urand(void) { rng_state = mix1(rng_state); return (rng_state >> 11) * (1.0 / 9007199254740992.0); }

static const char *arg_str(int argc, char **argv, const char *name, const char *def) {
    for (int i = 0; i < argc - 1; i++) if (!strcmp(argv[i], name)) return argv[i + 1];
    return def;
}

static void report(const char *tag, int it, const float *P, double t0) {
    double g[4], v[4];
    double conv = exploitability(P, g, v);
    printf("%s iter %d  values %.6f %.6f %.6f %.6f  gains %.2e %.2e %.2e %.2e  nashconv %.3e  (%.0fs)\n",
           tag, it, v[0], v[1], v[2], v[3], g[0], g[1], g[2], g[3], conv, now() - t0);
    fflush(stdout);
}

static void read_force(const char *path, float *P) {
    FORCE = malloc(NI); memset(FORCE, -1, NI);
    FILE *f = fopen(path, "r"); long id; int a, nf = 0;
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    while (fscanf(f, "%ld %d", &id, &a) == 2) {
        FORCE[id] = (int8_t)a; nf++;
        if (a == -2 && !PIN_REF) { fprintf(stderr, "force file pins infosets (-2) but no --pin given\n"); exit(1); }
        if (P) for (int b = 0; b < I_nact[id]; b++) P[I_off[id] + b] = a == -2 ? PIN_REF[I_off[id] + b] : (b == a);
    }
    fclose(f);
    printf("forcing %d infosets\n", nf);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "see header for usage\n"); return 1; }
    setup(atoi(argv[1]));
    THREADS = atoi(arg_str(argc, argv, "--threads", "8"));
    SYM = getenv("SYM") && atoi(getenv("SYM"));
    CARDS = getenv("PAYOFF") && !strcmp(getenv("PAYOFF"), "cards");
    KEEP_HIST = getenv("KEEP_HIST") != NULL;
    const char *cmd = argv[2];
    EXPAND = !strcmp(cmd, "expand");
    if (EXPAND && SYM) { fprintf(stderr, "expand runs on the full game (SYM unset)\n"); return 1; }
    build_table(1);
    if (!strcmp(cmd, "count")) return 0;

    if (!strcmp(cmd, "dump")) {
        FILE *f = fopen(argv[3], "wb");
        int64_t hdr[3] = {K + 100 * SYM, NI, NA};
        fwrite(hdr, 8, 3, f);
        fwrite(I_player, 1, NI, f); fwrite(I_depth, 1, NI, f); fwrite(I_nact, 1, NI, f);
        fwrite(I_hand, 4, NI, f); fwrite(I_sym, 1, NI, f); fwrite(I_off, 4, NI, f);
        fwrite(A_card, 1, NA, f); fwrite(A_mult, 1, NA, f);
        uint64_t *k1 = calloc(NI, 8), *k2 = calloc(NI, 8);
        for (uint64_t i = 0; i < HCAP; i++) if (HT[i].k1) { k1[HT[i].id] = HT[i].k1; k2[HT[i].id] = HT[i].chk; }
        fwrite(k1, 8, NI, f); fwrite(k2, 8, NI, f);
        if (KEEP_HIST) fwrite(I_hist, MAXH, NI, f);
        fclose(f);
        return 0;
    }
    if (!strcmp(cmd, "expand")) {
        /* read the symmetric table's keys and offsets, then map every full-game infoset to it */
        FILE *f = fopen(argv[3], "rb");
        int64_t hdr[3];
        if (!f || fread(hdr, 8, 3, f) != 3 || hdr[0] != K + 100) { fprintf(stderr, "bad symmetric dump\n"); return 1; }
        int64_t ni = hdr[1], na = hdr[2];
        uint8_t *skip = malloc(ni * 8 + na * 2);
        if (fread(skip, 1, ni * 8, f) != (size_t)(ni * 8)) return 1;           /* player depth nact hand(4) sym */
        uint32_t *off = malloc(4 * ni);
        if (fread(off, 4, ni, f) != (size_t)ni || fread(skip, 1, na * 2, f) != (size_t)(na * 2)) return 1;
        uint64_t *k1 = malloc(8 * ni), *k2 = malloc(8 * ni);
        if (fread(k1, 8, ni, f) != (size_t)ni || fread(k2, 8, ni, f) != (size_t)ni) return 1;
        fclose(f);
        float *Ps = load_strategy_as(argv[4], K + 100, ni, na);
        Slot *raw = HT; uint64_t rawcap = HCAP;
        ht_alloc((uint64_t)ni * 2 + 1);
        for (int64_t i = 0; i < ni; i++) ht_put(k1[i], k2[i], (int32_t)i);
        float *P = malloc(4 * NA);
        for (int64_t i = 0; i < NI; i++) {
            int32_t c = ht_find(I_ck1[i], I_ck2[i]);
            if (c < 0) { fprintf(stderr, "infoset %lld has no symmetric image\n", (long long)i); return 1; }
            for (int a = 0; a < I_nact[i]; a++) P[I_off[i] + a] = Ps[off[c] + A_cj[I_off[i] + a]] / A_cm[I_off[i] + a];
        }
        HT = raw; HCAP = rawcap;
        save_strategy(argv[5], P);
        alloc_br();
        report("expanded", 0, P, now());
        return 0;
    }

    alloc_br();
    if (!strcmp(cmd, "uniform")) {
        float *P = malloc(4 * NA);
        for (int64_t i = 0; i < NI; i++) {   /* uniform over real cards */
            int tot = 0; for (int a = 0; a < I_nact[i]; a++) tot += A_mult[I_off[i] + a];
            for (int a = 0; a < I_nact[i]; a++) P[I_off[i] + a] = (float)A_mult[I_off[i] + a] / tot;
        }
        save_strategy(argv[3], P);
        report("uniform", 0, P, now());
        return 0;
    }
    if (!strcmp(cmd, "br")) {
        float *P = load_strategy(argv[3]);
        report("br", 0, P, now());
        return 0;
    }
    if (!strcmp(cmd, "stats")) {
        float *P = load_strategy(argv[3]);
        PREACH = calloc(NI, sizeof(double));
        double v[4]; values(P, v);
        double *cf = calloc(NI, 8), *q = calloc(NA, 8), brv[4];
        for (int p = 0; p < 4; p++) {
            brv[p] = best_response(p, P);
            for (int64_t i = 0; i < NI; i++) if (I_player[i] == p) {
                cf[i] = atomic_load(&CFREACH[i]);
                for (int a = 0; a < I_nact[i]; a++) q[I_off[i] + a] = QBR[I_off[i] + a];
            }
        }
        printf("values %.6f %.6f %.6f %.6f  br %.6f %.6f %.6f %.6f\n", v[0], v[1], v[2], v[3], brv[0], brv[1], brv[2], brv[3]);
        FILE *f = fopen(argv[4], "wb");
        int64_t hdr[3] = {K + 100 * SYM, NI, NA};
        fwrite(hdr, 8, 3, f);
        double *pr = malloc(8 * NI); for (int64_t i = 0; i < NI; i++) pr[i] = atomic_load(&PREACH[i]);
        fwrite(pr, 8, NI, f); fwrite(cf, 8, NI, f); fwrite(q, 8, NA, f);
        fclose(f);
        return 0;
    }
    if (!strcmp(cmd, "brd")) {
        float *P = malloc(4 * NA);
        rng_state = (uint64_t)atoll(arg_str(argc, argv, "--seed", "1")) * 104729 + 3;
        if (!strcmp(argv[3], "random")) {
            for (int64_t i = 0; i < NI; i++) {
                int pick = (int)(urand() * I_nact[i]);
                for (int a = 0; a < I_nact[i]; a++) P[I_off[i] + a] = (a == pick);
            }
        } else {
            float *Q = load_strategy(argv[3]);
            for (int64_t i = 0; i < NI; i++) {
                int b = 0;
                for (int a = 1; a < I_nact[i]; a++) if (Q[I_off[i] + a] > Q[I_off[i] + b]) b = a;
                for (int a = 0; a < I_nact[i]; a++) P[I_off[i] + a] = (a == b);
            }
            free(Q);
        }
        const char *pin = arg_str(argc, argv, "--pin", NULL);
        if (pin) PIN_REF = load_strategy(pin);
        const char *force = arg_str(argc, argv, "--force", NULL);
        if (force) read_force(force, P);
        int rounds = atoi(arg_str(argc, argv, "--rounds", "200"));
        const char *tc = arg_str(argc, argv, "--tie", "keep");
        int tie = !strcmp(tc, "low") ? -1 : !strcmp(tc, "high") ? 1 : 0;
        double t0 = now();
        for (int rd = 1; rd <= rounds; rd++) {
            int changed = 0; double v[4], gains[4];
            for (int p = 0; p < 4; p++) {
                values(P, v);
                double b = best_response(p, P);
                gains[p] = b - v[p];
                for (int64_t i = 0; i < NI; i++) {
                    if (I_player[i] != p || atomic_load(&PARENT[i]) == -2) continue;
                    if (FORCE && FORCE[i] != -1) continue;
                    uint32_t off = I_off[i]; int na = I_nact[i], cur = 0, best = 0;
                    for (int a = 0; a < na; a++) { if (P[off + a] > 0.5f) cur = a; if (QBR[off + a] > QBR[off + best]) best = a; }
                    double tol = 1e-9 * atomic_load(&CFREACH[i]) + 1e-300;
                    if (tie) {   /* tie convention: among the best moves, the lowest (or highest) card */
                        int pick = -1;
                        for (int a = 0; a < na; a++) if (QBR[off + a] >= QBR[off + best] - tol) { if (pick < 0 || tie > 0) pick = a; }
                        if (tie < 0) { for (int a = 0; a < na; a++) if (QBR[off + a] >= QBR[off + best] - tol) { pick = a; break; } }
                        if (pick != cur && QBR[off + pick] >= QBR[off + cur] - tol && !(QBR[off + cur] >= QBR[off + best] - tol && pick == cur)) best = pick;
                        else best = cur;
                        if (best != cur) { for (int a = 0; a < na; a++) P[off + a] = (a == best); changed++; }
                        continue;
                    }
                    if (QBR[off + best] > QBR[off + cur] + tol) {
                        for (int a = 0; a < na; a++) P[off + a] = (a == best);
                        changed++;
                        if (getenv("BRD_TRACE") && rd > rounds - 2)
                            printf("switch round %d seat %d infoset %lld %d->%d gain %.3e reach %.3e\n", rd, p, (long long)i, cur, best,
                                   (double)(QBR[off + best] - QBR[off + cur]), (double)atomic_load(&CFREACH[i]));
                    }
                }
            }
            printf("round %d  gains %.3e %.3e %.3e %.3e  switched %d  (%.0fs)\n", rd, gains[0], gains[1], gains[2], gains[3], changed, now() - t0);
            fflush(stdout);
            if (!changed) break;
        }
        save_strategy(argv[4], P);
        report("final", 0, P, t0);
        return 0;
    }
    if (!strcmp(cmd, "solve")) {
        const char *out = argv[3];
        int iters = atoi(arg_str(argc, argv, "--iters", "1000"));
        int every = atoi(arg_str(argc, argv, "--every", "100"));
        const char *method = arg_str(argc, argv, "--method", "dcfr");
        int seed = atoi(arg_str(argc, argv, "--seed", "0"));
        rng_state = (uint64_t)seed * 7919 + 17;
        R = calloc(NA, sizeof(acc_t)); AVG = calloc(NA, sizeof(acc_t)); DEL = TERM; S = malloc(4 * NA);
        float *P = malloc(4 * NA);
        if (!R || !AVG || !S || !P) { fprintf(stderr, "out of memory (solve)\n"); return 1; }
        if (seed > 0)   /* random starting regrets: a random start strategy */
            for (int64_t a = 0; a < NA; a++) R[a] = (acc_t)(urand() * 1e-3 * CW);
        const char *init = arg_str(argc, argv, "--init", NULL);
        if (init) {
            float *I0 = load_strategy(init);
            for (int64_t a = 0; a < NA; a++) R[a] = (acc_t)(I0[a] * CW);
            free(I0);
        }
        const char *pin = arg_str(argc, argv, "--pin", NULL);
        if (pin) PIN_REF = load_strategy(pin);
        const char *force = arg_str(argc, argv, "--force", NULL);
        if (force) read_force(force, NULL);
        const char *bref = arg_str(argc, argv, "--bonus", NULL);
        if (bref) {
            BONUS_REF = load_strategy(bref);
            for (int i = 0; i < argc - 2; i++) if (!strcmp(argv[i], "--bonus")) BONUS = atof(argv[i + 2]);
            printf("bonus %.3g for leaving %s\n", BONUS, bref);
        }
        regret_match();
        double t0 = now();
        for (int it = 1; it <= iters; it++) {
            double t = it, wpos = 1, wneg = 1, avgdisc = 1;
            WAVG = 1;
            if (!strcmp(method, "dcfr")) { wpos = pow(t, 1.5) / (pow(t, 1.5) + 1); wneg = 0.5; avgdisc = pow((t - 1) / t, 2); }
            else if (!strcmp(method, "cfrplus")) WAVG = t;
            if (avgdisc != 1) for (int64_t a = 0; a < NA; a++) AVG[a] = (acc_t)(AVG[a] * avgdisc);
            run(0, NULL);
            for (int64_t a = 0; a < NA; a++) {
                double r = (double)R[a] + (double)atomic_load(&DEL[a]);
                if (!strcmp(method, "cfrplus")) r = r > 0 ? r : 0;
                else r *= r > 0 ? wpos : wneg;
                R[a] = (acc_t)r; atomic_store(&DEL[a], 0);
            }
            regret_match();
            if (getenv("PROGRESS") && it % atoi(getenv("PROGRESS")) == 0) { printf("iter %d (%.0fs)\n", it, now() - t0); fflush(stdout); }
            if (it % every == 0 || it == iters) {
                average_strategy(P);
                save_strategy(out, P);
                char cur[1024]; snprintf(cur, sizeof cur, "%s.cur", out); save_strategy(cur, S);
                report("avg", it, P, t0);
                report("cur", it, S, t0);
                for (int64_t a = 0; a < NA; a++) atomic_store(&DEL[a], 0);   /* DEL doubles as TERM */
            }
        }
        return 0;
    }
    fprintf(stderr, "unknown command %s\n", cmd);
    return 1;
}
