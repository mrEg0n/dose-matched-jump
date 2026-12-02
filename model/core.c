/*
 * Two agents searching an NK landscape: simulation core for protocol v4.1
 * (the protocol document is in the working repository, not here). Compiled as a shared library and driven from nk.py.
 *
 * Every access to a height goes through ev(): that is the "evaluation" of the protocol.
 * Section numbers in comments refer to the protocol document.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------- random numbers: xoshiro256**, one independent stream per agent and use ---------- */
typedef struct { uint64_t s[4]; } Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnext(Rng *r) {
    uint64_t *s = r->s, out = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return out;
}
static inline uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static uint64_t mix(uint64_t v) { uint64_t x = v; return splitmix(&x); }
/* stream identified by (base seed of the landscape, pair index, use) */
static void rseed(Rng *r, uint64_t base, int pair, int use) {
    uint64_t v = mix(base) ^ mix(0x51ED000000ULL + (uint64_t)pair);
    v = mix(v) ^ mix(0xC0FFEE0000ULL + (uint64_t)use);
    for (int i = 0; i < 4; i++) r->s[i] = splitmix(&v);
}
static inline uint32_t rint_(Rng *r, uint32_t n) { return (uint32_t)(((rnext(r) >> 32) * (uint64_t)n) >> 32); }

enum { U_START = 1, U_TURN = 2, U_COIN = 3, U_COINA0 = 4, U_XSTART = 5, U_ORD = 10, U_KICK = 20, U_MSG = 30 };

/* ---------- landscape: F[g] = sum_i table_i[sub_i(g)], then min-max (same as sim.make_landscape) ---------- */
void gen_F(int n, int k, const double *tables, const int64_t *pos, double *F) {
    size_t M = (size_t)1 << n, tw = (size_t)1 << (k + 1);
    int lo = n / 2, hi = n - lo;
    uint32_t *L = malloc(sizeof(uint32_t) << lo), *H = malloc(sizeof(uint32_t) << hi);
    memset(F, 0, M * sizeof(double));
    for (int i = 0; i < n; i++) {
        const int64_t *p = pos + (size_t)i * (k + 1);
        const double *t = tables + (size_t)i * tw;
        for (uint32_t g = 0; g < (1u << lo); g++) {
            uint32_t u = 0;
            for (int j = 0; j <= k; j++) if (p[j] < lo) u |= ((g >> p[j]) & 1u) << j;
            L[g] = u;
        }
        for (uint32_t g = 0; g < (1u << hi); g++) {
            uint32_t u = 0;
            for (int j = 0; j <= k; j++) if (p[j] >= lo) u |= ((g >> (p[j] - lo)) & 1u) << j;
            H[g] = u;
        }
        uint32_t mk = (1u << lo) - 1;
        for (size_t g = 0; g < M; g++) F[g] += t[L[g & mk] | H[g >> lo]];
    }
    double mn = F[0], mx;
    for (size_t g = 1; g < M; g++) if (F[g] < mn) mn = F[g];
    for (size_t g = 0; g < M; g++) F[g] -= mn;
    mx = F[0];
    for (size_t g = 1; g < M; g++) if (F[g] > mx) mx = F[g];
    for (size_t g = 0; g < M; g++) F[g] /= mx;
    free(L); free(H);
}

/* ---------- conditions ---------- */
enum { MSG_NONE = 0, MSG_COPY = 1, MSG_OWN = 2, MSG_MAJ = 3, MSG_DOSE = 4, MSG_XCOPY = 5 };
enum { ROLE_HEIGHT = 0, ROLE_COIN = 1 };

typedef struct {
    int N, T, s;
    int comm;      /* 1 = the agents exchange every T turns */
    int msg;       /* MSG_*: C/TP copy other's best; M copy own best; R majority; V/VR/V(N) dose */
    int m;         /* axes (C, M, TP with m=N), groups b (R) */
    int variant;   /* 1 = "the agent ahead stops" (sec. 3, variant) */
    int roles;     /* ROLE_HEIGHT or ROLE_COIN (F-A0) */
    int splus;     /* 1 = S+ */
    int gd0;       /* >=0: twins G(d0), second agent starts d0 axes from the first */
    long eval_cap; /* stop when the pair has made this many evaluations (2B) */
    long turn_cap; /* safety cap on turns */
    long dturns;   /* D6 measures only on turns <= dturns (B/2) */
    int xplus;     /* X+(m): copy from the stranger only when its best point is higher than the receiver's */
} Par;

#define NT 7
static const int TGRID[NT] = {1, 5, 10, 25, 50, 100, 200};

typedef struct {
    uint32_t x, bx;   /* current position, best point occupied */
    double h, bh;     /* their heights (h valid only when !pend) */
    int pend;         /* landing point not yet evaluated */
    int pos;          /* axes already tried in the current sweep */
    uint8_t ord[32];  /* partial Fisher-Yates order of axes */
    int stopped;      /* variant: resting on a peak */
    int tostop;       /* variant: will rest at the end of the current climb */
    long climb;       /* evaluations since last kick (for L) */
    int kicked;       /* has kicked at least once: L counts only stretches between two kicks */
    Rng ro, rk, rm;   /* streams: axis order, kicks, messages received */
} Ag;

typedef struct {
    const double *F; const Par *P; int N;
    Ag a[2]; Rng rturn, rcoin, rcoin_a0;
    long ev, turn;
    double best;                      /* best height evaluated by the pair */
    int nth; const double *th; int64_t *th_ev, *th_turn;
    int ncp; const long *cp; double *cp_best; int cpi;
    uint8_t *vis; int32_t *touched; long ntouch, rereads;
    long peaks, peaks_B, exch, eff, dose_sum, midclimb, noeff, wraps, skips;
    long *hist; int hlen;
    const int32_t *dose_in; int nd_in; int32_t *dose_out; int nd_out_max; int nd_out;
    /* D6 */
    double dpos, dbest; long same_best, nsamp;
    double *pm_sum; long *pm_cnt;     /* [ (N+1) x NT ] distance t turns after a message, by d0 */
    long trk_t0; int trk_d0; int trk_on;
    double *trace; long trace_len;    /* optional snapshots, for tests */
    int32_t *xinfo;                   /* optional: per turn, leader index and dose at exchange */
    Ag xs; int xs_on;                 /* X(m), X+(m): an independent silent stranger; its evaluations are free */
    int64_t *xrec; int nx_max;        /* optional: per calendar exchange, (source best, receiver before, after,
                                         source ahead of receiver, leader); -1 when the exchange had no effect */
} Sim;

static inline double ev(Sim *S, uint32_t x) {
    double v = S->F[x];
    S->ev++;
    if (S->vis) {
        uint8_t bit = (uint8_t)(1u << (x & 7));
        if (S->vis[x >> 3] & bit) S->rereads++;
        else { S->vis[x >> 3] |= bit; S->touched[S->ntouch++] = (int32_t)x; }
    }
    if (v > S->best) {
        S->best = v;
        for (int j = 0; j < S->nth; j++)
            if (S->th_ev[j] < 0 && v >= S->th[j] - 1e-12) { S->th_ev[j] = S->ev; S->th_turn[j] = S->turn; }
    }
    while (S->cpi < S->ncp && S->ev >= S->cp[S->cpi]) S->cp_best[S->cpi++] = S->best;
    return v;
}

static inline void occupy(Ag *g) { if (g->h > g->bh) { g->bh = g->h; g->bx = g->x; } }

/* d distinct random axes */
static int pick_axes(Rng *r, int N, int d, uint8_t *out) {
    uint8_t t[32];
    for (int i = 0; i < N; i++) t[i] = (uint8_t)i;
    for (int i = 0; i < d; i++) { int j = i + (int)rint_(r, (uint32_t)(N - i)); uint8_t q = t[i]; t[i] = t[j]; t[j] = q; out[i] = t[i]; }
    return d;
}
static int flip_axes(Rng *r, int N, uint32_t *x, int d) {
    uint8_t ax[32]; pick_axes(r, N, d, ax);
    for (int i = 0; i < d; i++) *x ^= 1u << ax[i];
    return d;
}
/* copy src onto *x on m random axes; returns axes actually changed */
static int copy_axes(Rng *r, int N, uint32_t *x, uint32_t src, int m) {
    uint8_t ax[32]; int d = 0; pick_axes(r, N, m, ax);
    for (int i = 0; i < m; i++) { uint32_t b = 1u << ax[i]; if ((*x ^ src) & b) { *x ^= b; d++; } }
    return d;
}
/* R(b): random groups of size floor/ceil(N/b); the leader's value occupying at least half of the group
   (coin if both do); the receiver changes the minimum number of its axes, chosen at random, so that this
   value occupies at least half of the group. Returns axes changed. */
static int majority(Rng *r, int N, uint32_t *x, uint32_t src, int b) {
    uint8_t perm[32]; pick_axes(r, N, N, perm);
    int base = N / b, extra = N % b, at = 0, d = 0;
    for (int g = 0; g < b; g++) {
        int sz = base + (g < extra ? 1 : 0);
        uint8_t *grp = perm + at; at += sz;
        int ones = 0;
        for (int i = 0; i < sz; i++) ones += (src >> grp[i]) & 1u;
        int v;
        if (2 * ones > sz) v = 1; else if (2 * ones < sz) v = 0; else v = (int)rint_(r, 2);
        int have = 0; uint8_t diff[32]; int nd = 0;
        for (int i = 0; i < sz; i++) { int bit = (*x >> grp[i]) & 1u; if (bit == v) have++; else diff[nd++] = grp[i]; }
        int need = (sz + 1) / 2;
        for (int c = 0; c < need - have; c++) {           /* choose need-have of the differing axes at random */
            int j = c + (int)rint_(r, (uint32_t)(nd - c)); uint8_t q = diff[c]; diff[c] = diff[j]; diff[j] = q;
            *x ^= 1u << diff[c]; d++;
        }
    }
    return d;
}

static void kick(Sim *S, Ag *g) {
    if (S->hist && g->kicked) S->hist[g->climb < S->hlen ? g->climb : S->hlen - 1]++;
    g->climb = 0; g->kicked = 1;
    flip_axes(&g->rk, S->N, &g->x, S->P->s);
    g->pend = 1; g->pos = 0;
}

static void at_peak(Sim *S, Ag *g) {
    S->peaks++;
    if (S->ev <= S->P->eval_cap / 2) S->peaks_B++;      /* peaks reached within B */
    if (S->P->variant && g->tostop) { g->stopped = 1; g->tostop = 0; g->climb = 0; return; }
    if (S->P->splus && g->x != g->bx) { g->x = g->bx; g->h = g->bh; }   /* return to the best, no reads */
    kick(S, g);
}

/* one evaluation of one agent (sec. 3, "One turn") */
static void step(Sim *S, Ag *g) {
    if (g->stopped) return;
    if (g->pend) { g->h = ev(S, g->x); g->pend = 0; g->pos = 0; g->climb++; occupy(g); return; }
    int N = S->N;
    int j = g->pos + (int)rint_(&g->ro, (uint32_t)(N - g->pos));
    uint8_t q = g->ord[g->pos]; g->ord[g->pos] = g->ord[j]; g->ord[j] = q;
    uint32_t y = g->x ^ (1u << g->ord[g->pos]);
    double v = ev(S, y); g->climb++;
    if (v > g->h) { g->x = y; g->h = v; g->pos = 0; occupy(g); }
    else if (++g->pos == N) at_peak(S, g);
}

/* one step of the stranger: the same search as step() and at_peak() (own kick s, no S+, no variant), but its
   evaluations read F directly and touch no counter of the pair */
static void step_x(Sim *S, Ag *g) {
    int N = S->N;
    if (g->pend) { g->h = S->F[g->x]; g->pend = 0; g->pos = 0; occupy(g); return; }
    int j = g->pos + (int)rint_(&g->ro, (uint32_t)(N - g->pos));
    uint8_t q = g->ord[g->pos]; g->ord[g->pos] = g->ord[j]; g->ord[j] = q;
    uint32_t y = g->x ^ (1u << g->ord[g->pos]);
    double v = S->F[y];
    if (v > g->h) { g->x = y; g->h = v; g->pos = 0; occupy(g); }
    else if (++g->pos == N) { flip_axes(&g->rk, N, &g->x, S->P->s); g->pend = 1; g->pos = 0; }
}

static void exchange(Sim *S, long k) {
    const Par *P = S->P; Ag *a = S->a; int lead;
    S->exch++;
    /* no effect: an agent has not evaluated any point yet (T = 1, turn 1), or the best points coincide */
    int none_yet = (a[0].bh < 0 || a[1].bh < 0);
    if (P->roles == ROLE_COIN && !none_yet) lead = (int)rint_(&S->rcoin_a0, 2);   /* F-A0: heights not used */
    else {
        if (none_yet || a[0].bx == a[1].bx) {
            S->noeff++;
            if (P->msg == MSG_DOSE) S->skips++;
            if (S->dose_out && k < S->nd_out_max) { S->dose_out[k] = 0; if (k + 1 > S->nd_out) S->nd_out = (int)(k + 1); }
            if (S->xinfo) { S->xinfo[2 * S->turn] = -1; S->xinfo[2 * S->turn + 1] = 0; }
            if (S->xrec && k < S->nx_max) for (int c = 0; c < 5; c++) S->xrec[k * 5 + c] = -1;
            return;
        }
        if (a[0].bh > a[1].bh) lead = 0; else if (a[1].bh > a[0].bh) lead = 1; else lead = (int)rint_(&S->rcoin, 2);
    }
    Ag *A = &a[lead], *B = &a[1 - lead];
    if (P->variant) {
        if (!A->stopped) A->tostop = 1;
        B->tostop = 0;
        if (B->stopped) { B->stopped = 0; kick(S, B); }                 /* restarts with a kick */
    }
    int d = 0, N = S->N;
    uint32_t before = B->x; int64_t src = -1; int ahead = -1;
    switch (P->msg) {
    case MSG_COPY: d = copy_axes(&B->rm, N, &B->x, A->bx, P->m); src = A->bx; ahead = (A->bh > B->bh); break;
    case MSG_XCOPY:                     /* the partner's height decides who receives; its content is never read */
        src = S->xs.bx; ahead = (S->xs.bh > B->bh);
        if (!P->xplus || ahead) d = copy_axes(&B->rm, N, &B->x, S->xs.bx, P->m);
        break;
    case MSG_OWN:  d = copy_axes(&B->rm, N, &B->x, B->bx, P->m); break;
    case MSG_MAJ:  d = majority(&B->rm, N, &B->x, A->bx, P->m); break;
    case MSG_DOSE: {
        int dd = 0;
        if (S->nd_in > 0) { if (k >= S->nd_in) S->wraps++; dd = S->dose_in[k % S->nd_in]; }
        if (dd > 0) d = flip_axes(&B->rm, N, &B->x, dd);
        break; }
    default: break;
    }
    if (S->dose_out && k < S->nd_out_max) { S->dose_out[k] = d; if (k + 1 > S->nd_out) S->nd_out = (int)(k + 1); }
    if (S->xinfo) { S->xinfo[2 * S->turn] = lead; S->xinfo[2 * S->turn + 1] = d; }
    if (S->xrec && k < S->nx_max) {
        int64_t *r = S->xrec + k * 5; r[0] = src; r[1] = before; r[2] = B->x; r[3] = ahead; r[4] = lead;
    }
    if (d > 0) {
        S->eff++; S->dose_sum += d;
        if (!B->pend) S->midclimb++;
        B->pend = 1; B->pos = 0;
        if (S->pm_sum && !P->variant && S->turn <= P->dturns) {
            S->trk_on = 1; S->trk_t0 = S->turn; S->trk_d0 = __builtin_popcount(a[0].x ^ a[1].x);
        }
    }
}

static void snap(Sim *S, int phase) {
    if (!S->trace || S->turn >= S->trace_len) return;
    double *t = S->trace + ((S->turn * 2 + phase) * 2) * 6;
    for (int i = 0; i < 2; i++) {
        Ag *g = &S->a[i];
        t[i * 6 + 0] = g->x; t[i * 6 + 1] = g->bx; t[i * 6 + 2] = g->pend ? -1 : g->h;
        t[i * 6 + 3] = g->bh; t[i * 6 + 4] = g->pend; t[i * 6 + 5] = g->stopped;
    }
}

static void init_agent(Ag *g, uint32_t x, int N, uint64_t base, int pair, int i) {
    memset(g, 0, sizeof(Ag));
    g->x = x; g->bx = x; g->h = -1; g->bh = -1; g->pend = 1;
    for (int j = 0; j < N; j++) g->ord[j] = (uint8_t)j;
    rseed(&g->ro, base, pair, U_ORD + i); rseed(&g->rk, base, pair, U_KICK + i); rseed(&g->rm, base, pair, U_MSG + i);
}

/*
 * Run np pairs on one landscape with one condition.
 * out[p*NOUT + ...]: see NOUT fields below. th_ev/th_turn: first evaluation/turn at or above each threshold (-1 none).
 * cp_best: best height evaluated by the pair when its evaluations reach each checkpoint.
 * dose_in (np x nd_in) / dose_out (np x nd_out_max): doses by calendar exchange index (V/VR replay C/R).
 * hist: histogram of evaluations between consecutive kicks (summed over pairs).
 * pm_sum/pm_cnt: (N+1) x NT, distance t turns after an effective message (or after the start, for G), by d0.
 * vis (2^N/8 bytes, zeroed) and touched (eval_cap+16) are scratch buffers; vis is left zeroed.
 * trace (optional, np must be 1): (trace_len x 2 phases x 2 agents x 6) snapshots after exchange / after steps.
 */
#define NOUT 19
void run_batch(const double *F, const Par *P, uint64_t base, int pair0, int np,
               int nth, const double *th, int64_t *th_ev, int64_t *th_turn,
               int ncp, const long *cp, double *cp_best,
               const int32_t *dose_in, const int32_t *nd_in, int32_t *dose_out, int32_t *nd_out, int nd_max,
               long *hist, int hlen, double *pm_sum, long *pm_cnt,
               uint8_t *vis, int32_t *touched, double *out,
               double *trace, long trace_len, int32_t *xinfo, int64_t *xrec) {
    int N = P->N; uint32_t mask = (N == 32) ? 0xffffffffu : ((1u << N) - 1);
    for (int p = 0; p < np; p++) {
        Sim S; memset(&S, 0, sizeof S);
        S.F = F; S.P = P; S.N = N; S.best = -1;
        S.nth = nth; S.th = th; S.th_ev = th_ev + (size_t)p * nth; S.th_turn = th_turn + (size_t)p * nth;
        for (int j = 0; j < nth; j++) { S.th_ev[j] = -1; S.th_turn[j] = -1; }
        S.ncp = ncp; S.cp = cp; S.cp_best = cp_best + (size_t)p * ncp;
        for (int j = 0; j < ncp; j++) S.cp_best[j] = -1;
        S.vis = vis; S.touched = touched;
        S.hist = hist; S.hlen = hlen; S.pm_sum = pm_sum; S.pm_cnt = pm_cnt;
        if (dose_in) { S.dose_in = dose_in + (size_t)p * nd_max; S.nd_in = nd_in[p]; }
        if (dose_out) { S.dose_out = dose_out + (size_t)p * nd_max; S.nd_out_max = nd_max; }
        S.trace = trace; S.trace_len = trace_len; S.xinfo = xinfo;
        if (xrec) { S.xrec = xrec + (size_t)p * nd_max * 5; S.nx_max = nd_max; }

        int q = pair0 + p;   /* global pair index: streams depend on (base, q), so blocks of pairs do not repeat */
        Rng st; rseed(&st, base, q, U_START);
        uint32_t x0 = (uint32_t)rnext(&st) & mask, x1 = (uint32_t)rnext(&st) & mask;
        if (P->gd0 >= 0) { x1 = x0; flip_axes(&st, N, &x1, P->gd0); }
        init_agent(&S.a[0], x0, N, base, q, 0); init_agent(&S.a[1], x1, N, base, q, 1);
        rseed(&S.rturn, base, q, U_TURN); rseed(&S.rcoin, base, q, U_COIN); rseed(&S.rcoin_a0, base, q, U_COINA0);
        if (P->gd0 >= 0 && pm_sum) { S.trk_on = 1; S.trk_t0 = 1; S.trk_d0 = __builtin_popcount(x0 ^ x1); }
        if (P->msg == MSG_XCOPY) {      /* streams of the stranger: separate uses, so S, C, V are untouched */
            Rng sx; rseed(&sx, base, q, U_XSTART);
            init_agent(&S.xs, (uint32_t)rnext(&sx) & mask, N, base, q, 2); S.xs_on = 1;
        }

        for (S.turn = 1; S.ev < P->eval_cap && S.turn <= P->turn_cap; S.turn++) {
            if (P->comm && S.turn % P->T == 0) exchange(&S, S.turn / P->T - 1);
            snap(&S, 0);
            int f = (int)rint_(&S.rturn, 2);
            step(&S, &S.a[f]); step(&S, &S.a[1 - f]);
            if (S.xs_on) step_x(&S, &S.xs);    /* one evaluation per turn, like each agent of the pair */
            snap(&S, 1);
            if (S.turn <= P->dturns && S.turn % 37 == 0) {
                S.dpos += __builtin_popcount(S.a[0].x ^ S.a[1].x) / (double)N;
                S.dbest += __builtin_popcount(S.a[0].bx ^ S.a[1].bx) / (double)N;
                S.same_best += (S.a[0].bx == S.a[1].bx); S.nsamp++;
            }
            if (S.trk_on) {
                long t = S.turn - S.trk_t0 + 1;
                int lim = (P->gd0 >= 0) ? 1 << 30 : P->T;
                for (int j = 0; j < NT; j++) if (t == TGRID[j] && t < lim) {
                    pm_sum[S.trk_d0 * NT + j] += __builtin_popcount(S.a[0].x ^ S.a[1].x); pm_cnt[S.trk_d0 * NT + j]++;
                }
                if (t >= TGRID[NT - 1] || t >= lim) S.trk_on = 0;
            }
        }
        double *o = out + (size_t)p * NOUT;
        o[0] = S.ev; o[1] = S.turn - 1; o[2] = S.peaks; o[3] = S.exch; o[4] = S.eff; o[5] = S.dose_sum;
        o[6] = S.midclimb; o[7] = S.noeff; o[8] = S.wraps; o[9] = S.rereads; o[10] = S.dpos; o[11] = S.dbest;
        o[12] = S.same_best; o[13] = S.nsamp; o[14] = (S.ev < P->eval_cap); o[15] = S.skips;
        o[16] = S.ntouch; o[17] = S.best; o[18] = S.peaks_B;
        if (dose_out) nd_out[p] = S.nd_out;
        for (long i = 0; i < S.ntouch; i++) vis[touched[i] >> 3] = 0;   /* leave vis zeroed */
    }
}

/* ---------- helpers for tests ---------- */
/* the stranger of pair q alone: its best point at the end of each turn 1..nt */
void t_stranger(const double *F, int N, int s, uint64_t base, int q, long nt, int64_t *bx) {
    Par P; memset(&P, 0, sizeof P); P.N = N; P.s = s;
    Sim S; memset(&S, 0, sizeof S); S.F = F; S.P = &P; S.N = N;
    uint32_t mask = (N == 32) ? 0xffffffffu : ((1u << N) - 1);
    Rng sx; rseed(&sx, base, q, U_XSTART);
    init_agent(&S.xs, (uint32_t)rnext(&sx) & mask, N, base, q, 2);
    for (long t = 0; t < nt; t++) { step_x(&S, &S.xs); bx[t] = S.xs.bx; }
}

/* climb from x with first improvement until a peak; returns the peak */
uint32_t t_climb(const double *F, int N, uint32_t x, uint64_t seed) {
    Par P; memset(&P, 0, sizeof P); P.N = N; P.s = 1;
    Sim S; memset(&S, 0, sizeof S); S.F = F; S.P = &P; S.N = N; S.best = -1;
    init_agent(&S.a[0], x, N, seed, 0, 0);
    Ag *g = &S.a[0]; long peaks0 = 0;
    while (S.peaks == peaks0) { uint32_t before = g->x; step(&S, g); if (S.peaks > peaks0) return before; }
    return g->x;
}
uint32_t t_flip(int N, uint32_t x, int d, uint64_t seed) { Rng r; rseed(&r, seed, 0, 99); flip_axes(&r, N, &x, d); return x; }
uint32_t t_majority(int N, uint32_t x, uint32_t src, int b, uint64_t seed, int32_t *d) {
    Rng r; rseed(&r, seed, 0, 98); *d = majority(&r, N, &x, src, b); return x;
}
