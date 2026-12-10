// A fast form of the round of `kernel.py`. It gives the same numbers.
//
// The round of the model is:
//
//     y_in  = y + relu((token_emb[digit] + place_emb[cell]) @ encoder)    in a round with a token
//     x     = drive + relu(gx @ y_in)
//     a     = sigma @ x
//     y     = relu(gy @ a) * x
//     sigma = sigma + gs * outer(y_in, x)
//
// The first line reads one token of the puzzle. The round k reads the token of the cell k - 1.
// A round after the last token has no first line. This code does not calculate the first line
// again for each run. `fast.py` calculates it one time for each cell and each digit, with the
// weights of the model, and gives the result as lists: the neurons with an activity and the size
// of the activity.
//
// Most neurons do not change in a round. Thus this code keeps the sums of the last round and
// adds only the changes:
//
//     acc  = gx @ y         It changes when a y changes.
//     a    = sigma @ x      It changes when the x of a key changes or when a synapse changes.
//     gate = gy @ a         It changes when a changes.
//
// All numbers are 64-bit whole numbers. Each sum and each product is checked for overflow. The
// code knows nothing about Sudoku. It gets the graphs and the tokens of each run. A run starts
// with each y and each synapse at 0.
//
// The code works on lists of changes. A run ends when a round with no token changes nothing (not
// y and not sigma): the lists are then empty and each later round would give the same state. The
// code does not read a neuron to decide this. A caller can give a limit of rounds. The model has
// none.
//
// Each function returns 0, or one of the errors below.

#define NO_MEMORY 1
#define OVERFLOW 2

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t n;     // The number of neurons.
    int32_t bias;  // The neuron with the constant input 1.
    // gx, grouped by the source neuron.
    const int32_t *xs_ptr, *xs_target, *xs_weight;
    // gy, grouped by the value neuron.
    const int32_t *ys_ptr, *ys_target, *ys_weight;
    // The synapses in the order of their key neuron. This is the order of sigma.
    const int32_t *sk_ptr, *sk_value;
    // The synapses grouped by their value neuron: the key and the position in sigma.
    const int32_t *sv_ptr, *sv_key, *sv_pos;
    // The reading of the tokens. A token is a number below `vocab`. The token t of the place k
    // gives an activity to the neurons of the entries `in_ptr[k * vocab + t]` to
    // `in_ptr[k * vocab + t + 1] - 1`. No neuron is there two times. The table has `places`
    // places. A token after the last place of the table gets the last place. Thus a model with
    // one place reads a sequence of any length.
    int32_t places, vocab;
    const int32_t *in_ptr, *in_neuron, *in_value;
} graph_t;

typedef struct {
    int64_t *acc, *x, *a, *gate, *y, *sigma;
    // The neurons whose y changed in the last round, and the size of each change.
    int32_t *changed;
    int64_t *delta;
    int32_t n_changed;
    // The neurons whose x must be calculated again.
    int32_t *xdirty;
    uint8_t *xmark;
    int32_t n_xdirty;
    // The neurons whose y must be calculated again: in this round, and in the next round.
    int32_t *ydirty, *ynext;
    uint8_t *ymark, *nmark;
    int32_t n_ydirty, n_ynext;
    // The new y of the neurons that change in this round.
    int32_t *pending;
    int64_t *pending_y;
    // The value neurons with an output. `place` is the position of a neuron in `values`.
    int32_t *values, *place;
    int32_t n_values;
    int64_t x_active, y_active, max_sigma;
    uint64_t hash_x, hash_y, hash_sigma;
    // Not 0 if a sum or a product did not fit into 64 bits.
    int overflow;
} state_t;

// These lines calculate a product, a sum and a difference of 64-bit numbers and keep a sign of
// overflow. After an overflow, a result can be a wrong number. A round goes on to its end with
// such a number, thus each later operation on it must be one of these three too.
#define MUL(a, b, r) (s->overflow |= __builtin_mul_overflow((int64_t)(a), (int64_t)(b), (r)))
#define ADD(a, b, r) (s->overflow |= __builtin_add_overflow((int64_t)(a), (int64_t)(b), (r)))
#define SUB(a, b, r) (s->overflow |= __builtin_sub_overflow((int64_t)(a), (int64_t)(b), (r)))

// The multiplier of a position in a checksum. `fast.py` has the same function.
static inline uint64_t mix(int64_t index) {
    uint64_t z = (uint64_t)index + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void state_free(state_t *s) {
    if (!s) return;
    free(s->acc); free(s->x); free(s->a); free(s->gate); free(s->y); free(s->sigma);
    free(s->changed); free(s->delta); free(s->xdirty); free(s->xmark);
    free(s->ydirty); free(s->ynext); free(s->ymark); free(s->nmark);
    free(s->pending); free(s->pending_y); free(s->values); free(s->place);
    free(s);
}

// Return a new state, or NULL if there is no memory for it.
static state_t *state_new(const graph_t *g) {
    size_t n = (size_t)g->n;
    size_t synapses = (size_t)g->sk_ptr[n];
    state_t *s = calloc(1, sizeof(state_t));
    if (!s) return NULL;
    s->acc = malloc(sizeof(int64_t) * n);
    s->x = malloc(sizeof(int64_t) * n);
    s->a = malloc(sizeof(int64_t) * n);
    s->gate = malloc(sizeof(int64_t) * n);
    s->y = malloc(sizeof(int64_t) * n);
    s->sigma = malloc(sizeof(int64_t) * (synapses > 0 ? synapses : 1));
    // A round can put each neuron into the list of changes. After it, `state_wipe` and
    // `state_read` can each add each neuron one more time.
    s->changed = malloc(sizeof(int32_t) * 3 * n);
    s->delta = malloc(sizeof(int64_t) * 3 * n);
    s->xdirty = malloc(sizeof(int32_t) * n);
    s->xmark = malloc(n);
    s->ydirty = malloc(sizeof(int32_t) * n);
    s->ynext = malloc(sizeof(int32_t) * n);
    s->ymark = malloc(n);
    s->nmark = malloc(n);
    s->pending = malloc(sizeof(int32_t) * n);
    s->pending_y = malloc(sizeof(int64_t) * n);
    s->values = malloc(sizeof(int32_t) * n);
    s->place = malloc(sizeof(int32_t) * n);
    if (!s->acc || !s->x || !s->a || !s->gate || !s->y || !s->sigma || !s->changed ||
        !s->delta || !s->xdirty || !s->xmark || !s->ydirty || !s->ynext || !s->ymark ||
        !s->nmark || !s->pending || !s->pending_y || !s->values || !s->place) {
        state_free(s);
        return NULL;
    }
    return s;
}

// Put the state before the first round: each y and each synapse is 0.
static void state_start(const graph_t *g, state_t *s) {
    int32_t n = g->n;
    memset(s->acc, 0, sizeof(int64_t) * n);
    memset(s->x, 0, sizeof(int64_t) * n);
    memset(s->a, 0, sizeof(int64_t) * n);
    memset(s->gate, 0, sizeof(int64_t) * n);
    memset(s->y, 0, sizeof(int64_t) * n);
    memset(s->sigma, 0, sizeof(int64_t) * g->sk_ptr[n]);
    memset(s->xmark, 0, n);
    memset(s->ymark, 0, n);
    memset(s->nmark, 0, n);
    s->n_changed = s->n_ydirty = s->n_ynext = s->n_values = 0;
    s->x_active = s->y_active = s->max_sigma = 0;
    s->hash_x = s->hash_y = s->hash_sigma = 0;
    s->overflow = 0;
    // The bias gets its constant input in the first round.
    s->xdirty[0] = g->bias;
    s->xmark[g->bias] = 1;
    s->n_xdirty = 1;
}

// Read one token before a round: add its activity to y. This is y_in. `number` is the number of
// the token in its sequence. The round then calculates the y of these neurons again, thus the
// activity of a token counts for one round only.
static void state_read(const graph_t *g, state_t *s, int64_t number, int32_t token) {
    int64_t place = number < g->places ? number : g->places - 1;
    int64_t entry = place * g->vocab + token;
    for (int32_t e = g->in_ptr[entry]; e < g->in_ptr[entry + 1]; e++) {
        int32_t i = g->in_neuron[e];
        int64_t value = g->in_value[e];
        if (s->y[i] == 0) {
            s->y_active++;
            if (g->sv_ptr[i + 1] > g->sv_ptr[i]) {
                s->place[i] = s->n_values;
                s->values[s->n_values++] = i;
            }
        }
        ADD(s->y[i], value, &s->y[i]);
        s->changed[s->n_changed] = i;
        s->delta[s->n_changed++] = value;
        s->hash_y += (uint64_t)value * mix(i);
        if (!s->nmark[i]) {
            s->nmark[i] = 1;
            s->ynext[s->n_ynext++] = i;
        }
    }
}

// Add `change` to the attention value of the neuron v, and to the gates that read it. `list`,
// `mark` and `count` are the list of the neurons whose y must be calculated again.
static inline void attention(const graph_t *g, state_t *s, int32_t v, int64_t change,
                             int32_t *list, uint8_t *mark, int32_t *count) {
    ADD(s->a[v], change, &s->a[v]);
    for (int32_t e = g->ys_ptr[v]; e < g->ys_ptr[v + 1]; e++) {
        int32_t r = g->ys_target[e];
        int64_t product;
        MUL(g->ys_weight[e], change, &product);
        ADD(s->gate[r], product, &s->gate[r]);
        if (!mark[r]) {
            mark[r] = 1;
            list[(*count)++] = r;
        }
    }
}

// Do one round. Return 0 if the round did not change y or sigma.
static int state_round(const graph_t *g, state_t *s) {
    // x = drive + relu(gx @ y_in). If the round has a token, `state_read` added it to y before.
    for (int32_t c = 0; c < s->n_changed; c++) {
        int32_t j = s->changed[c];
        int64_t d = s->delta[c];
        for (int32_t e = g->xs_ptr[j]; e < g->xs_ptr[j + 1]; e++) {
            int32_t i = g->xs_target[e];
            int64_t product;
            MUL(g->xs_weight[e], d, &product);
            ADD(s->acc[i], product, &s->acc[i]);
            if (!s->xmark[i]) {
                s->xmark[i] = 1;
                s->xdirty[s->n_xdirty++] = i;
            }
        }
    }
    s->n_changed = 0;
    // The gates that the Hebbian rule of the last round changed are in `ynext`.
    {
        int32_t *list = s->ydirty;
        s->ydirty = s->ynext;
        s->ynext = list;
        s->n_ydirty = s->n_ynext;
        s->n_ynext = 0;
        for (int32_t c = 0; c < s->n_ydirty; c++) {
            s->nmark[s->ydirty[c]] = 0;
            s->ymark[s->ydirty[c]] = 1;
        }
    }
    // a = sigma @ x, with the sigma before this round.
    for (int32_t c = 0; c < s->n_xdirty; c++) {
        int32_t i = s->xdirty[c];
        s->xmark[i] = 0;
        int64_t x;
        ADD(i == g->bias, s->acc[i] > 0 ? s->acc[i] : 0, &x);
        // The two numbers are not negative, but after an overflow x can be a wrong number.
        int64_t dx;
        SUB(x, s->x[i], &dx);
        if (!dx) continue;
        s->x_active += (s->x[i] == 0) - (x == 0);
        s->x[i] = x;
        s->hash_x += (uint64_t)dx * mix(i);
        if (!s->ymark[i]) {
            s->ymark[i] = 1;
            s->ydirty[s->n_ydirty++] = i;
        }
        for (int32_t p = g->sk_ptr[i]; p < g->sk_ptr[i + 1]; p++)
            if (s->sigma[p]) {
                int64_t change;
                MUL(s->sigma[p], dx, &change);
                attention(g, s, g->sk_value[p], change, s->ydirty, s->ymark, &s->n_ydirty);
            }
    }
    s->n_xdirty = 0;
    // y = relu(gy @ a) * x. The new numbers wait, because the Hebbian rule uses the old y.
    int32_t n_pending = 0;
    for (int32_t c = 0; c < s->n_ydirty; c++) {
        int32_t i = s->ydirty[c];
        s->ymark[i] = 0;
        int64_t y;
        MUL(s->gate[i] > 0 ? s->gate[i] : 0, s->x[i], &y);
        if (y != s->y[i]) {
            s->pending[n_pending] = i;
            s->pending_y[n_pending++] = y;
        }
    }
    s->n_ydirty = 0;
    // sigma = sigma + gs * outer(y_in, x). Here `s->y` is still y_in.
    int wrote = 0;
    for (int32_t c = 0; c < s->n_values; c++) {
        int32_t v = s->values[c];
        for (int32_t q = g->sv_ptr[v]; q < g->sv_ptr[v + 1]; q++) {
            int64_t x = s->x[g->sv_key[q]];
            if (!x) continue;
            int64_t d, change;
            MUL(s->y[v], x, &d);
            MUL(d, x, &change);
            int32_t p = g->sv_pos[q];
            ADD(s->sigma[p], d, &s->sigma[p]);
            if (s->sigma[p] > s->max_sigma) s->max_sigma = s->sigma[p];
            s->hash_sigma += (uint64_t)d * mix(p);
            wrote = 1;
            // The attention of the next round starts from the new sigma and this x.
            attention(g, s, v, change, s->ynext, s->nmark, &s->n_ynext);
        }
    }
    for (int32_t c = 0; c < n_pending; c++) {
        int32_t i = s->pending[c];
        int64_t y = s->pending_y[c];
        // After an overflow, y can be a wrong number. Thus the difference is checked too.
        int64_t dy;
        SUB(y, s->y[i], &dy);
        s->changed[s->n_changed] = i;
        s->delta[s->n_changed++] = dy;
        s->hash_y += (uint64_t)dy * mix(i);
        s->y_active += (s->y[i] == 0) - (y == 0);
        if (g->sv_ptr[i + 1] > g->sv_ptr[i]) {
            if (s->y[i] == 0) {
                s->place[i] = s->n_values;
                s->values[s->n_values++] = i;
            } else if (y == 0) {
                int32_t last = s->values[--s->n_values];
                s->values[s->place[i]] = last;
                s->place[last] = s->place[i];
            }
        }
        s->y[i] = y;
    }
    return wrote || s->n_changed > 0;
}

// Set each y to 0. The next round calculates the y of these neurons again.
static void state_wipe(const graph_t *g, state_t *s) {
    for (int32_t i = 0; i < g->n; i++) {
        if (!s->y[i]) continue;
        s->changed[s->n_changed] = i;
        s->delta[s->n_changed++] = -s->y[i];
        s->hash_y -= (uint64_t)s->y[i] * mix(i);
        s->y[i] = 0;
        if (!s->nmark[i]) {
            s->nmark[i] = 1;
            s->ynext[s->n_ynext++] = i;
        }
    }
    s->y_active = 0;
    s->n_values = 0;
}

// Run `count` puzzles. `tokens` is a table with one line of `width` tokens for each puzzle. The
// puzzle k reads the first `lengths[k]` tokens of its line. `max_rounds` is a limit of rounds
// for each puzzle, or 0 for no limit. For each puzzle:
// - `rounds` gets the number of the first round with no token that did not change the state, or
//   -1 if the limit came first.
// - `watched` gets, for each neuron of `watch`, the number of rounds in which it had an output.
// - `active` gets 1 for each neuron of `read` that has an output at the end.
// - `totals` gets 6 numbers: the sum of the numbers of neurons with x > 0 in each round, the same
//   for y, the largest synapse, the largest number of neurons with x > 0 in one round, the same
//   for y, and the number of times that the run set each y to 0 (see `wipe`).
//
// `wipe` is a neuron, or -1. It is for a test of the memory: each time this neuron starts to
// have an output, the run sets each y to 0 after the round. It does not do this two times in a
// row: the next time, it lets the model go on.
int bdh_run(const graph_t *g, int64_t count, const uint8_t *tokens, int64_t width,
            const int64_t *lengths, int64_t max_rounds, int32_t n_watch, const int32_t *watch,
            int32_t n_read, const int32_t *read, int32_t wipe, int64_t *rounds, int64_t *watched,
            uint8_t *active, int64_t *totals) {
    state_t *s = state_new(g);
    if (!s) return NO_MEMORY;
    int status = 0;
    for (int64_t puzzle = 0; puzzle < count && !status; puzzle++) {
        const uint8_t *sequence = tokens + puzzle * width;
        int64_t length = lengths[puzzle];
        state_start(g, s);
        int64_t *seen = watched + puzzle * n_watch;
        int64_t *total = totals + puzzle * 6;
        int64_t round = 0, starts = 0;
        int was_active = 0;
        for (int32_t w = 0; w < n_watch; w++) seen[w] = 0;
        for (int32_t k = 0; k < 6; k++) total[k] = 0;
        rounds[puzzle] = -1;
        while (max_rounds <= 0 || round < max_rounds) {
            // A round with a token does not end the run, also if it changes nothing.
            int reads = round < length;
            if (reads) state_read(g, s, round, sequence[round]);
            round++;
            int changed = state_round(g, s) || reads;
            if (s->overflow) {
                status = OVERFLOW;
                break;
            }
            // The numbers of a round count also for the round that changed nothing.
            total[0] += s->x_active;
            total[1] += s->y_active;
            if (s->x_active > total[3]) total[3] = s->x_active;
            if (s->y_active > total[4]) total[4] = s->y_active;
            for (int32_t w = 0; w < n_watch; w++) seen[w] += s->y[watch[w]] > 0;
            if (!changed) {
                rounds[puzzle] = round;
                break;
            }
            if (wipe >= 0) {
                int is_active = s->y[wipe] > 0;
                if (is_active && !was_active && (++starts & 1)) {
                    state_wipe(g, s);
                    total[5]++;
                    is_active = 0;
                }
                was_active = is_active;
            }
        }
        for (int32_t r = 0; r < n_read; r++) active[puzzle * n_read + r] = s->y[read[r]] > 0;
        total[2] = s->max_sigma;
    }
    state_free(s);
    return status;
}

// Run one puzzle of `length` tokens for `n_rounds` rounds. After each round, write 3 checksums:
// of x, of y and of sigma. The test compares them with the checksums of the reference kernel.
int bdh_trace(const graph_t *g, const uint8_t *tokens, int64_t length, int64_t n_rounds,
              uint64_t *sums) {
    state_t *s = state_new(g);
    if (!s) return NO_MEMORY;
    state_start(g, s);
    for (int64_t round = 0; round < n_rounds && !s->overflow; round++) {
        if (round < length) state_read(g, s, round, tokens[round]);
        state_round(g, s);
        sums[round * 3] = s->hash_x;
        sums[round * 3 + 1] = s->hash_y;
        sums[round * 3 + 2] = s->hash_sigma;
    }
    int status = s->overflow ? OVERFLOW : 0;
    state_free(s);
    return status;
}

// Run one puzzle of `length` tokens for `n_rounds` rounds. After each round, write the y of
// each neuron of `read` and, for each set of neurons, the number of its neurons with y > 0. The
// set k has the neurons `members[set_ptr[k]]` to `members[set_ptr[k + 1] - 1]`. `wipe` is a
// neuron, or -1, with the rule of `bdh_run`. The numbers of a round are from before its wipe.
int bdh_record(const graph_t *g, const uint8_t *tokens, int64_t length, int64_t n_rounds,
               int32_t n_read, const int32_t *read, int32_t n_sets, const int64_t *set_ptr,
               const int32_t *members, int32_t wipe, int64_t *y, int64_t *counts) {
    state_t *s = state_new(g);
    if (!s) return NO_MEMORY;
    state_start(g, s);
    int64_t starts = 0;
    int was_active = 0;
    for (int64_t round = 0; round < n_rounds && !s->overflow; round++) {
        if (round < length) state_read(g, s, round, tokens[round]);
        state_round(g, s);
        for (int32_t r = 0; r < n_read; r++) y[round * n_read + r] = s->y[read[r]];
        for (int32_t k = 0; k < n_sets; k++) {
            int64_t active = 0;
            for (int64_t m = set_ptr[k]; m < set_ptr[k + 1]; m++) active += s->y[members[m]] > 0;
            counts[round * n_sets + k] = active;
        }
        if (wipe >= 0) {
            int is_active = s->y[wipe] > 0;
            if (is_active && !was_active && (++starts & 1)) {
                state_wipe(g, s);
                is_active = 0;
            }
            was_active = is_active;
        }
    }
    int status = s->overflow ? OVERFLOW : 0;
    state_free(s);
    return status;
}

// Run one puzzle of `length` tokens for `n_rounds` rounds, as `bdh_record` does. The result is
// a list of the outputs of the neurons of `read` that are not 0, in the order of the rounds.
// An entry of `lines` has three numbers: the round (from 0), the place of the neuron in `read`
// and its y. `found` gets the number of these outputs. The function writes the first `capacity`
// of them. `wipe` is a neuron, or -1, with the rule of `bdh_run`. The y of a round is from
// before its wipe.
int bdh_firings(const graph_t *g, const uint8_t *tokens, int64_t length, int64_t n_rounds,
                int32_t n_read, const int32_t *read, int32_t wipe, int64_t capacity,
                int64_t *lines, int64_t *found) {
    state_t *s = state_new(g);
    if (!s) return NO_MEMORY;
    state_start(g, s);
    int64_t starts = 0, count = 0;
    int was_active = 0;
    for (int64_t round = 0; round < n_rounds && !s->overflow; round++) {
        if (round < length) state_read(g, s, round, tokens[round]);
        state_round(g, s);
        for (int32_t r = 0; r < n_read; r++) {
            int64_t value = s->y[read[r]];
            if (!value) continue;
            if (count < capacity) {
                lines[3 * count] = round;
                lines[3 * count + 1] = r;
                lines[3 * count + 2] = value;
            }
            count++;
        }
        if (wipe >= 0) {
            int is_active = s->y[wipe] > 0;
            if (is_active && !was_active && (++starts & 1)) {
                state_wipe(g, s);
                is_active = 0;
            }
            was_active = is_active;
        }
    }
    *found = count;
    int status = s->overflow ? OVERFLOW : 0;
    state_free(s);
    return status;
}
