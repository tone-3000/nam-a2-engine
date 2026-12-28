/*
 * Accuracy test for the NAM A2 engines.
 *
 * Runs the A2-Lite and A2-Full engines of one target against the reference
 * model (reference/a2_reference.c) and fails if any output differs from it by
 * more than float32 rounding. See README.md.
 *
 *   accuracy [-v] di.raw capture.namb...     test the engines on these captures
 *   accuracy --reference di.raw capture.namb golden.raw
 *                                            check the reference model itself
 *                                            against NeuralAmpModelerCore output
 *
 * di.raw and golden.raw are headerless mono float32 at 48 kHz.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "a2_reference.h"
#include "a2_reference_f32.h"
#include "nam_a2full.h"
#include "nam_a2lite.h"
#include "namb_reader.h"

/* ---------------------------------------------------------------------------
 * Limits.
 *
 * The yardstick is the reference model evaluated in float32 (ref32 below):
 * its distance from the double-precision reference is what float32 rounding
 * costs for that capture and signal. An engine passes a check when its error
 * is within these margins of the yardstick, on both measures:
 *
 *   ESR         error energy / reference energy, in dB
 *   peak error  largest |error| / reference peak
 *
 * The margins cover two correct float32 evaluations that round in a
 * different order.
 * ------------------------------------------------------------------------- */
#define ESR_MARGIN_DB 12.0
#define PEAK_ERROR_MARGIN 4.0

/* The reference model against NeuralAmpModelerCore's float32 output. */
#define REFERENCE_ESR_LIMIT_DB (-130.0)

/* ---------------------------------------------------------------------------
 * The engines under test, behind one interface. Each model gets two
 * instances and two capture slots, enough for the tests that run two
 * engines at once.
 * ------------------------------------------------------------------------- */
typedef struct
{
    const char* name;
    int channels;
    int max_frames;
    int (*load)(int slot, const float* weights, int num_weights);
    void (*start)(int inst, int slot);          /* init + prewarm */
    void (*switch_capture)(int inst, int slot); /* set_weights + reset + prewarm */
    void (*restart)(int inst);                  /* reset + prewarm */
    void (*process)(int inst, const float* in, float* out, int n);
    /* Settle to an input held at x and return the settled output; NULL in an
     * engine without it. */
    float (*prewarm_constant)(int inst, float x);
} engine_t;

/* prewarm_constant is in the engines whose header says so. */
#define HAS_PREWARM_CONSTANT(p)                                                                    \
    static float p##_prewarm_constant(int inst, float x)                                           \
    {                                                                                              \
        return nam_##p##_prewarm_constant(&p##_inst[inst], x);                                     \
    }
#define NO_PREWARM_CONSTANT(p) static float (*const p##_prewarm_constant)(int, float) = NULL;
#ifdef NAM_A2LITE_HAS_PREWARM_CONSTANT
#define PREWARM_CONSTANT_A2LITE(p) HAS_PREWARM_CONSTANT(p)
#else
#define PREWARM_CONSTANT_A2LITE(p) NO_PREWARM_CONSTANT(p)
#endif
#ifdef NAM_A2FULL_HAS_PREWARM_CONSTANT
#define PREWARM_CONSTANT_A2FULL(p) HAS_PREWARM_CONSTANT(p)
#else
#define PREWARM_CONSTANT_A2FULL(p) NO_PREWARM_CONSTANT(p)
#endif

#define DEFINE_ENGINE(p, P, label, ch)                                                             \
    static nam_##p##_weights_t p##_weights[2];                                                     \
    static nam_##p##_t p##_inst[2];                                                                \
    static nam_##p##_state_t p##_state[2];                                                         \
    static int p##_load(int slot, const float* w, int n)                                           \
    {                                                                                              \
        return nam_##p##_load_weights(&p##_weights[slot], w, n);                                   \
    }                                                                                              \
    static void p##_start(int inst, int slot)                                                      \
    {                                                                                              \
        nam_##p##_init(&p##_inst[inst], &p##_weights[slot], &p##_state[inst]);                     \
        nam_##p##_prewarm(&p##_inst[inst]);                                                        \
    }                                                                                              \
    static void p##_switch_capture(int inst, int slot)                                             \
    {                                                                                              \
        nam_##p##_set_weights(&p##_inst[inst], &p##_weights[slot]);                                \
        nam_##p##_reset(&p##_inst[inst]);                                                          \
        nam_##p##_prewarm(&p##_inst[inst]);                                                        \
    }                                                                                              \
    static void p##_restart(int inst)                                                              \
    {                                                                                              \
        nam_##p##_reset(&p##_inst[inst]);                                                          \
        nam_##p##_prewarm(&p##_inst[inst]);                                                        \
    }                                                                                              \
    static void p##_process(int inst, const float* in, float* out, int n)                          \
    {                                                                                              \
        const float* i[1] = {in};                                                                  \
        float* o[1] = {out};                                                                       \
        nam_##p##_process(&p##_inst[inst], i, o, n);                                               \
    }                                                                                              \
    PREWARM_CONSTANT_##P(p)                                                                        \
    static const engine_t p##_engine = {label,       ch,          NAM_##P##_MAX_BUFFER_SIZE,       \
                                        p##_load,    p##_start,   p##_switch_capture,              \
                                        p##_restart, p##_process, p##_prewarm_constant}

DEFINE_ENGINE(a2lite, A2LITE, "A2-Lite", A2_REF_LITE_CHANNELS);
DEFINE_ENGINE(a2full, A2FULL, "A2-Full", A2_REF_FULL_CHANNELS);

/* ---------------------------------------------------------------------------
 * Small helpers
 * ------------------------------------------------------------------------- */
static void die(const char* what, const char* detail)
{
    fprintf(stderr, "accuracy: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(2);
}

static void* xmalloc(size_t n)
{
    void* p = malloc(n ? n : 1);
    if (!p)
        die("out of memory", NULL);
    return p;
}

static void* read_file(const char* path, size_t* size)
{
    FILE* f = fopen(path, "rb");
    if (!f)
        die("cannot open", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* data = xmalloc((size_t)n); /* malloc'd memory is aligned as .namb needs */
    if (fread(data, 1, (size_t)n, f) != (size_t)n)
        die("cannot read", path);
    fclose(f);
    *size = (size_t)n;
    return data;
}

/* Deterministic on every platform: no rand(). */
static uint32_t rng_state;
static void rng_seed(uint32_t seed)
{
    rng_state = seed ? seed : 1u;
}
static double rng_uniform(void) /* [-1, 1) */
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (double)rng_state / 2147483648.0 - 1.0;
}

static const char* base_name(const char* path)
{
    const char* slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

/* ---------------------------------------------------------------------------
 * The test signal: a guitar DI followed by signals a DI does not contain.
 * ------------------------------------------------------------------------- */
enum { RATE = 48000, DI_FRAMES = 24000, PART_FRAMES = 8000 };

typedef struct
{
    const char* name;
    int start, frames;
} part_t;

typedef struct
{
    float* x;
    int frames;
    part_t parts[8];
    int num_parts;
} signal_t;

static float* add_part(signal_t* s, const char* name, int frames)
{
    part_t* p = &s->parts[s->num_parts++];
    p->name = name;
    p->start = s->frames;
    p->frames = frames;
    s->frames += frames;
    return s->x + p->start;
}

static signal_t build_signal(const char* di_path)
{
    size_t di_bytes;
    float* di = read_file(di_path, &di_bytes);
    if (di_bytes / sizeof(float) < DI_FRAMES)
        die("DI file is too short", di_path);

    signal_t s = {0};
    s.x = xmalloc((DI_FRAMES + 7 * 2 * PART_FRAMES) * sizeof(float));
    float* x;

    x = add_part(&s, "guitar DI", DI_FRAMES);
    memcpy(x, di, DI_FRAMES * sizeof(float));
    free(di);

    /* The model's state decays towards zero: denormals, if nothing flushes them. */
    x = add_part(&s, "silence", PART_FRAMES);
    memset(x, 0, PART_FRAMES * sizeof(float));

    x = add_part(&s, "impulses", PART_FRAMES);
    memset(x, 0, PART_FRAMES * sizeof(float));
    for (int i = 0, sign = 1; i < PART_FRAMES; i += 1601, sign = -sign)
        x[i] = (float)sign;

    /* 20 Hz to 20 kHz at 0.9 of full scale. */
    x = add_part(&s, "sine sweep", 2 * PART_FRAMES);
    {
        const double two_pi = 6.283185307179586, n = 2 * PART_FRAMES;
        const double k = log(20000.0 / 20.0);
        for (int i = 0; i < 2 * PART_FRAMES; i++) {
            const double phase = two_pi * 20.0 * (n / RATE) / k * (exp(k * i / n) - 1.0);
            x[i] = (float)(0.9 * sin(phase));
        }
    }

    rng_seed(0x5eed0001u);
    x = add_part(&s, "noise, full scale", PART_FRAMES);
    for (int i = 0; i < PART_FRAMES; i++)
        x[i] = (float)rng_uniform();

    x = add_part(&s, "noise, -80 dB", PART_FRAMES);
    for (int i = 0; i < PART_FRAMES; i++)
        x[i] = (float)(1e-4 * rng_uniform());

    x = add_part(&s, "DC steps", PART_FRAMES);
    for (int i = 0; i < PART_FRAMES; i++)
        x[i] = (i / 2000) % 2 ? -0.5f : 0.5f;

    x = add_part(&s, "silence", PART_FRAMES);
    memset(x, 0, PART_FRAMES * sizeof(float));
    return s;
}

/* ---------------------------------------------------------------------------
 * Running and comparing
 * ------------------------------------------------------------------------- */

/* Process x[0..n) on one instance. block > 0: that many frames per call;
 * block == 0: a different size on every call, from 1 to the engine's largest. */
static void run(const engine_t* e, int inst, const float* x, float* y, int n, int block)
{
    uint32_t r = 12345u;
    for (int at = 0; at < n;) {
        int frames = block;
        if (frames == 0) {
            r = r * 1103515245u + 12345u;
            frames = 1 + (int)((r >> 16) % (uint32_t)e->max_frames);
        }
        if (frames > n - at)
            frames = n - at;
        e->process(inst, x + at, y + at, frames);
        at += frames;
    }
}

typedef struct
{
    double peak_error; /* largest |error| / reference peak */
    double esr_db;
} error_t;

static error_t measure(const float* y, const double* ref, int n)
{
    double err = 0.0, sig = 0.0, peak = 0.0, worst = 0.0;
    for (int i = 0; i < n; i++) {
        const double e = (double)y[i] - ref[i];
        err += e * e;
        sig += ref[i] * ref[i];
        if (fabs(ref[i]) > peak)
            peak = fabs(ref[i]);
        if (!(fabs(e) <= worst)) /* also catches NaN */
            worst = fabs(e);
    }
    error_t r;
    r.peak_error = worst / peak;
    r.esr_db = 10.0 * log10(err / sig);
    if (!isfinite(r.peak_error) || isnan(r.esr_db)) {
        r.peak_error = INFINITY;
        r.esr_db = INFINITY;
    }
    return r;
}

static int within_limits(error_t e, error_t f)
{
    return e.esr_db <= f.esr_db + ESR_MARGIN_DB && e.peak_error <= f.peak_error * PEAK_ERROR_MARGIN;
}

/* A capture loaded for testing: its weights and the reference output. */
typedef struct
{
    char name[64];
    const engine_t* engine;
    float* weights;
    int num_weights;
    double* ref;   /* the reference model's output for the test signal */
    float* ref32;  /* the same model evaluated in float32 */
    double ref_peak;
} capture_t;

static void compute_reference(capture_t* c, const signal_t* s)
{
    a2_ref_t* m = a2_ref_create(c->engine->channels, c->weights, c->num_weights);
    if (!m)
        die("reference model rejected", c->name);
    a2_ref_prewarm(m);
    c->ref = xmalloc((size_t)s->frames * sizeof(double));
    a2_ref_process(m, s->x, c->ref, s->frames);
    a2_ref_destroy(m);

    a2_ref32_t* m32 = a2_ref32_create(c->engine->channels, c->weights, c->num_weights);
    if (!m32)
        die("reference model rejected", c->name);
    a2_ref32_prewarm(m32);
    double* out32 = xmalloc((size_t)s->frames * sizeof(double));
    a2_ref32_process(m32, s->x, out32, s->frames);
    a2_ref32_destroy(m32);
    c->ref32 = xmalloc((size_t)s->frames * sizeof(float));
    for (int i = 0; i < s->frames; i++)
        c->ref32[i] = (float)out32[i];
    free(out32);

    c->ref_peak = 0.0;
    for (int i = 0; i < s->frames; i++)
        if (!(fabs(c->ref[i]) <= c->ref_peak))
            c->ref_peak = fabs(c->ref[i]);
    if (!isfinite(c->ref_peak) || c->ref_peak < 1e-6)
        die("reference output is silent or not finite: not a usable test capture", c->name);
}

static void free_capture(capture_t* c)
{
    free(c->weights);
    free(c->ref);
    free(c->ref32);
    memset(c, 0, sizeof(*c));
}

static int verbose;
static int failures;

/* One check of engine output y against frames [start, start + frames) of the
 * reference. Printed when it fails, or always with -v. */
static void check(const capture_t* c, const char* what, const float* y, int start, int frames, error_t* worst)
{
    const error_t e = measure(y + start, c->ref + start, frames);
    const error_t f = measure(c->ref32 + start, c->ref + start, frames);
    const int ok = within_limits(e, f);
    if (e.esr_db - f.esr_db > worst->esr_db)
        worst->esr_db = e.esr_db - f.esr_db;
    if (e.peak_error / f.peak_error > worst->peak_error)
        worst->peak_error = e.peak_error / f.peak_error;
    if (!ok)
        failures++;
    if (!ok || verbose)
        printf("    %-12s %-24s ESR %7.1f dB (float32: %7.1f)  peak error %.1e (float32: %.1e)  %s\n", c->name, what,
               e.esr_db, f.esr_db, e.peak_error, f.peak_error, ok ? "ok" : "FAIL");
}

/* Every block size the engine accepts, then sizes that change on every call. */
static void test_block_sizes(const capture_t* c, const signal_t* s, float* y, error_t* worst)
{
    const engine_t* e = c->engine;
    e->start(0, 0);
    for (int block = 0; block <= e->max_frames; block++) {
        e->restart(0);
        run(e, 0, s->x, y, s->frames, block);
        char what[48];
        if (block)
            snprintf(what, sizeof(what), "block %d", block);
        else
            snprintf(what, sizeof(what), "varying blocks");
        check(c, what, y, 0, s->frames, worst);
    }
}

/* Each part of the signal on its own terms: a quiet part is not hidden by a
 * loud one. Parts whose reference output is silent have no ratio to take. */
static void test_signal_parts(const capture_t* c, const signal_t* s, float* y, error_t* worst)
{
    const engine_t* e = c->engine;
    e->restart(0);
    run(e, 0, s->x, y, s->frames, e->max_frames < 48 ? e->max_frames : 48);
    for (int p = 0; p < s->num_parts; p++) {
        const part_t* part = &s->parts[p];
        double peak = 0.0;
        for (int i = 0; i < part->frames; i++)
            if (fabs(c->ref[part->start + i]) > peak)
                peak = fabs(c->ref[part->start + i]);
        if (peak < 1e-4 * c->ref_peak)
            continue;
        check(c, part->name, y, part->start, part->frames, worst);
    }
}

/* A reset part-way through must leave nothing behind. */
static void test_reset(const capture_t* c, const signal_t* s, float* y, error_t* worst)
{
    const engine_t* e = c->engine;
    const int block = e->max_frames < 48 ? e->max_frames : 48;
    e->restart(0);
    run(e, 0, s->x, y, s->frames / 3, block);
    e->restart(0);
    run(e, 0, s->x, y, s->frames, block);
    check(c, "reset mid-stream", y, 0, s->frames, worst);
}

/* Two instances with different captures, called alternately with different
 * block sizes; then one instance switched to the other's capture. Expects a
 * in slot 0 and b in slot 1. */
static void test_two_instances(const capture_t* a, const capture_t* b, const signal_t* s, float* y0, float* y1,
                               error_t* worst)
{
    const engine_t* e = a->engine;
    const int block0 = e->max_frames < 48 ? e->max_frames : 48;
    const int block1 = e->max_frames < 17 ? e->max_frames : 17;
    e->start(0, 0);
    e->start(1, 1);
    for (int at0 = 0, at1 = 0; at0 < s->frames || at1 < s->frames;) {
        if (at0 < s->frames) {
            const int n = s->frames - at0 < block0 ? s->frames - at0 : block0;
            e->process(0, s->x + at0, y0 + at0, n);
            at0 += n;
        }
        if (at1 < s->frames) {
            const int n = s->frames - at1 < block1 ? s->frames - at1 : block1;
            e->process(1, s->x + at1, y1 + at1, n);
            at1 += n;
        }
    }
    check(a, "two instances, first", y0, 0, s->frames, worst);
    check(b, "two instances, second", y1, 0, s->frames, worst);

    e->switch_capture(0, 1);
    run(e, 0, s->x, y0, s->frames, block0);
    check(b, "after switching capture", y0, 0, s->frames, worst);
}

/* prewarm_constant must leave the engine where that much of the constant
 * input leaves the model, and return the output the model has settled to. */
static void test_prewarm_constant(const capture_t* c, const signal_t* s, float* y, error_t* worst)
{
    enum { FRAMES = 8000 };
    static const float inputs[] = {0.25f, -0.6f};
    const engine_t* e = c->engine;
    const int block = e->max_frames < 48 ? e->max_frames : 48;
    float held[A2_REF_PREWARM_SAMPLES];
    double* settle = xmalloc(sizeof(double) * A2_REF_PREWARM_SAMPLES);
    capture_t after = *c; /* the reference for what follows the prewarm */
    after.ref = xmalloc(sizeof(double) * FRAMES);
    after.ref32 = xmalloc(sizeof(float) * FRAMES);
    double* out32 = xmalloc(sizeof(double) * FRAMES);

    for (size_t t = 0; t < sizeof(inputs) / sizeof(inputs[0]); t++) {
        for (int i = 0; i < A2_REF_PREWARM_SAMPLES; i++)
            held[i] = inputs[t];
        a2_ref_t* m = a2_ref_create(e->channels, c->weights, c->num_weights);
        a2_ref_process(m, held, settle, A2_REF_PREWARM_SAMPLES);
        const double settled = settle[A2_REF_PREWARM_SAMPLES - 1];
        a2_ref_process(m, s->x, after.ref, FRAMES);
        a2_ref_destroy(m);
        a2_ref32_t* m32 = a2_ref32_create(e->channels, c->weights, c->num_weights);
        a2_ref32_process(m32, held, settle, A2_REF_PREWARM_SAMPLES);
        const double settled32 = settle[A2_REF_PREWARM_SAMPLES - 1];
        a2_ref32_process(m32, s->x, out32, FRAMES);
        a2_ref32_destroy(m32);
        for (int i = 0; i < FRAMES; i++)
            after.ref32[i] = (float)out32[i];

        char what[48];
        snprintf(what, sizeof(what), "prewarm, input %+.2f", (double)inputs[t]);
        const double got = (double)e->prewarm_constant(0, inputs[t]);
        run(e, 0, s->x, y, FRAMES, block);
        check(&after, what, y, 0, FRAMES, worst);

        /* The returned output, held to the peak-error limit of the frames
         * that follow: one sample is too few to be its own yardstick. */
        double floor32 = fabs(settled32 - settled);
        for (int i = 0; i < FRAMES; i++)
            if (fabs((double)after.ref32[i] - after.ref[i]) > floor32)
                floor32 = fabs((double)after.ref32[i] - after.ref[i]);
        const int ok = fabs(got - settled) <= floor32 * PEAK_ERROR_MARGIN;
        if (!ok)
            failures++;
        if (!ok || verbose)
            printf("    %-12s %-24s returned %.9g, the model settles to %.9g  %s\n", c->name, what, got, settled,
                   ok ? "ok" : "FAIL");
    }
    free(settle);
    free(after.ref);
    free(after.ref32);
    free(out32);
}

/* Everything for one capture. prev is the capture tested before it on the
 * same engine, or NULL. */
static void test_capture(const capture_t* c, const capture_t* prev, const signal_t* s)
{
    const engine_t* e = c->engine;
    float* y0 = xmalloc((size_t)s->frames * sizeof(float));
    float* y1 = xmalloc((size_t)s->frames * sizeof(float));
    const int before = failures;
    error_t worst = {0.0, -INFINITY}; /* relative to float32 */

    if (e->load(0, c->weights, c->num_weights) != 0)
        die("engine rejected the capture", c->name);
    /* A wrong weight count is refused and leaves the loaded capture alone. */
    if (e->load(0, c->weights, c->num_weights - 1) != -1) {
        printf("    %-12s load_weights accepted a wrong weight count  FAIL\n", c->name);
        failures++;
    }

    test_block_sizes(c, s, y0, &worst);
    test_signal_parts(c, s, y0, &worst);
    test_reset(c, s, y0, &worst);
    if (e->prewarm_constant)
        test_prewarm_constant(c, s, y0, &worst);
    if (prev) {
        if (e->load(1, prev->weights, prev->num_weights) != 0)
            die("engine rejected the capture", prev->name);
        test_two_instances(c, prev, s, y0, y1, &worst);
    }

    printf("  %-7s %-14s float32 ESR %6.1f dB   engine, worst check: ESR %+5.1f dB, peak error x%.1f   %s\n", e->name,
           c->name, measure(c->ref32, c->ref, s->frames).esr_db, worst.esr_db, worst.peak_error,
           failures == before ? "ok" : "FAIL");
    free(y0);
    free(y1);
}

/* ---------------------------------------------------------------------------
 * Captures: .namb files, and weights made up here
 * ------------------------------------------------------------------------- */
static capture_t load_namb(const char* path)
{
    size_t size;
    void* data = read_file(path, &size);
    namb_model_t m;
    namb_status_t st = namb_parse(data, size, &m);
    if (st == NAMB_OK)
        st = namb_verify_crc(data, size);
    if (st != NAMB_OK)
        die(path, namb_status_str(st));

    capture_t c = {0};
    if (namb_check_a2lite(&m) == NAMB_OK)
        c.engine = &a2lite_engine;
    else if (namb_check_a2full(&m) == NAMB_OK)
        c.engine = &a2full_engine;
    else
        die("not an A2-Lite or A2-Full capture", path);

    snprintf(c.name, sizeof(c.name), "%s", base_name(path));
    char* dot = strrchr(c.name, '.');
    if (dot)
        *dot = '\0';
    char* model = strstr(c.name, c.engine == &a2lite_engine ? "-a2lite" : "-a2full");
    if (model && model[7] == '\0')
        *model = '\0';

    c.num_weights = (int)m.weight_count;
    c.weights = xmalloc(m.weight_count * sizeof(float));
    memcpy(c.weights, m.weights, m.weight_count * sizeof(float));
    free(data);
    return c;
}

/* Random weights: unlike a trained capture, no weight is small. gain sets
 * how hard the layers are driven. */
static capture_t random_capture(const engine_t* e, uint32_t seed, double gain)
{
    capture_t c = {0};
    c.engine = e;
    snprintf(c.name, sizeof(c.name), "random, x%.2g", gain);
    c.num_weights = a2_ref_weight_count(e->channels);
    c.weights = xmalloc((size_t)c.num_weights * sizeof(float));
    rng_seed(seed);
    const double scale = gain / sqrt(6.0 * e->channels);
    for (int i = 0; i < c.num_weights; i++)
        c.weights[i] = (float)(scale * rng_uniform());
    c.weights[c.num_weights - 1] = 0.25f; /* head_scale */
    return c;
}

/* ---------------------------------------------------------------------------
 * Modes
 * ------------------------------------------------------------------------- */
static int test_engines(const char* di_path, char** paths, int num_paths)
{
    const signal_t s = build_signal(di_path);
    const engine_t* engines[2] = {&a2lite_engine, &a2full_engine};
    int tested = 0;

#ifdef NAM_A2LITE_HAS_INSTRUCTION_SET
    const char* lite = nam_a2lite_instruction_set();
    printf("A2-Lite instruction set: %s\n", lite);
    if (a2lite_engine.max_frames < 25 && strcmp(lite, "avx512") == 0)
        die("A2-Lite reports AVX-512 but cannot process blocks of 25 frames", NULL);
#endif
#ifdef NAM_A2FULL_HAS_INSTRUCTION_SET
    const char* full = nam_a2full_instruction_set();
    printf("A2-Full instruction set: %s\n", full);
    if (a2full_engine.max_frames < 9 && strcmp(full, "avx512") == 0)
        die("A2-Full reports AVX-512 but cannot process blocks of 9 frames", NULL);
#endif

    printf("limits: within %+.0f dB ESR and x%.0f peak error of the model in float32; block sizes 1 to %d\n",
           ESR_MARGIN_DB, PEAK_ERROR_MARGIN, a2lite_engine.max_frames);

    for (int k = 0; k < 2; k++) {
        const engine_t* e = engines[k];
        capture_t prev = {0};
        for (int i = 0; i < num_paths + 3; i++) {
            capture_t c;
            if (i < num_paths) {
                c = load_namb(paths[i]);
                if (c.engine != e) {
                    free_capture(&c);
                    continue;
                }
            } else {
                static const double gains[3] = {0.5, 0.75, 1.0};
                c = random_capture(e, 0xa2000000u + (uint32_t)(k * 16 + i - num_paths), gains[i - num_paths]);
            }
            compute_reference(&c, &s);
            test_capture(&c, prev.weights ? &prev : NULL, &s);
            free_capture(&prev);
            prev = c;
            tested++;
        }
        free_capture(&prev);
    }
    free(s.x);
    printf("accuracy: %d captures, %d failed checks: %s\n", tested, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

/* The reference model against output NeuralAmpModelerCore computed for the
 * same capture and input. */
static int test_reference(const char* in_path, const char* namb_path, const char* golden_path)
{
    size_t in_bytes, golden_bytes;
    float* x = read_file(in_path, &in_bytes);
    float* golden = read_file(golden_path, &golden_bytes);
    if (in_bytes != golden_bytes)
        die("input and golden output differ in length", golden_path);
    const int n = (int)(in_bytes / sizeof(float));

    capture_t c = load_namb(namb_path);
    a2_ref_t* m = a2_ref_create(c.engine->channels, c.weights, c.num_weights);
    if (!m)
        die("reference model rejected", namb_path);
    a2_ref_prewarm(m);
    double* ref = xmalloc((size_t)n * sizeof(double));
    a2_ref_process(m, x, ref, n);
    a2_ref_destroy(m);

    const error_t e = measure(golden, ref, n);
    const int ok = e.esr_db <= REFERENCE_ESR_LIMIT_DB;
    printf("reference vs NeuralAmpModelerCore, %s %s: ESR %.1f dB  peak error %.1e  %s\n", c.engine->name, c.name,
           e.esr_db, e.peak_error, ok ? "ok" : "FAIL");
    free(x);
    free(golden);
    free(ref);
    free_capture(&c);
    return ok ? 0 : 1;
}

int main(int argc, char** argv)
{
    if (argc == 5 && strcmp(argv[1], "--reference") == 0)
        return test_reference(argv[2], argv[3], argv[4]);
    int arg = 1;
    if (arg < argc && strcmp(argv[arg], "-v") == 0) {
        verbose = 1;
        arg++;
    }
    if (argc - arg < 1 || argv[arg][0] == '-') {
        fprintf(stderr, "usage: accuracy [-v] di.raw capture.namb...\n"
                        "       accuracy --reference di.raw capture.namb golden.raw\n");
        return 2;
    }
    return test_engines(argv[arg], argv + arg + 1, argc - arg - 1);
}
