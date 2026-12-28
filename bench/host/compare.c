/*
 * Compare two ABI-compatible SIMD builds in the same process. Compile the
 * baseline with its public symbols renamed to old_* (see compare.md).
 *
 *   compare di.raw capture.namb...           exact output and in-place checks
 *   compare --time di.raw capture.namb      alternating timed pairs
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "namb_reader.h"
#ifdef A2_FULL
#include "nam_a2full.h"
#define API(x) nam_a2full_##x
#define LIMIT NAM_A2FULL_MAX_BUFFER_SIZE
#define CHECK namb_check_a2full
#else
#include "nam_a2lite.h"
#define API(x) nam_a2lite_##x
#define LIMIT NAM_A2LITE_MAX_BUFFER_SIZE
#define CHECK namb_check_a2lite
#endif

void old_init(API(t)*, const API(weights_t)*, API(state_t)*);
void old_prewarm(API(t)*);
void old_process(API(t)*, const float* const*, float* const*, int);
const char* old_instruction_set(void);

enum { FRAMES = 24000, PAIRS = 31 };
static API(weights_t) weights;
/* Reinitialize the same storage for both runs so alignment cannot
 * favor either build. Keep their output buffers separate for memcmp. */
static API(state_t) state;
static API(t) inst;
static float input[FRAMES], output[2][FRAMES];
static void (*const process[2])(API(t)*, const float* const*, float* const*, int) = {old_process, API(process)};

static double now(void)
{
#ifdef _WIN32
    LARGE_INTEGER tick, freq;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&tick);
    return (double)tick.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int order(const void* a, const void* b)
{
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

/* Block 0 cycles through all sizes, with the candidate processing in place.
 * The DI crosses the receptive field and wraps even the longest histories. */
static double render(int version, int block)
{
    if (version) {
        API(init)(&inst, &weights, &state);
        API(prewarm)(&inst);
    } else {
        old_init(&inst, &weights, &state);
        old_prewarm(&inst);
    }

    float* dest = output[version];
    const int in_place = !block && version;
    if (in_place)
        memcpy(dest, input, sizeof(input));
    else
        memset(dest, version ? 0x55 : 0xaa, sizeof(input));
    int next = 1;
    const double start = now();
    for (int i = 0; i < FRAMES;) {
        int n = block ? block : next;
        if (!block)
            next = next == LIMIT ? 1 : next + 1;
        if (n > FRAMES - i)
            n = FRAMES - i;
        float* out = dest + i;
        const float* in = in_place ? out : input + i;
        process[version](&inst, &in, &out, n);
        i += n;
    }
    return (now() - start) * 1e9 / FRAMES;
}

static int compare(int block, int timing)
{
    double elapsed[2][PAIRS], ratio[PAIRS];
    for (int pair = 0; pair < (timing ? PAIRS + 2 : 1); pair++) {
        const int first = pair % 2, other = 1 - first;
        double t[2];
        t[first] = render(first, block);
        t[other] = render(other, block);
        if (memcmp(output[0], output[1], sizeof(input)) != 0) {
            fprintf(stderr, "Output mismatch at block size %d\n", block);
            return 1;
        }
        if (pair >= 2) {
            elapsed[0][pair - 2] = t[0];
            elapsed[1][pair - 2] = t[1];
            ratio[pair - 2] = t[0] / t[1];
        }
    }
    if (timing) {
        for (int v = 0; v < 2; v++)
            qsort(elapsed[v], PAIRS, sizeof(double), order);
        qsort(ratio, PAIRS, sizeof(double), order);
        printf("%3d %8.2f %8.2f ns/sample  paired %.3fx (p20 %.3fx, p80 %.3fx)\n", block,
               elapsed[0][PAIRS / 2], elapsed[1][PAIRS / 2], ratio[PAIRS / 2], ratio[PAIRS / 5], ratio[4 * PAIRS / 5]);
    }
    return 0;
}

int main(int argc, char** argv)
{
    const int timing = argc > 1 && strcmp(argv[1], "--time") == 0;
    if (argc < 3 + timing)
        return 2;
    FILE* f = fopen(argv[1 + timing], "rb");
    if (!f || fread(input, sizeof(float), FRAMES, f) != FRAMES)
        return 2;
    fclose(f);
    for (int i = 2 + timing; i < argc; i++) {
        static float data[16384];
        f = fopen(argv[i], "rb");
        if (!f)
            return 2;
        size_t size = fread(data, 1, sizeof(data), f);
        fclose(f);
        namb_model_t m;
        if (namb_parse(data, size, &m) != NAMB_OK || namb_verify_crc(data, size) != NAMB_OK ||
            CHECK(&m) != NAMB_OK || API(load_weights)(&weights, m.weights, (int)m.weight_count))
            return 2;
        printf("%s (%s, then %s)\n", argv[i], old_instruction_set(), API(instruction_set)());
        if (timing) {
            const int blocks[] = {8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 31, 32, 48, 64};
            for (size_t j = 0; j < sizeof(blocks) / sizeof(blocks[0]); j++)
                if (blocks[j] <= LIMIT && compare(blocks[j], 1))
                    return 1;
        } else {
            for (int block = 0; block <= LIMIT; block++)
                if (compare(block, 0))
                    return 1;
            printf("  blocks 1..%d and varying in-place: identical\n", LIMIT);
        }
    }
    return 0;
}
