/* Host check: compare the first notes after reset to a literal silent
 * pre-roll, then time reset + prewarm. These are not board timings. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "a2_engine.h"

static void play(float* out, int frames)
{
    unsigned seed = 41;
    for (int i = 0; i < frames;) {
        float in[A2_MAX_FRAMES];
        int n = 1 + (int)((seed >> 16) % A2_MAX_FRAMES);
        if (n > frames - i) n = frames - i;
        for (int k = 0; k < n; ++k) {
            seed = 1664525u * seed + 1013904223u;
            in[k] = (float)(seed >> 8) * 0x1p-24f - 0.5f;
        }
        a2_process(in, out + i, n);
        i += n;
    }
}

int main(int argc, char** argv)
{
    static float file[32768], expected[8192], actual[8192];
    if (argc < 2) return 2;
    for (int arg = 1; arg < argc; ++arg) {
        FILE* f = fopen(argv[arg], "rb");
        if (!f) return 1;
        size_t bytes = fread(file, 1, sizeof(file), f);
        fclose(f);
        if (a2_load(file, (uint32_t)bytes, 1, NULL)) return 1;

        /* Start from non-silent history so a broken prewarm cannot
         * contaminate both sides of the comparison. */
        const int frames = (int)(sizeof(expected) / sizeof(*expected));
        play(actual, frames);
        const float silence[A2_MAX_FRAMES] = {0};
        float discard[A2_MAX_FRAMES];
        const int warm = a2_model() == A2_LITE ? NAM_A2LITE_PREWARM_SAMPLES : NAM_A2FULL_PREWARM_SAMPLES;
        for (int left = warm; left > 0; left -= A2_MAX_FRAMES)
            a2_process(silence, discard, left < A2_MAX_FRAMES ? left : A2_MAX_FRAMES);
        play(expected, frames);
        a2_reset();
        play(actual, frames);
        for (int i = 0; i < frames; ++i) {
            uint32_t bits;
            memcpy(&bits, actual + i, sizeof(bits));
            if ((bits & 0x7f800000u) == 0x7f800000u || memcmp(actual + i, expected + i, sizeof(float))) {
                fprintf(stderr, "%s frame %d: %.9g vs %.9g\n", argv[arg], i, actual[i], expected[i]);
                return 1;
            }
        }

        int calls = 0;
        clock_t start = clock(), ticks;
        do {
            a2_reset();
            ++calls;
            clock_t now = clock();
            if (start == (clock_t)-1 || now == (clock_t)-1) return 1;
            ticks = now - start;
        } while (ticks < CLOCKS_PER_SEC / 10);
        printf("%s: %d samples identical, reset + prewarm %.3f us (%d calls)\n",
               argv[arg], frames, 1e6 * ticks / CLOCKS_PER_SEC / calls, calls);
    }
    return 0;
}
