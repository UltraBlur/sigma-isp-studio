/* Test-only harness: print exactly what jf_unpack derives from a payload,
 * so the Python port can be diffed field by field.  Includes the read-only
 * upstream jfit.c; it changes nothing in it. */
#include <stdio.h>
#include <stdlib.h>
#define JF_TEST 1
#include "../../fpSup/fpSup/lut/native/jfit.c"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    static uint8_t pay[JF_PAY_KN + 16];
    if (fread(pay, 1, sizeof pay, f) != sizeof pay) return 4;
    fclose(f);
    static float P[JF_NP], tone[3 * JF_NTONE];
    jf_unpack(pay, P, tone);
    for (int i = 0; i < JF_NP; i++) printf("P %d %.9g\n", i, P[i]);
    for (int i = 0; i < 3 * JF_NTONE; i++) printf("T %d %.9g\n", i, tone[i]);
    return 0;
}
