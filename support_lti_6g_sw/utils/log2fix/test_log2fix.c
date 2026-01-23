// gcc test_log2fix.c log2fix.c -o test_log2fix.o
// ./test_log2fix.o
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "log2fix.h"

#define PRECISION 16

int main ()
{
    double scale = 1U << PRECISION;
    double snr_ratio;
    snr_ratio = 7; 
    // check SNR Ratio
    if (snr_ratio < 0) {
        printf("Error: SNR Ratio %f is negative\n", snr_ratio);
        }
    if (snr_ratio >= 1 << (32 - PRECISION)) {
        printf("Error: SNR Ratio %f is too big\n", snr_ratio);
        }
    // calculate SNR
    double snr_dB;
    snr_dB = 10 * log10fix(snr_ratio * scale, PRECISION) / scale; 

    printf("10*log10fix(%f) = %f\n", snr_ratio, snr_dB);

}

