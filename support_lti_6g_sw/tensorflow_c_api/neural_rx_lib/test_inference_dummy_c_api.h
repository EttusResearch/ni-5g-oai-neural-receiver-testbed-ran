#ifndef TEST_INFERENCE_DUMMY_C_API_H
#define TEST_INFERENCE_DUMMY_C_API_H 

#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ndims 4

void create_input_data_float(const int64_t dims_in[],
                             float **rx_fd_iq_data_in,
                             float **tx_pilot_iq_data_in,
                             float **channel_est_iq_data_in,
                             float value);

void SetupInference(const int64_t dims_in[], const int64_t dims_out[]);

int RunInference(float *rx_fd_iq_data,
                 float *tx_pilot_iq_data,
                 float *channel_est_iq_data,
                 float **outputData,
                 size_t *out_size,
                 int runWarmup);

void AddInput(const char *op_name,
              int op_out_id,
              int input_id,
              const int64_t dims_in[ndims],
              const int ndimsIn);

int FreeInferenceMemory();

extern int inferenceEnabled;
extern int batch_size;
extern float *rx_fd_iq_data;
extern float *tx_pilot_iq_data;
extern float *channel_est_iq_data;
extern float *outputData;
extern size_t out_size;

// TTI, OFDM Symbols, Subcarriers, IQ dimensions
static const int numTTIs = 1;
static const int numPRBs = 6;
static const int numOFDMSymbols = 13;
static const int numLLRs = 6;
static const int64_t dims_in[ndims]  = {numTTIs, numOFDMSymbols, numPRBs * 12, 2};
static const int64_t dims_out[ndims] = {numTTIs, numOFDMSymbols, numPRBs * 12, numLLRs};
static const int64_t in_size = dims_in[0] * dims_in[1] * dims_in[2] * dims_in[3];

#ifdef __cplusplus
}
#endif

#endif