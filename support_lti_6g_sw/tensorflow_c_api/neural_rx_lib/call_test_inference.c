// This line **must** come **before** including <time.h> in order to
// bring in the POSIX functions such as `clock_gettime() from <time.h>`!
#define _POSIX_C_SOURCE 199309L

#include <errno.h>  // `errno`
#include <stdint.h> // `UINT64_MAX`
#include <string.h> // `strerror(errno)`
#include <time.h>   // `clock_gettime()` and `timespec_get()`
#include <inttypes.h>

#include "test_inference_dummy_c_api.h"

/// Convert seconds to nanoseconds
#define SEC_TO_NS(sec) ((sec)*1000000000)

int main() {
  uint64_t nanoseconds[1000] = {0};
  int n_iter =  sizeof(nanoseconds) / sizeof(nanoseconds[0]);
  printf("Number of Iterations: %i\n", n_iter);
  struct timespec ts1, ts2;
  int return_code = clock_gettime(CLOCK_MONOTONIC_RAW, &ts1);
  if (return_code == -1)
  {
      printf("Failed to obtain timestamp. errno = %i: %s\n", errno, 
          strerror(errno));
      nanoseconds[0] = UINT64_MAX; // use this to indicate error
  }
  else
  {
      // `ts` now contains your timestamp in seconds and nanoseconds! To 
      // convert the whole struct to nanoseconds, do this:
      nanoseconds[0] = SEC_TO_NS((uint64_t)ts1.tv_sec) + (uint64_t)ts1.tv_nsec;
  }
  printf("nanoseconds %" PRIu64 "\n", nanoseconds[0]);

  inferenceEnabled = 0;

  float value = 1.0;
  printf("Before create_input_data_float\n");
  create_input_data_float(dims_in,
                          &rx_fd_iq_data,
                          &tx_pilot_iq_data,
                          &channel_est_iq_data,
                          value); 
  printf("After create_input_data_float\n");
  // check for any errors
  // if (data_arr == NULL) {
  //   printf("Error: cannot create data_arr data\n");
  //   return -1;
  // }
  // for (int jj=0; jj<5; jj++) printf("data_arr %f ", data_arr[jj]);

  //outputData = calloc(batch_size, 4);
  // Later adapt this for changing values
  // data_arr2 = create_input_data_float(batch_size, 1);
  //value = 2.0;
  //create_input_data_float(dims_in, rx_fd_iq_data, tx_pilot_iq_data, channel_est_iq_data, value); 
  // // check for any errors
  // if (data_arr2 == NULL) {
  //   printf("Error: cannot create data_arr2 data\n");
  //   return -1;
  // }
  // for (int jj=0; jj<5; jj++) printf("data_arr2 %f ", data_arr2[jj]);

  // printf("\n");

  SetupInference(dims_in,dims_out);
  int WARMUP_FLAG = 1;
  for (int jj=0; jj<n_iter; jj++) {
  //while (1) {
    // Todo BBa: regular model call
    // ---------------------------------------------------WARM-UP   Phase------------------------------------------------
    return_code = clock_gettime(CLOCK_MONOTONIC_RAW, &ts1);
    RunInference(rx_fd_iq_data,
                 tx_pilot_iq_data,
                 channel_est_iq_data,
                 &outputData,
                 &out_size,
                 WARMUP_FLAG);
    return_code = clock_gettime(CLOCK_MONOTONIC_RAW, &ts2);
    nanoseconds[jj] = SEC_TO_NS((uint64_t)ts2.tv_sec) + (uint64_t)ts2.tv_nsec;
    nanoseconds[jj] -= ((SEC_TO_NS((uint64_t)ts1.tv_sec) + (uint64_t)ts1.tv_nsec));
    //printf("nanoseconds %" PRIu64 "\n", nanoseconds[jj]);
    // for (int ii=0; ii<10; ii++) printf("%f\n", outputData[ii]);
  }
  // ---------------------------------------------------WARM-UP   Phase------------------------------------------------
  // ---------------------------------------------------Inference Phase------------------------------------------------
  for (int jj=0; jj<n_iter; jj++) {
    return_code = clock_gettime(CLOCK_MONOTONIC_RAW, &ts1);
    RunInference(rx_fd_iq_data,
                 tx_pilot_iq_data,
                 channel_est_iq_data,
                 &outputData,
                 &out_size,
                 !WARMUP_FLAG);
    return_code = clock_gettime(CLOCK_MONOTONIC_RAW, &ts2);


    nanoseconds[jj] = SEC_TO_NS((uint64_t)ts2.tv_sec) + (uint64_t)ts2.tv_nsec;
    nanoseconds[jj] -= ((SEC_TO_NS((uint64_t)ts1.tv_sec) + (uint64_t)ts1.tv_nsec));
    printf("nanoseconds %" PRIu64 "\n", nanoseconds[jj]);
    // for (int ii=0; ii<10; ii++) printf("%f\n", outputData[ii]);
  }
  // ---------------------------------------------------Inference Phase------------------------------------------------

    // printf("\n");
    // for (int ii=0; ii<10; ii++) printf("%f ", outputData[ii]);
    // printf("\n");

    //RunInference(data_arr2, outputData, &out_size);
    //
    //printf("\n");
    //for (int ii=0; ii<10; ii++) printf("%f ", outputData[ii]);
    //printf("\n");
  

  FreeInferenceMemory();

  //free(outputData);
  return 0;
}