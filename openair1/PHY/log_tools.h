#ifndef __PHY_LOG_TOOLS_H__
#define __PHY_LOG_TOOLS_H__

#include <stdint.h>
#include "PHY/TOOLS/tools_defs.h"

/// Convert seconds to nanoseconds
#define SEC_TO_NS(sec) ((sec)*1000000000)
#define ARR_SIZE 60000

// get nanoseconds
long get_nanos(void);

// Write U64 data to file 
int write_data_to_file_U64(uint64_t *data_source, uint32_t buffer_length, char *filename);
void build_file_name_w_timestamp(char filename [], char prefix_[]);

char* get_time_stamp_usec(char time_stamp_str[]);
int convert_time_stamp_to_int(const char* timestamp);
int split_time_stamp_and_convert_to_int (char time_stamp_str[], int shift,  int length);

char* get_file_name_slot_w_timestamp(char filename [], char prefix_[], uint32_t frame, int ulsch_id, int slot, char data_type []);
char* get_file_name_w_timestamp(char filename [], char prefix_[], uint32_t frame, int ulsch_id, int slot, uint32_t symbol);
int write_c16_data_to_file(c16_t *data_source, uint32_t buffer_length,char *filename);
// Write integer 16 data to file 
int write_int16_data_to_file(int16_t *data_source, uint32_t buffer_length,char *filename);
// Write float data to file 
int write_float_real_data_to_file(float *data_source, uint32_t buffer_length,char *filename);

#endif /*__PHY_LOG_TOOLS_H__ */