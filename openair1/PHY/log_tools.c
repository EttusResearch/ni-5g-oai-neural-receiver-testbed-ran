#include "log_tools.h"
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#include <sys/time.h>
#include <string.h>
#include "PHY/TOOLS/tools_defs.h"

long get_nanos(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (long)ts.tv_sec * 1000000000L + ts.tv_nsec;
}

// Write integer 16 data to file 
int write_data_to_file_U64(uint64_t *data_source, uint32_t buffer_length, char *filename) {
  // declare a pointer to a FILE structure
  FILE *fp;
  // open the file for writing
  fp = fopen(filename, "w");
  // check if the file was opened successfully
  if (fp == NULL) {
      printf("Error: could not open file\n");
      return 1;
  }
  // loop through the array elements
  for (int i = 0; i < buffer_length; i++) {
      // write each element to the file with a newline
      fprintf(fp, "%lu\n", data_source[i]);
  }
  // close the file
  fclose(fp);
  return 0;
}

void build_file_name_w_timestamp(char filename [], char prefix_[])
{
  // initlization to measure time stamp --This part should be moved to inilization part
  time_t my_time;
  struct tm * timeinfo; 
  time (&my_time);
  struct timeval tv;

  // get time stamp
  timeinfo = localtime (&my_time);
  gettimeofday(&tv,NULL);
  // Add time stamp: yyyy mm dd hh mm ss msec
  uint16_t year = timeinfo->tm_year+1900;
  uint8_t   mon = timeinfo->tm_mon+1;
  uint8_t  mday = timeinfo->tm_mday;
  uint8_t  hour = timeinfo->tm_hour;
  uint8_t   min = timeinfo->tm_min;
  uint8_t   sec = timeinfo->tm_sec;
  uint16_t msec = (tv.tv_usec/1000);
  
  sprintf(filename, "%s_%d_%d_%d_%d_%d_%d_%d.txt", prefix_, year, mon, mday, hour, min, sec, msec);
}

// Get Time Stamp in microseconds in YYYYMMDDHHMMSSmmmuuu format
char* get_time_stamp_usec(char time_stamp_str[]){
  // initialization to measure time stamp --This part should be moved to inilization part
  time_t my_time;
  struct tm * timeinfo; 
  time (&my_time);
  struct timeval tv;

  // get time stamp
  timeinfo = localtime (&my_time);
  gettimeofday(&tv,NULL);
  // Add time stamp: yyyy mm dd hh mm ss msec
  uint16_t year= timeinfo->tm_year+1900;
  uint8_t mon= timeinfo->tm_mon+1;
  uint8_t mday= timeinfo->tm_mday;
  uint8_t hour= timeinfo->tm_hour;
  uint8_t min= timeinfo->tm_min;
  uint8_t sec= timeinfo->tm_sec;
  uint16_t usec= (tv.tv_usec);
  //printf ("Time stamp: %d_%d_%d_%d_%d_%d_%d \n",year,mon,mday,hour,min,sec,usec);
  //sprintf(time_stamp_str, "%d_%d_%d_%d_%d_%d_%d",year,mon,mday,hour,min,sec,usec);
  sprintf(time_stamp_str, "%04d%02d%02d%02d%02d%02d%06d", year, mon, mday, hour, min, sec, usec);

  return time_stamp_str;
}

// Function to convert timestamp string to integer
int convert_time_stamp_to_int(const char* timestamp) {
    return atoi(timestamp);
}

int split_time_stamp_and_convert_to_int (char time_stamp_str[], int shift,  int length){
    char time_part[length+1]; // Buffer to hold the date part YYYYMMDD or HHMMSSmmm
    // Copy the first 8 or 9 characters (YYYYMMDD) to HHMMSSmmm
    strncpy(time_part, time_stamp_str + shift, length);
    time_part[length] = '\0'; // Null-terminate the string
    // Convert timestamp string to integer
    return convert_time_stamp_to_int(time_part);
}

char* get_file_name_slot_w_timestamp(char filename [], char prefix_[], uint32_t frame, int ulsch_id, int slot, char data_type []){
  // initialization to measure time stamp --This part should be moved to inilization part
  time_t my_time;
  struct tm * timeinfo; 
  time (&my_time);
  struct timeval tv;

  // get time stamp
  timeinfo = localtime (&my_time);
  gettimeofday(&tv,NULL);
  // Add time stamp: yyyy mm dd hh mm ss msec
  uint16_t year= timeinfo->tm_year+1900;
  uint8_t mon= timeinfo->tm_mon+1;
  uint8_t mday= timeinfo->tm_mday;
  uint8_t hour= timeinfo->tm_hour;
  uint8_t min= timeinfo->tm_min;
  uint8_t sec= timeinfo->tm_sec;
  uint16_t msec= (tv.tv_usec)/1000;
  //printf ("Time stamp: %d_%d_%d_%d_%d_%d_%d \n",year,mon,mday,hour,min,sec,msec);
  sprintf(filename, "%s_%d_%d_%d_%d_%d_%d_%d_frame%d_ulschid%d_slot%d_%s.txt", prefix_, year,mon,mday,hour,min,sec,msec, frame, ulsch_id, slot, data_type);
  //printf("%s \n",filename);

  return filename;
}

// To do: combine this function with get_file_name_slot_w_timestamp
char* get_file_name_w_timestamp(char filename [], char prefix_[], uint32_t frame, int ulsch_id, int slot, uint32_t symbol){
  // initlization to measure time stamp --This part should be moved to inilization part
  time_t my_time;
  struct tm * timeinfo; 
  time (&my_time);
  struct timeval tv;

  // get time stamp
  timeinfo = localtime (&my_time);
  gettimeofday(&tv,NULL);
  // Add time stamp: yyyy mm dd hh mm ss msec
  uint16_t year= timeinfo->tm_year+1900;
  uint8_t mon= timeinfo->tm_mon+1;
  uint8_t mday= timeinfo->tm_mday;
  uint8_t hour= timeinfo->tm_hour;
  uint8_t min= timeinfo->tm_min;
  uint8_t sec= timeinfo->tm_sec;
  uint16_t msec= (tv.tv_usec)/1000;
  //printf ("Time stamp: %d_%d_%d_%d_%d_%d_%d \n",year,mon,mday,hour,min,sec,msec);
  
  sprintf(filename, "%s_%d_%d_%d_%d_%d_%d_%d_frame%d_ulschid%d_slot%d_symbol%d.txt", prefix_, year,mon,mday,hour,min,sec,msec, frame, ulsch_id, slot, symbol);
  //printf("%s \n",filename);

  return filename;
}

// Write complex integer 16 data to file 
int write_c16_data_to_file(c16_t *data_source, uint32_t buffer_length,char *filename) {
  // declare a pointer to a FILE structure
  FILE *fp;
  // open the file for writing
  fp = fopen(filename, "w");
  // check if the file was opened successfully
  if (fp == NULL) {
      printf("Error: could not open file\n");
      return 1;
  }
  // loop through the array elements
  for (int i = 0; i < buffer_length; i++) {
      // write each element to the file with a newline
      fprintf(fp, "%d\n", data_source[i].r);
      fprintf(fp, "%d\n", data_source[i].i);
  }
  // close the file
  fclose(fp);
  return 0;
} 

// Write integer 16 data to file 
int write_int16_data_to_file(int16_t *data_source, uint32_t buffer_length,char *filename) {
  // declare a pointer to a FILE structure
  FILE *fp;
  // open the file for writing
  fp = fopen(filename, "w");
  // check if the file was opened successfully
  if (fp == NULL) {
      printf("Error: could not open file\n");
      return 1;
  }
  // loop through the array elements
  for (int i = 0; i < buffer_length; i++) {
      // write each element to the file with a newline
      fprintf(fp, "%d\n", data_source[i]);
  }
  // close the file
  fclose(fp);
  return 0;
} 

// Write float data to file 
int write_float_real_data_to_file(float *data_source, uint32_t buffer_length,char *filename) {
  // declare a pointer to a FILE structure
  FILE *fp;
  // open the file for writing
  fp = fopen(filename, "w");
  // check if the file was opened successfully
  if (fp == NULL) {
      printf("Error: could not open file\n");
      return 1;
  }
  // loop through the array elements
  for (int i = 0; i < buffer_length; i++) {
      // write each element to the file with a newline
      fprintf(fp, "%.19f\n", data_source[i]);
  }
  // close the file
  fclose(fp);
  return 0;
}