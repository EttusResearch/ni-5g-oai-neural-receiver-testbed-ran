#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <signal.h>
#include "database.h"
#include "event.h"
#include "handler.h"
#include "logger/logger.h"
#include "utils.h"
#include "event_selector.h"
#include "configuration.h"

// LTI
#include "shared_memory_config.h"
#include <time.h>
#include <sys/time.h>
#include <unistd.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
//#include <linux/time.h>

// Function to combine bytes
int combine_bytes(const uint8_t *bytes, size_t num_bytes, bool is_little_endian) {
    int result = 0;

    if (is_little_endian) {
        for (size_t i = 0; i < num_bytes; ++i) {
            result |= (bytes[i] << (i * 8));
        }
    } else {
        for (size_t i = 0; i < num_bytes; ++i) {
            result |= (bytes[i] << ((num_bytes - 1 - i) * 8));
        }
    }

    return result;
}

// Function to convert an integer to an array of bytes
void int_to_bytes(int num, uint8_t *bytes, size_t num_bytes, bool is_little_endian) {
    if (is_little_endian) {
        for (size_t i = 0; i < num_bytes; ++i) {
            bytes[i] = (num >> (i * 8)) & 0xFF;
        }
    } else {
        for (size_t i = 0; i < num_bytes; ++i) {
            bytes[num_bytes - 1 - i] = (num >> (i * 8)) & 0xFF;
        }
    }
}

// Function to get the current time
struct timespec get_current_time() {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time;
}

// Function to calculate the time difference in milliseconds
double calculate_time_difference(struct timespec start, struct timespec end) {
    double start_ms = start.tv_sec * 1000.0 + start.tv_nsec / 1000000.0;
    double end_ms = end.tv_sec * 1000.0 + end.tv_nsec / 1000000.0;
    return end_ms - start_ms;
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

void err_exit(char *buf) {
    fprintf(stderr, "%s\n", buf);
    exit(1);
}

// create shared memory
int create_shm(char **addrN, const char *shm_path, int projectId) {
  key_t key;
  if (-1 != open(shm_path, O_CREAT, 0777)) {
        key = ftok(shm_path, projectId);
     } else {
        err_exit("Error: open shared memory");
    }

  if ( key < 0 ) {
    err_exit("Error: ftok error");
  }

  int shm_id;
  shm_id = shmget(key, SHMSIZE, IPC_CREAT | IPC_EXCL | 0664);
  if ( shm_id == -1 ) {
    if ( errno == EEXIST ) {
      printf("Error: shared memeory already exist\n");
      shm_id = shmget(key ,0, 0);
      printf("reference shm_id = %d\n", shm_id);
    } else {
      perror("errno");
      err_exit("shmget error");
    }
  }
  char *addr;
  /* Do not to specific the address to attach
   * and attach for read & write*/
  if ( (addr = shmat(shm_id, 0, 0) ) == (void*)-1) {
    if (shmctl(shm_id, IPC_RMID, NULL) == -1)
      err_exit("Error: shmctl error");
    else {
      printf("Attach shared memory failed\n");
      printf("remove shared memory identifier successful\n");
    }
    err_exit("shmat error");
  }
  *addrN = addr;
  return shm_id;
}

// delete shared memory
void del_shm(char *addr, int shm_id) {
  if ( shmdt(addr) < 0) err_exit("shmdt error");

  if (shmctl(shm_id, IPC_RMID, NULL) == -1)
    err_exit("shmctl error");
  else {
    printf("Remove shared memory identifier successful\n");
  }
}
/* this function sends the activated traces to the nr-softmodem */
void activate_traces(int socket, int number_of_events, int *is_on)
{
  char t = 1;
  if (socket_send(socket, &t, 1) == -1 ||
      socket_send(socket, &number_of_events, sizeof(int)) == -1 ||
      socket_send(socket, is_on, number_of_events * sizeof(int)) == -1)
    abort();
}

void usage(void)
{
  printf(
"options:\n"
"    -d <database file>        this option is mandatory\n"
"    -ip <host>                connect to given IP address (default %s)\n"
"    -p <port>                 connect to given port (default %d)\n",
  DEFAULT_REMOTE_IP,
  DEFAULT_REMOTE_PORT
  );
  exit(1);
}

// check if the slot is empty, only zeros
/*
int check_non_empty_slot(int a[], int size) {  
      int i;
      int non_empty_slot = 0;

      for (i = 0; i < size; i++){ 
          if (a[i] != 0){ 
            non_empty_slot = 1;
            break;
          } 
      } 
      return non_empty_slot;
  }
*/
// class to store the message and the action to enable capture selected data 
// 0: do not record message
// 1: record message
struct trace_struct {
  char on_off_name[100];
  int on_off_action;
};

// struct for default OAI supported trace messages
// you need to define the vararibles of each message
typedef struct {
  /* 5G NR Data recording traces */
  /* NR Ul TD data */
  int nr_ul_td_iq_gnb_id;
  int nr_ul_td_iq_frame;
  int nr_ul_td_iq_slot;
  int nr_ul_td_iq_antenna;
  int nr_ul_td_iq_data;
  /* NR Ul FD data */
  int nr_ul_fd_iq_frame;
  int nr_ul_fd_iq_slot;
  int nr_ul_fd_iq_antenna;
  int nr_ul_fd_iq_data;
  /* NR Dl FD data */
  int nr_dl_fd_iq_gnb_id;
  int nr_dl_fd_iq_frame;
  int nr_dl_fd_iq_slot;
  int nr_dl_fd_iq_antenna;
  int nr_dl_fd_iq_data;
  /* NR Ul FD channel estimate data */
  int nr_ul_fd_chest_gnb_id;
  int nr_ul_fd_chest_rnti;
  int nr_ul_fd_chest_frame;
  int nr_ul_fd_chest_subframe;
  int nr_ul_fd_chest_antenna;
  int nr_ul_fd_chest_data; 

  /* NR UE_PHY_PDSCH_IQ */
  int UE_PHY_PDSCH_IQ_gnb_id;
  int UE_PHY_PDSCH_IQ_frame;
  int UE_PHY_PDSCH_IQ_subframe ;
  int UE_PHY_PDSCH_IQ_nb_rb;
  int UE_PHY_PDSCH_IQ_N_RB_UL;
  int UE_PHY_PDSCH_IQ_symbols_per_tti;
  int UE_PHY_PDSCH_IQ_data;

} event_data;

/****************************************************************************/
/****************************************************************************/

void setup_data(event_data *d, void *database)
{
  database_event_format f;
  int i;

  /* NR Ul TD data */
  d->nr_ul_td_iq_gnb_id = 0;
  d->nr_ul_td_iq_frame = -1;
  d->nr_ul_td_iq_slot = -1;
  d->nr_ul_td_iq_antenna = 0;
  d->nr_ul_td_iq_data = -1;
  /* NR Ul FD data */
  d->nr_ul_fd_iq_frame = -1;
  d->nr_ul_fd_iq_slot = -1;
   d->nr_ul_fd_iq_antenna = 0;
  d->nr_ul_fd_iq_data = -1;
  /* NR Dl FD data */
  d->nr_dl_fd_iq_gnb_id = -1;
  d->nr_dl_fd_iq_frame = -1;
  d->nr_dl_fd_iq_slot = -1;
  d->nr_dl_fd_iq_antenna = 0;
  d->nr_dl_fd_iq_data = -1;
  /* NR Ul FD channel estimate data */
  d->nr_ul_fd_chest_gnb_id = -1;
  d->nr_ul_fd_chest_rnti = -1;
  d->nr_ul_fd_chest_frame = -1;
  d->nr_ul_fd_chest_subframe = -1;
  d->nr_ul_fd_chest_antenna = 0;
  d->nr_ul_fd_chest_data = -1;

  /* NR UE_PHY_PDSCH_IQ */
  d->UE_PHY_PDSCH_IQ_gnb_id = -1;
  d->UE_PHY_PDSCH_IQ_frame = -1;
  d->UE_PHY_PDSCH_IQ_subframe = -1;
  d->UE_PHY_PDSCH_IQ_nb_rb = 0;
  d->UE_PHY_PDSCH_IQ_N_RB_UL = 0;
  d->UE_PHY_PDSCH_IQ_symbols_per_tti = 0;
  d->UE_PHY_PDSCH_IQ_data = 0;

/* this macro looks for a particular element and checks its type */
#define G(var_name, var_type, var) \
  if (!strcmp(f.name[i], var_name)) { \
    if (strcmp(f.type[i], var_type)) { printf("Error on T-Tracer app: bad type for %s\n", var_name); exit(1); } \
    var = i; \
    continue; \
  }
  
  /* ------------------------------*/
  /* Create Macro for all Messages */
  /* ------------------------------*/
  // GNB_PHY_UL_TD_SIGNAL_ID
  int GNB_PHY_UL_TD_INPUT_SIGNAL_ID = event_id_from_name(database, "GNB_PHY_UL_TD_INPUT_SIGNAL");
  f = get_format(database, GNB_PHY_UL_TD_INPUT_SIGNAL_ID);
  /* get the elements of the trace
  * the value is an index in the event, see below */
  for (i = 0; i < f.count; i++) {
    //G("gNB_ID", "int",    d->nr_ul_td_iq_gnb_id);
    G("frame",  "int",    d->nr_ul_td_iq_frame);
    G("slot",   "int",    d->nr_ul_td_iq_slot);
    G("antenna","int",    d->nr_ul_td_iq_antenna);
    G("rxdata", "buffer", d->nr_ul_td_iq_data);
  }

  // GNB_PHY_UL_FD_SIGNAL_ID
  int GNB_PHY_PUCCH_PUSCH_IQ_ID = event_id_from_name(database, "GNB_PHY_PUCCH_PUSCH_IQ");
  f = get_format(database, GNB_PHY_PUCCH_PUSCH_IQ_ID);
  /* get the elements of the trace
  * the value is an index in the event, see below */
  /* ul: frame, slot, data */
  for (i = 0; i < f.count; i++) {
    G("frame",  "int",    d->nr_ul_fd_iq_frame);
    G("slot",   "int",    d->nr_ul_fd_iq_slot);
    G("rxdataF","buffer", d->nr_ul_fd_iq_data);
  }

  // GNB_PHY_UL_FREQ_CHANNEL_ESTIMATE_ID
  int GNB_PHY_UL_FREQ_CHANNEL_ESTIMATE_ID = event_id_from_name(database, "GNB_PHY_UL_FREQ_CHANNEL_ESTIMATE");
  f = get_format(database, GNB_PHY_UL_FREQ_CHANNEL_ESTIMATE_ID);
  /* get the elements of the trace
  * the value is an index in the event, see below
  */
   for (i = 0; i < f.count; i++) {
    G("gNB_ID", "int",    d->nr_ul_fd_chest_gnb_id);
    G("rnti",   "int",    d->nr_ul_fd_chest_rnti);
    G("frame",  "int",    d->nr_ul_fd_chest_frame);
    G("subframe",   "int", d->nr_ul_fd_chest_subframe);
    G("antenna", "int",    d->nr_ul_fd_chest_antenna);
    G("chest_t", "buffer", d->nr_ul_fd_chest_data);  // OAI typo:chest_f
  }

  // GNB_PHY_DL_FD_SIGNAL_ID
  int GNB_PHY_DL_OUTPUT_SIGNAL_ID= event_id_from_name(database, "GNB_PHY_DL_OUTPUT_SIGNAL");
  f = get_format(database, GNB_PHY_DL_OUTPUT_SIGNAL_ID);
  /* get the elements of the trace
  * the value is an index in the event, see below
  */
  for (i = 0; i < f.count; i++) {
    G("gNB_ID", "int",    d->nr_dl_fd_iq_gnb_id);
    G("frame",  "int",    d->nr_dl_fd_iq_frame);
    G("slot",   "int",    d->nr_dl_fd_iq_slot);
    G("antenna","int",    d->nr_dl_fd_iq_antenna);
    G("txdata", "buffer", d->nr_dl_fd_iq_data);
  }

  // UE_PHY_PDSCH_IQ
  int UE_PHY_PDSCH_IQ_ID = event_id_from_name(database, "UE_PHY_PDSCH_IQ");
  f = get_format(database, UE_PHY_PDSCH_IQ_ID);
  /* get the elements of the trace
  * the value is an index in the event, see below
  */
   for (i = 0; i < f.count; i++) {
    G("eNB_ID", "int",    d->UE_PHY_PDSCH_IQ_gnb_id);
    G("frame",  "int",    d->UE_PHY_PDSCH_IQ_frame);
    G("subframe",   "int", d->UE_PHY_PDSCH_IQ_subframe);
    G("nb_rb", "int",    d->UE_PHY_PDSCH_IQ_nb_rb);
    G("N_RB_UL", "int", d->UE_PHY_PDSCH_IQ_N_RB_UL);  
    G("symbols_per_tti", "int", d->UE_PHY_PDSCH_IQ_symbols_per_tti);  
    G("pusch_comp", "buffer", d->UE_PHY_PDSCH_IQ_data);  
  }
  //if (d->nr_ul_fd_frame == -1 || d->nr_ul_fd_slot == -1) goto error;
#undef G
  return;
}

// struct for trace message based on Data Collection Trace Messages Structure
// you need to define the vararibles of each message
typedef struct {
  /* Data Collection Trace Message Structure  */
  int frame;
  int slot;
  int datetime_yyyymmdd;
  int datetime_hhmmssmmm;
  int frame_type, freq_range, subcarrier_spacing, cyclic_prefix, symbols_per_slot;
  int Nid_cell, rnti;
  int rb_size, rb_start, start_symbol_index,nr_of_symbols;
  int qam_mod_order,mcs_index,mcs_table,nrOfLayers,transform_precoding;
  int dmrs_config_type,ul_dmrs_symb_pos,number_dmrs_symbols,dmrs_port,dmrs_nscid,nb_antennas_rx,number_of_bits;
  int data_size, data;
} event_trace_msg_data;

void setup_trace_msg_data(event_trace_msg_data *d, void *database)
{
  database_event_format f;
  int i;

  /* Data Collection Trace Message Structure */
  // FORMAT = int,frame : int,slot : int,datetime_yyyymmdd : int,datetime_hhmmssmmm : 
  // int,frame_type : int,freq_range : int,subcarrier_spacing : int,cyclic_prefix : int,symbols_per_slot : 
  // int,Nid_cell : int,rnti : 
  // int,rb_size : int,rb_start : int,start_symbol_index : int,nr_of_symbols : 
  // int,qam_mod_order : int,mcs_index : int,mcs_table : int,nrOfLayers : 
  // int,transform_precoding : int,dmrs_config_type : int,ul_dmrs_symb_pos :  int,number_dmrs_symbols : int,dmrs_port : int,dmrs_nscid : 
  // int,nb_antennas_rx : int,number_of_bits : buffer,data

  // Initialize the data structure
  d->frame = -1;
  d->slot = -1;
  d->datetime_yyyymmdd = -1;
  d->datetime_hhmmssmmm = -1;
  d->frame_type = -1;
  d->freq_range = -1;
  d->subcarrier_spacing = -1;
  d->cyclic_prefix = -1;
  d->symbols_per_slot = -1;
  d->Nid_cell = -1;
  d->rnti = -1;
  d->rb_size = -1;
  d->rb_start = -1;
  d->start_symbol_index = -1;
  d->nr_of_symbols = -1;
  d->qam_mod_order = -1;
  d->mcs_index = -1;
  d->mcs_table = -1;
  d->nrOfLayers = -1;
  d->transform_precoding = -1;
  d->dmrs_config_type = -1;
  d->ul_dmrs_symb_pos = -1;
  d->number_dmrs_symbols = -1;
  d->dmrs_port = -1;
  d->dmrs_nscid = -1;
  d->nb_antennas_rx = -1;
  d->number_of_bits = -1;
  d->data = -1;

/* this macro looks for a particular element and checks its type */
#define G(var_name, var_type, var) \
  if (!strcmp(f.name[i], var_name)) { \
    if (strcmp(f.type[i], var_type)) { printf("Error: Trace Message has a bad type for %s\n", var_name); exit(1); } \
    var = i; \
    continue; \
  }
  
  /* ------------------------------*/
  /* Create Macro for Data Collection Trace Message */
  /* ------------------------------*/
  // Data Collection Trace Message Structure
  // Example: GNB_PHY_UL_FD_PUSCH_IQ,  GNB_PHY_UL_FD_DMRS_ID, 
  //          GNB_PHY_UL_FD_CHAN_EST_DMRS_POS, GNB_PHY_UL_FD_CHAN_EST_DMRS_INTERPL
  //          UE_PHY_UL_SCRAMBLED_TX_BITS
  // Get a template of any message based on Data Collection Trace Messages Structure
  int Trace_MSG_ID = event_id_from_name(database, "GNB_PHY_UL_FD_PUSCH_IQ");
  f = get_format(database, Trace_MSG_ID);

  /* get the elements of the trace
  * the value is an index in the event, see below */
  // FORMAT = int,frame : int,slot : int,datetime_yyyymmdd : int,datetime_hhmmssmmm : 
  // int,frame_type : int,freq_range : int,subcarrier_spacing : int,cyclic_prefix : int,symbols_per_slot : 
  // int,Nid_cell : int,rnti : 
  // int,rb_size : int,rb_start : int,start_symbol_index : int,nr_of_symbols : 
  // int,qam_mod_order : int,mcs_index : int,mcs_table : int,nrOfLayers : 
  // int,transform_precoding : int,dmrs_config_type : int,ul_dmrs_symb_pos :  int,number_dmrs_symbols : int,dmrs_port : int,dmrs_nscid : 
  // int,nb_antennas_rx : int,number_of_bits : buffer,data

  for (i = 0; i < f.count; i++) {
    G("frame", "int", d->frame) 
    G("slot", "int", d->slot)
    G("datetime_yyyymmdd", "int", d->datetime_yyyymmdd)
    G("datetime_hhmmssmmm", "int", d->datetime_hhmmssmmm)
    G("frame_type", "int", d->frame_type)
    G("freq_range", "int", d->freq_range)
    G("subcarrier_spacing", "int", d->subcarrier_spacing)
    G("cyclic_prefix", "int", d->cyclic_prefix)
    G("symbols_per_slot", "int", d->symbols_per_slot)
    G("Nid_cell", "int", d->Nid_cell)
    G("rnti", "int", d->rnti)
    G("rb_size", "int", d->rb_size)
    G("rb_start", "int", d->rb_start)
    G("start_symbol_index", "int", d->start_symbol_index)
    G("nr_of_symbols", "int", d->nr_of_symbols)
    G("qam_mod_order", "int", d->qam_mod_order)
    G("mcs_index", "int", d->mcs_index)
    G("mcs_table", "int", d->mcs_table)
    G("nrOfLayers", "int", d->nrOfLayers)
    G("transform_precoding", "int", d->transform_precoding)
    G("dmrs_config_type", "int", d->dmrs_config_type)
    G("ul_dmrs_symb_pos", "int", d->ul_dmrs_symb_pos)
    G("number_dmrs_symbols", "int", d->number_dmrs_symbols)
    G("dmrs_port", "int", d->dmrs_port)
    G("dmrs_nscid", "int", d->dmrs_nscid)
    G("nb_antennas_rx", "int", d->nb_antennas_rx)
    G("number_of_bits", "int", d->number_of_bits)
    G("data", "buffer", d->data)
  }
  //if (d->frame == -1 || d->slot == -1) goto error;
#undef G
  return;
}

unsigned int write_time_stamp_shm(char *addr_wr, unsigned int bufIdx_wr, time_t my_time, struct tm * timeinfo, struct timeval tv)
{
  // get time stamp
  timeinfo = localtime (&my_time);
  gettimeofday(&tv,NULL);

    // Add time stamp: yyyy mm dd hh mm ss msec
  uint16_t year= timeinfo->tm_year+1900;
  memcpy(&addr_wr[bufIdx_wr], &year, sizeof(uint16_t));
  bufIdx_wr += sizeof(int16_t);
  uint8_t mon= timeinfo->tm_mon+1;
  memcpy(&addr_wr[bufIdx_wr], &mon, sizeof(uint8_t));
  bufIdx_wr += sizeof(int8_t);
  uint8_t mday= timeinfo->tm_mday;
  memcpy(&addr_wr[bufIdx_wr], &mday, sizeof(uint8_t));
  bufIdx_wr += sizeof(int8_t);
  uint8_t hour= timeinfo->tm_hour;
  memcpy(&addr_wr[bufIdx_wr], &hour, sizeof(uint8_t));
  bufIdx_wr += sizeof(int8_t);
  uint8_t min= timeinfo->tm_min;
  memcpy(&addr_wr[bufIdx_wr], &min, sizeof(uint8_t));
  bufIdx_wr += sizeof(int8_t);
  uint8_t sec= timeinfo->tm_sec;
  memcpy(&addr_wr[bufIdx_wr], &sec, sizeof(uint8_t));
  bufIdx_wr += sizeof(int8_t);
  uint16_t msec= (tv.tv_usec/1000);
  memcpy(&addr_wr[bufIdx_wr], &msec, sizeof(uint16_t));
  bufIdx_wr += sizeof(int16_t);
  printf ("\n Time stamp: %d_%d_%d_%d_%d_%d_%d",year,mon,mday,hour,min,sec,msec);
  return bufIdx_wr;
  }

// Function to convert integer back to timestamp string
void convert_int_to_timestamp(int timestampInt, char* timestamp, int str_length) {
  if (str_length == 8)
    sprintf(timestamp, "%08d", timestampInt);
  else if (str_length == 9)
    sprintf(timestamp, "%09d", timestampInt);
}

// Function to check if a value is in the array
int isValueInArray(int value, int arr[], int size) {
    for (int i = 0; i < size; i++) {
        if (arr[i] == value) {
            return 1; // Value found
        }
    }
    return 0; // Value not found
}

int main(int n, char **v)
{ 

  // Define and initialize an array of strings to list
  // trace_msgs_support_data_Collection_format
  // it is used to parse the requested messages if it is based 
  // on Data Collection Trace Messages Structure
  // neural Rx required and supported tracer messages indices
  const char *traces_support_data_Collection_format[] = {
      "GNB_PHY_UL_FD_PUSCH_IQ_TEST", // To test data contents
      "GNB_PHY_UL_FD_PUSCH_IQ",     
      "GNB_PHY_UL_FD_DMRS",
      "GNB_PHY_UL_FD_CHAN_EST_DMRS_POS",
      "GNB_PHY_UL_FD_CHAN_EST_DMRS_INTERPL",
      "UE_PHY_UL_SCRAMBLED_TX_BITS"
  }; // To be updated based on the supported messages

  uint16_t msg_id = 0;
  uint16_t start_frame_number = 0;
  uint32_t number_records = 0;  // number of records to capture, it is number of slots
  int current_frame = 0, prev_frame = 0, current_slot = 0, prev_slot = 0;
  // array to store the requested tracer messages indices
  int req_tracer_msgs_indices[100] = {0};
  bool network_order_is_little_endian = true; // 1: little-endian, 0: big-endian

  // define variables --> to do: add all of them to be class of pointers
  char *database_filename = NULL;
  void *database;
  char *ip = DEFAULT_REMOTE_IP;
  int port = DEFAULT_REMOTE_PORT;
  int *is_on;
  int number_of_events;
  int i;
  int socket = -1;

  // data structure for the trace messages based on Data Collection Trace Messages Structure
  event_trace_msg_data trace_msg_data; 

  // initlization variables
  unsigned int bufIdx_wr = 0;
  unsigned int bufIdx_rd = 0;
  uint8_t num_req_tracer_msgs = 0;

  //station ID if unknown
  //int station_id = 0;
  /*
  // initlization to measure time stamp
  time_t my_time;
  struct tm * timeinfo; 
  time (&my_time);
  struct timeval tv;
  */

  // initilaze shared memory
  char *addr_wr,*addr_rd;
  int shm_id_wr = create_shm(&addr_wr, GETKEYDIR1, PROJECTID);
  int shm_id_rd = create_shm(&addr_rd, GETKEYDIR2, PROJECTID);
  del_shm(addr_wr, shm_id_wr);
  del_shm(addr_rd, shm_id_rd);
  shm_id_wr = create_shm(&addr_wr, GETKEYDIR1, PROJECTID);
  shm_id_rd = create_shm(&addr_rd, GETKEYDIR2, PROJECTID);

   // set Number of requested MSGs to default 0
  addr_rd[0] = 0; // important for check if we have new requested messages

  // read requested tracer msg indices from memory
  while (1) {
    if ((uint8_t)(addr_rd[0]) == 0){
      sleep(0.0001); // sleep for 0.1 ms: 0.5ms slot duration
      printf("\n Data Collection Service: Waiting for messages request ...");
    } 
    if ((uint8_t)(addr_rd[0]) != 0) {
      bufIdx_rd = 0;
      // read number of requested messages
      num_req_tracer_msgs = addr_rd[bufIdx_rd];
      // reset memory : set number of msgs to default 0
      addr_rd[0] = 0;

      printf("\n Number of requested tracer messages: %d,", num_req_tracer_msgs);
      bufIdx_rd +=1;
      
      // read tracer msg IDs - every message ID has been stored in two bytes
      for (uint8_t msg_n = 0; msg_n < num_req_tracer_msgs; msg_n++) {
        // get the array bytes of the tracer message ID: 2 bytes
        uint8_t msg_id_bytes [2]= {addr_rd[bufIdx_rd], addr_rd[bufIdx_rd+1]};
        bufIdx_rd +=2; // + 2 bytes = message ID
        msg_id= combine_bytes(msg_id_bytes, 2, network_order_is_little_endian);
        
        req_tracer_msgs_indices[msg_n] = msg_id;
        printf(" msg_id: %d, ", msg_id);
      }
      // get the array bytes of the number of records: 4 bytes
      uint8_t number_records_bytes[4] = {addr_rd[bufIdx_rd], addr_rd[bufIdx_rd+1], addr_rd[bufIdx_rd+2], addr_rd[bufIdx_rd+3]};
      bufIdx_rd +=4; // + 4 bytes = number of records

      number_records = combine_bytes(number_records_bytes, 4, network_order_is_little_endian);
      
      printf("num_records: %d, ", number_records);

      // get the array bytes of the start frame number : 2 bytes
      uint8_t start_frame_number_bytes[2] = {addr_rd[bufIdx_rd], addr_rd[bufIdx_rd+1]};
      bufIdx_rd +=2; // + 2 bytes = start frame number

      start_frame_number = combine_bytes(start_frame_number_bytes, 2, network_order_is_little_endian);
      
      printf("start_frame: %d\n", start_frame_number);

      break;
    } 
  } 

  /* write on a socket fails if the other end is closed and we get SIGPIPE */
  if (signal(SIGPIPE, SIG_IGN) == SIG_ERR) abort();

  /* parse command line options */
  for (i = 1; i < n; i++) {
    if (!strcmp(v[i], "-h") || !strcmp(v[i], "--help")) usage();
    if (!strcmp(v[i], "-d"))
      { if (i > n-2) usage(); database_filename = v[++i]; continue; }
    if (!strcmp(v[i], "-ip")) { if (i > n-2) usage(); ip = v[++i]; continue; }
    if (!strcmp(v[i], "-p"))
      { if (i > n-2) usage(); port = atoi(v[++i]); continue; }
    usage();
  }

  if (database_filename == NULL) {
    printf("ERROR: Provide a database file (-d)\n");
    exit(1);
  }

  /* load the database T_messages.txt */
  database = parse_database(database_filename);
  load_config_file(database_filename);

  /* an array of int for all the events defined in the database is needed */
  number_of_events = number_of_ids(database);
  is_on = calloc(number_of_events, sizeof(int));
  if (is_on == NULL) abort();



  /* activate the trace in this array */
  for (i = 0; i < num_req_tracer_msgs; i++){
    char *on_off_name= event_name_from_id(database, req_tracer_msgs_indices[i]);
    on_off(database, on_off_name, is_on, 1);
    printf("\n Activated Tracer message: %d, %s \n", req_tracer_msgs_indices[i], on_off_name);
      //on_off(database, "GNB_PHY_DL_OUTPUT_SIGNAL", is_on, 1);
  } 
  printf("\n");

  printf("\n It is on");
  int UE_PHY_UL_SCRAMBLED_TX_BITS_ID = event_id_from_name(database, "UE_PHY_UL_SCRAMBLED_TX_BITS");
  int n_msgs_based_data_Collection_format = 
          sizeof(traces_support_data_Collection_format) / sizeof(traces_support_data_Collection_format[0]);
  int traces_support_data_Collection_format_idx [n_msgs_based_data_Collection_format];
  for (int i = 0; i < n_msgs_based_data_Collection_format; i++) {
    traces_support_data_Collection_format_idx[i] = event_id_from_name(database, traces_support_data_Collection_format[i]);
  }

  // setup data for the trace messages
  setup_trace_msg_data(&trace_msg_data, database);
  printf("\n Setup Trace Data Done");

  // Get the start time
  struct timespec start_time = get_current_time();

restart:
  clear_remote_config();
  if (socket != -1) close(socket);
  
  /* connect to the nr-softmodem */
  socket = connect_to(ip, port);
  printf("\n Connected");

  /* activate the tracee in the nr-softmodem */
  activate_traces(socket, number_of_events, is_on);
  printf("\n Activated Traces");

  /* a buffer needed to receive events from the nr-softmodem */
  OBUF ebuf = { osize: 0, omaxsize: 0, obuf: NULL };

  /* read events */
  int nrecord_idx = 0;
  bufIdx_wr = 0;
  
  printf("\n Data Collection Service: Start reading messages ...");
  while (1) {
    // stop if number of records is done
    if (number_records == nrecord_idx ) {
      break;
    }
    event e;
    e = get_event(socket, &ebuf, database);
    if (e.type == -1) goto restart;
    
    //-------------------------
    // GNB_PHY_UL_FD_PUSCH_IQ,  GNB_PHY_UL_FD_DMRS_ID, GNB_PHY_UL_FD_CHAN_EST_DMRS_POS, UE_PHY_UL_SCRAMBLED_TX_BITS
    //-------------------------
    if (isValueInArray(e.type, req_tracer_msgs_indices, num_req_tracer_msgs)) {

    if (isValueInArray(e.type, traces_support_data_Collection_format_idx, n_msgs_based_data_Collection_format)) {
      /* this is how to access the elements of the Data Collection trace messages.
       * we use e.e[<element>] and then the correct suffix, here
       * it's .i for the integer and .b for the buffer and .bsize for the buffer size
       * see in event.h the structure event_arg
       */
      unsigned char *buf = e.e[trace_msg_data.data].b;
      printf("\n  ");
      printf("\nRecord number: %d", nrecord_idx);
      printf("\nBuffer index in bytes: %d", bufIdx_wr);
      
        
      // add general message header:  message ID, 
      // T-Tracer Message format 
      // FORMAT = int,frame : int,slot : int,datetime_yyyymmdd : int,datetime_hhmmssmmm : 
      // int,frame_type : int,freq_range : int,subcarrier_spacing : int,cyclic_prefix : int,symbols_per_slot : 
      // int,Nid_cell : int,rnti : 
      // int,rb_size : int,rb_start : int,start_symbol_index : int,nr_of_symbols : 
      // int,qam_mod_order : int,mcs_index : int,mcs_table : int,nrOfLayers : 
      // int,transform_precoding : int,dmrs_config_type : int,ul_dmrs_symb_pos :  int,number_dmrs_symbols : int,dmrs_port : int,dmrs_nscid : 
      // int,nb_antennas_rx : int,number_of_bits : buffer,data
      memcpy(&addr_wr[bufIdx_wr], &e.type, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.frame].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.slot].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.datetime_yyyymmdd].i, sizeof(uint32_t));
      bufIdx_wr += sizeof(uint32_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.datetime_hhmmssmmm].i, sizeof(uint32_t));
      bufIdx_wr += sizeof(uint32_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.frame_type].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.freq_range].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.subcarrier_spacing].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.cyclic_prefix].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.symbols_per_slot].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.Nid_cell].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.rnti].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.rb_size].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.rb_start].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.start_symbol_index].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.nr_of_symbols].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.qam_mod_order].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.mcs_index].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.mcs_table].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.nrOfLayers].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.transform_precoding].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.dmrs_config_type].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.ul_dmrs_symb_pos].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.number_dmrs_symbols].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.dmrs_port].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.dmrs_nscid].i, sizeof(uint16_t));
      bufIdx_wr += sizeof(uint16_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.nb_antennas_rx].i, sizeof(uint8_t));
      bufIdx_wr += sizeof(uint8_t);
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.number_of_bits].i, sizeof(uint32_t));
      bufIdx_wr += sizeof(uint32_t);


      printf("\nTime Stamp: %d_%d", e.e[trace_msg_data.datetime_yyyymmdd].i, e.e[trace_msg_data.datetime_hhmmssmmm].i);

      // add message body: length in bytes + recorded data
      memcpy(&addr_wr[bufIdx_wr], &e.e[trace_msg_data.data].bsize, sizeof(uint32_t));
      bufIdx_wr += sizeof(uint32_t);

      // read data from buffer and convert from unsigned char * array to int 16 using the right endianness
      // T-tracer: Little Endian --> Big Endian
      // For UE_PHY_UL_SCRAMBLED_TX_BITS: data in bytes
      if(e.type == UE_PHY_UL_SCRAMBLED_TX_BITS_ID) {  
          for (int byte_idx = 0; byte_idx < e.e[trace_msg_data.data].bsize; byte_idx+=1) {
            printf("%d, ", buf[byte_idx]);
            memcpy(&addr_wr[bufIdx_wr], &buf[byte_idx], sizeof(uint8_t));
            bufIdx_wr += sizeof(uint8_t);
        }

      }
      else {
        for (int byte_idx = 0; byte_idx < e.e[trace_msg_data.data].bsize; byte_idx+=2) {
          if (network_order_is_little_endian){
            //For a little-endian system:
            memcpy(&addr_wr[bufIdx_wr], &buf[byte_idx], sizeof(uint8_t));
            bufIdx_wr += sizeof(uint8_t);
            memcpy(&addr_wr[bufIdx_wr], &buf[byte_idx+1], sizeof(uint8_t));
            bufIdx_wr += sizeof(uint8_t);
          } else {
            //For a big-endian system:
            memcpy(&addr_wr[bufIdx_wr], &buf[byte_idx +1], sizeof(uint8_t));
            bufIdx_wr += sizeof(uint8_t);
            memcpy(&addr_wr[bufIdx_wr], &buf[byte_idx], sizeof(uint8_t));
            bufIdx_wr += sizeof(uint8_t);
          }
        }
      }
      /*
      for (int byte_idx_i = 0; byte_idx_i < e.e[d.nr_ul_fd_dmrs_data].bsize; byte_idx_i+=4) {
        int16_t I = buf[byte_idx_i] | (buf[byte_idx_i+1] << 8);
        int16_t Q = buf[byte_idx_i+2] | (buf[byte_idx_i+3] << 8);
        printf ("idx %d, ", byte_idx_i);
        printf ("\n%d", I);
        printf ("\n%d", Q);
      }
      */

      // check if the current frame and slot are different from the previous frame and slot
      // Then, increase the record index  
      current_frame = e.e[trace_msg_data.frame].i;
      current_slot = e.e[trace_msg_data.slot].i;

      if (current_frame != prev_frame || current_slot != prev_slot) {
        nrecord_idx++;
        // Update previous frame and slot numbers
        prev_frame = current_frame;
        prev_slot = current_slot;
      }

      printf ("\nMessage Info: msg_id %s (%d)\n", event_name_from_id(database, e.type),e.type);
      printf("frame %d, slot %d, datetime %d_%d\n",
        e.e[trace_msg_data.frame].i, 
        e.e[trace_msg_data.slot].i,
        e.e[trace_msg_data.datetime_yyyymmdd].i,
        e.e[trace_msg_data.datetime_hhmmssmmm].i);
      printf("frame_type %d, freq_range %d, subcarrier_spacing %d, cyclic_prefix %d, symbols_per_slot %d\n",
        e.e[trace_msg_data.frame_type].i,
        e.e[trace_msg_data.freq_range].i,
        e.e[trace_msg_data.subcarrier_spacing].i,
        e.e[trace_msg_data.cyclic_prefix].i,
        e.e[trace_msg_data.symbols_per_slot].i);
      printf("Nid_cell %d, rnti %d, rb_size %d, rb_start %d, start_symbol_index %d, nr_of_symbols %d\n",
        e.e[trace_msg_data.Nid_cell].i,
        e.e[trace_msg_data.rnti].i,
        e.e[trace_msg_data.rb_size].i,
        e.e[trace_msg_data.rb_start].i,
        e.e[trace_msg_data.start_symbol_index].i,
        e.e[trace_msg_data.nr_of_symbols].i);
      printf("qam_mod_order %d, mcs_index %d, mcs_table %d, nrOfLayers %d, transform_precoding %d\n",
        e.e[trace_msg_data.qam_mod_order].i,
        e.e[trace_msg_data.mcs_index].i,
        e.e[trace_msg_data.mcs_table].i,
        e.e[trace_msg_data.nrOfLayers].i,
        e.e[trace_msg_data.transform_precoding].i);
      printf("dmrs_config_type %d, ul_dmrs_symb_pos %d, number_dmrs_symbols %d, dmrs_port %d, dmrs_nscid %d\n",
        e.e[trace_msg_data.dmrs_config_type].i,
        e.e[trace_msg_data.ul_dmrs_symb_pos].i,
        e.e[trace_msg_data.number_dmrs_symbols].i,
        e.e[trace_msg_data.dmrs_port].i,
        e.e[trace_msg_data.dmrs_nscid].i);
      printf("nb_antennas_rx %d, number_of_bits %d, data size %d\n",
        e.e[trace_msg_data.nb_antennas_rx].i,
        e.e[trace_msg_data.number_of_bits].i, 
        e.e[trace_msg_data.data].bsize); 
      } // end of if statement for the supported messages based on Data Collection Trace Messages Structure    
    else { 
      printf("ERROR: Requested Message is not based on Data Collection Trace Messages Structure\n");  
      printf("ERROR: Requested Message ID: %d\n", e.type);  
      } // // end of if statement for the supported messages based on Data Collection Trace Messages Structure
    } // end of if statement for the requested messages
  } // end while loop of reading events

  // Get the end time
  struct timespec end_time = get_current_time();
  // Calculate the time difference
  double time_diff = calculate_time_difference(start_time, end_time);
  printf("Total Time difference: %.2f ms\n", time_diff);
  printf("Time difference per record: %.2f ms\n", time_diff/number_records);

  free_database(database); 
  free(is_on);
  close(socket);
  return 0;
}
