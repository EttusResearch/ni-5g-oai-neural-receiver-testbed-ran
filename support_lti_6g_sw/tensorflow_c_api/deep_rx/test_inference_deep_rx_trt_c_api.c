// gcc test_inference_deep_rx_trt_c_api.c -ltensorflow -lm -o test_inference_deep_rx_trt_c_api.o

#include <stdio.h>
#include <stdlib.h>
#include <tensorflow/c/c_api.h>
#include <time.h>

#include <math.h>

bool PRINT_OUTPUT = true;
int frame_number = 0;

double dur_sec(const struct timespec *t0, const struct timespec *t1) {
  return (t1->tv_sec - t0->tv_sec) + (t1->tv_nsec - t0->tv_nsec) / 1e9;
}

TF_Status *status_;
TF_Graph *graph_;
TF_Session *sess_;

TF_Output *inputs_;
TF_Tensor **input_tensors_;
int num_inputs_ = 3;

TF_Output *outputs_;
TF_Tensor **output_tensors_;
int num_outputs_ = 1;

float *read_data(char *filename, const int64_t dims_in[] ) {
  // open the file in read mode
  FILE *fp = fopen(filename, "r");
  // check for any errors
  if (fp == NULL) {
    printf("Error: cannot open file %s\n", filename);
    return NULL;
  }
  // declare and allocate memory for the array
  int size = dims_in[0] * dims_in[1] * dims_in[2] * dims_in[3] ;// 10*14*72*2; // change this according to your needs
  float *arr = malloc(sizeof(float) * size);
  // check for any errors
  if (arr == NULL) {
    printf("Error: cannot allocate memory for the array\n");
    fclose(fp);
    return NULL;
  }
  // read the float values from the file and store them in the array
  int i = 0; // index variable
  float x; // temporary variable
  while (fscanf(fp, "%f", &x) != EOF) { // loop until end of file
    arr[i] = x; // store the value in the array
    i++; // increment the index
    // resize the array if needed
    if (i == size) {
      size *= 2; // double the size
      arr = realloc(arr, sizeof(float) * size); // reallocate memory
      // check for any errors
      if (arr == NULL) {
        printf("Error: cannot reallocate memory for the array\n");
        fclose(fp);
        return NULL;
      }
    }
  }
  printf("Reading input data, size: %d\n", size);
  // close the file
  fclose(fp);
  // return the array pointer
  return arr;
}

float *read_input_data_from_file_as_float(const char *fname, int batch) {
  FILE *f = fopen(fname, "rb"); // Open the file in binary mode
  fseek(f, 0, SEEK_END);        // Jump to the end of the file
  long fsize = ftell(f);        // Get the current byte offset in the file
  rewind(f);                    // Jump back to the beginning of the file

  size_t num = fsize / 4;
  printf("Reading input data, size: %zu\n", fsize/4);
  float *buffer = calloc(num * batch, 4);
  size_t read_num = fread(buffer, fsize, 1, f);
  fclose(f);
  if (read_num != 1) {
    printf("ERROR: Read less elements from file than expected %zu vs %zu\n",
           read_num, num);
    exit(EXIT_FAILURE);
  }
  for (int i = 1; i < batch; ++i) {
    memcpy(buffer + i * num, buffer, fsize);
  }
  return buffer;
}

void FreeBuffer(void *data, size_t length) { free(data); }

TF_Buffer *ReadTFFile(const char *file) {
  FILE *f = fopen(file, "rb");
  fseek(f, 0L, SEEK_END);
  long fsize = ftell(f);
  fseek(f, 0L, SEEK_SET); // same as rewind(f);

  void *data = malloc(fsize);
  if (fread(data, fsize, 1, f) != 1) {
    printf("ERROR: Unable to read file %s\n", file);
    exit(-1);
  }
  fclose(f);

  TF_Buffer *buf = TF_NewBuffer();
  buf->data = data;
  buf->length = fsize;
  buf->data_deallocator = FreeBuffer;
  return buf;
}

// create graph
void LoadFrozenModel(const char *pb_file) {
  const char *op_prefix = "";
  TF_ImportGraphDefOptions *opts = TF_NewImportGraphDefOptions();
  TF_ImportGraphDefOptionsSetPrefix(opts, op_prefix);

  TF_Buffer *graph_def = ReadTFFile(pb_file);
  TF_GraphImportGraphDef(graph_, graph_def, opts, status_);
  if (TF_GetCode(status_) != TF_OK) {
    printf("ERROR: Unable to import graph %s\n", TF_Message(status_));
    exit(EXIT_FAILURE);
  }
  printf("Successfully imported graph\n");
  TF_DeleteImportGraphDefOptions(opts);
  TF_DeleteBuffer(graph_def);
}

TF_Output ParseTensorName(const char *op_name, const int op_out_id) {
  TF_Operation *op = TF_GraphOperationByName(graph_, op_name);
  if (op == NULL) {
    printf("ERROR: TF_GraphOperationByName failed for operation %s\n", op_name);
    exit(EXIT_FAILURE);
  }
  TF_Output oper_out = {op, op_out_id};
  return oper_out;
}

void AddInput(const char *op_name, int op_out_id, int input_id, const int64_t dims_in [4], const int ndims){
  const TF_Output oper_out = ParseTensorName(op_name, op_out_id);
  size_t num_elements = 1;
  for (int z = 0; z < ndims; z++) {
    num_elements *= dims_in[z];
  }
  printf ("num_elements %ld \n", num_elements);
  const TF_DataType t_type = TF_OperationOutputType(oper_out);
  const size_t num_bytes = TF_DataTypeSize(t_type) * num_elements;
  printf ("num_bytes %ld \n", num_bytes);
  TF_Tensor *tensor = TF_AllocateTensor(t_type, dims_in, ndims, num_bytes);
  inputs_[input_id] = oper_out;
  input_tensors_[input_id] = tensor;
  printf("Input Tensors were allocated\n");
}

void SetInput(int id, const void *input) {
  TF_Tensor *tensor = input_tensors_[id];
  size_t num_bytes = TF_TensorByteSize(tensor);
  void *in_t_data = TF_TensorData(tensor);
  memcpy(in_t_data, input, num_bytes);
}

void Run() {
  for (int i = 0; i < num_outputs_; i++) {
    if (output_tensors_[i] != NULL) {
      // printf("Deleting output Tensors...\n");
      TF_DeleteTensor(output_tensors_[i]);
    }
  }

  TF_SessionRun(sess_,
                NULL, // Run options.
                inputs_, input_tensors_, num_inputs_, outputs_, output_tensors_,
                num_outputs_, NULL,
                0,      // Target operations, number of targets.
                NULL,   // Run metadata.
                status_ // Output status.
  );
  if (TF_GetCode(status_) != TF_OK) {
    printf("ERROR: Session run error: %s\n", TF_Message(status_));
    exit(EXIT_FAILURE);
  }
  //printf("Run OK\n");
}

size_t GetOutput(int index, float **out_t_data) {
  TF_Tensor *tensor = output_tensors_[index];
  size_t num_bytes = TF_TensorByteSize(tensor);
  *out_t_data = TF_TensorData(tensor);
  return num_bytes;
}

void AddOutput(const char *op_name, int op_out_id, int output_id) {
  const TF_Output oper_out = ParseTensorName(op_name, op_out_id);
  outputs_[output_id] = oper_out;
  output_tensors_[output_id] = NULL; //"why not: (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumOutputs); ?"
  printf("Add output done...\n");
}


int write_data(float* offsets, char *filename, const int64_t dims_out[]) {
    // Write data to file 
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
    int size = dims_out[0] * dims_out[1] * dims_out[2] * dims_out[3] ;// 10*14*72*8; // change this according to your needs
    for (int i = 0; i < size; i++) {
        // write each element to the file with a newline
        fprintf(fp, "%.19f\n", offsets[i]);
    }
    // close the file
    fclose(fp);

    return 0;
} 

static long get_nanos(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (long)ts.tv_sec * 1000000000L + ts.tv_nsec;
}

int main(int argc, char *argv[]) {
  
  // ********* Configuration
  // First, let’s provide information about tensor dimensionality and the data it should contain:
  int numTTIs = 1;
  int numPRBs = 6;
  //int numTTIs, numPRBs = 0;
  //numTTIs = atoi(argv[2]);
  //numPRBs = atoi(argv[3]);
  int n_iterations_warmup_gpu = 50;
  int n_iterations_inference = 10;
  int data_type = 1; // 0: dummy data, 1: recorded data matching the numPRBs and numTTIs
  // double percentage = 0.990;
  bool WRITEOUTPUTDATA = 1;

  // Model path
  const char *pb_file = "/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214/trt_model_graph_FP32/model_trt_fp32.pb";
  //const char *pb_file = argv[1];
  printf("\n Config provided as Input: %s, TTIs: %i, PRBs: %i \n", argv[1], numTTIs, numPRBs);
  // data paths if not dummy
  /*char* file_path_rx_fd_iq = "/home/agaber/workarea/deep-rx/deeprx_data_sample/rx_data_input_1d_2023_09_05-15_43_33_329.txt";
  char* file_path_tx_pilot = "/home/agaber/workarea/deep-rx/deeprx_data_sample/tx_pilot_input_1d_2023_09_05-15_43_33_329.txt";
  char* file_path_channel_est = "/home/agaber/workarea/deep-rx/deeprx_data_sample/raw_ch_est_input_1d_2023_09_05-15_43_33_329.txt";
  char* file_path_predict_output_trt_c = "/home/agaber/workarea/deep-rx/deeprx_data_sample/predic_output_trt_c.txt";
  char* file_path_predict_output_python = "/home/agaber/workarea/deep-rx/deeprx_data_sample/pred_rx_bits_output_1d_2023_09_05-15_43_33_666.txt";
  */
  char* file_path_rx_fd_iq = "/home/agaber/workarea/oai/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/testbenches/oai_record_data/rx_fd_slot__2023_12_8_12_9_3_32_frame1023_ulschid0_slot8_symbol100.txt";
  char* file_path_tx_pilot = "/home/agaber/workarea/oai/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/testbenches/oai_record_data/pusch_dmrs__2023_12_8_12_9_3_33_frame1023_ulschid0_slot8_symbol100.txt";
  char* file_path_channel_est = "/home/agaber/workarea/oai/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/testbenches/oai_record_data/pusch_ch_est__2023_12_8_12_9_3_33_frame1023_ulschid0_slot8_symbol100.txt";
  char* file_path_predict_output_trt_c = "/home/agaber/workarea/oai/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/testbenches/oai_record_data/llrs_ai_all__2023_12_8_12_9_3_35_frame1023_ulschid0_slot8_symbol13_simu.txt";
  char* file_path_predict_output_python = "/home/agaber/workarea/oai/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/testbenches/oai_record_data/llrs_ai_all__2023_12_8_12_9_3_35_frame1023_ulschid0_slot8_symbol13.txt";
  //-------------------------------------------
  const int ndims = 4;
  const int64_t dims_in[4] = {numTTIs, 13, numPRBs * 12, 2};
  const int64_t dims_out[4] = {numTTIs, 13, numPRBs * 12, 6};
  int64_t in_size = dims_in[0] * dims_in[1] * dims_in[2] * dims_in[3];
  // for elapsed time
  struct timespec start_time, end_time;
  //-------------------------------------------
  printf("Hello from TensorFlow C library version %s\n", TF_Version());
  
  // create graph
  graph_ = TF_NewGraph();
  // Tensorflow API also provides a handy data structure for catching errors:
  status_ = TF_NewStatus();

  // Load graph
  LoadFrozenModel(pb_file);

  // Prepare a Session
  TF_SessionOptions *sess_opts = TF_NewSessionOptions();
  // Instantiate the session
  sess_ = TF_NewSession(graph_, sess_opts, status_);
  if (TF_GetCode(status_) != TF_OK) {
    printf("ERROR: Unable to create Session %s\n", TF_Message(status_));
    exit(EXIT_FAILURE);
  }
  
  TF_DeleteSessionOptions(sess_opts);
  printf("Tensorflow Session was created\n");

  // Define inputs to the model
  inputs_ = calloc(num_inputs_, sizeof(TF_Output));
  input_tensors_ = calloc(num_inputs_, sizeof(TF_Tensor *));
  //pred_rx_bit = infer (rx_data_in =rx_data_input, tx_pilot_in=tx_pilot_input, raw_channel_est_in =raw_ce_fd_data)
  // add inputs and register the inputs:
  AddInput("rx_data_in", 0, 0, dims_in, ndims); 
  AddInput("tx_pilot_in", 0, 1, dims_in, ndims);
  AddInput("raw_channel_est_in", 0, 2,dims_in, ndims);

  // Define output from the model
  outputs_ = calloc(num_outputs_, sizeof(TF_Output));
  output_tensors_ = calloc(num_outputs_, sizeof(TF_Tensor *));
  // add output and register output:
  AddOutput("Identity", 0, 0);

 
  // Scale data back to nd array instead of 1d array 
  float rx_fd_iq_data[dims_in[0]][dims_in[1]][dims_in[2]][dims_in[3]];
  float tx_pilot_iq_data[dims_in[0]][dims_in[1]][dims_in[2]][dims_in[3]];
  float channel_est_iq_data[dims_in[0]][dims_in[1]][dims_in[2]][dims_in[3]];

  float rx_fd_iq_data02[in_size];
  float tx_pilot_iq_data02[in_size];
  float channel_est_iq_data02[in_size];

  if (data_type == 1) {
  char* file_path = file_path_rx_fd_iq;
  float *rx_fd_iq_data_arr = read_data(file_path, dims_in); // call the function and store the returned array pointer
  // check for any errors
  if (rx_fd_iq_data_arr == NULL) {
  printf("Error: cannot read data from file\n");
  return -1;
  }

  file_path = file_path_tx_pilot;
  float *tx_pilot_iq_arr = read_data(file_path, dims_in); // call the function and store the returned array pointer
  // check for any errors
  if (tx_pilot_iq_arr == NULL) {
  printf("Error: cannot read data from file\n");
  return -1;
  }

  file_path = file_path_channel_est;
  float *channel_est_iq_arr = read_data(file_path, dims_in); // call the function and store the returned array pointer
  // check for any errors
  if (channel_est_iq_arr == NULL) {
  printf("Error: cannot read data from file\n");
  return -1;
  }

  int i = 0, idx;
  for(int d1=0; d1<dims_in[0]; d1++) {
    for(int d2=0; d2<dims_in[1]; d2++) {
      for(int d3=0; d3<dims_in[2]; d3++) {
        for(int d4=0; d4< dims_in[3]; d4++) {
          rx_fd_iq_data[d1][d2][d3][d4]       = rx_fd_iq_data_arr[i];
          tx_pilot_iq_data[d1][d2][d3][d4]    = tx_pilot_iq_arr[i];
          channel_est_iq_data[d1][d2][d3][d4] = channel_est_iq_arr[i];
          idx = d1*dims_in[1]*dims_in[2]*dims_in[3] + d2*dims_in[2]*dims_in[3] + d3*dims_in[3] + d4;
          rx_fd_iq_data02[idx]       = rx_fd_iq_data_arr[i];
          tx_pilot_iq_data02[idx]    = tx_pilot_iq_arr[i];
          channel_est_iq_data02[idx] = channel_est_iq_arr[i];          
          i++;
        }
      }    
    }  
  }
  }
  else {
    int i = 0;
    for(int d1=0; d1< dims_in[0]; d1++)
    {for(int d2=0; d2< dims_in[1]; d2++) 
        {for(int d3=0; d3< dims_in[2]; d3++) 
            { for(int d4=0; d4< dims_in[3]; d4++)  
            {rx_fd_iq_data[d1][d2][d3][d4]  = 1.0;
            tx_pilot_iq_data[d1][d2][d3][d4]  = 1.0;
            channel_est_iq_data[d1][d2][d3][d4]  = 1.0;
            i++;}  
            }    
        }  
    }
}

  float *p_rx_fd_iq_data = &(rx_fd_iq_data[0][0][0][0]);
  float *p_tx_pilot_iq_data = &(tx_pilot_iq_data[0][0][0][0]);
  float *p_channel_est_iq_data = &(channel_est_iq_data[0][0][0][0]);
  for (int ii=0; ii<in_size; ii++) {
    if (rx_fd_iq_data02[ii] != p_rx_fd_iq_data[ii]) printf("%d differs %f %f\n",ii,rx_fd_iq_data02[ii], p_rx_fd_iq_data[ii]);
    if (tx_pilot_iq_data02[ii] != p_tx_pilot_iq_data[ii]) printf("%d differs %f %f\n",ii,tx_pilot_iq_data02[ii], p_tx_pilot_iq_data[ii]);
    if (channel_est_iq_data02[ii] != p_channel_est_iq_data[ii]) printf("%d differs %f %f\n",ii,channel_est_iq_data02[ii], p_channel_est_iq_data[ii]);
  }

  float *input_data;// = read_input_data_from_file_as_float(file_path, 1);
  float *output0;
  
  SetInput(0, rx_fd_iq_data02);
  SetInput(1, tx_pilot_iq_data02);
  SetInput(2, channel_est_iq_data02);
  printf("Set inputs done...\n");  

  printf("Warming up ...\n");  
  for (int i = 0; i < n_iterations_warmup_gpu; ++i) {
    Run();
    size_t out_sz0 = GetOutput(0, &output0);

    printf("Output size: %zu \n", out_sz0);
  }

  printf("Running...\n");

  clock_gettime(CLOCK_REALTIME, &start_time);
  for (int i = 0; i < n_iterations_inference; ++i) {
    Run();
  }
  clock_gettime(CLOCK_REALTIME, &end_time);
  double total_t = dur_sec(&start_time, &end_time);

  // get output 
  size_t out_sz0 = GetOutput(0, &output0);
  printf("Output size0: %zu\n", out_sz0);

  float* offsets = (float*)output0;

  if (WRITEOUTPUTDATA){
  // Write predicted data to file 
  write_data(offsets, file_path_predict_output_trt_c, dims_out);
  }

  if (PRINT_OUTPUT) {
    // validation: only for recorded data 
    if (data_type == 1) {
        char* file_path = file_path_predict_output_python;
        float *pred_output_python = read_data(file_path, dims_out); // call the function and store the returned array pointer
        int num_pass = 0;
        float ms_error = 0.0; // Initialize the error to zero
        for(int i=0;i<in_size;i++){   
          ms_error += pow(offsets[i]-pred_output_python[i], 2); // Add the squared difference of the corresponding elements
          if(offsets[i]==pred_output_python[i])
              {num_pass++;}  
        }
        ms_error /= (in_size); // Divide the error by the number of elements
        printf("Result Tensor :\n");
        printf("\n TF-RT C API Simu                 , TF-RT C API Real-Time");   
        for(int i=0;i< 20;i++){    
            printf("\n TF C API:%.19f, TF Python:%.19f", offsets[i],pred_output_python[i]);
        } 

        printf("\n \n ***Valdiation Results: ***");
        printf ("\n pass %d out of %ld\n ", num_pass, in_size);
        printf("rmse: %f \n", sqrt(ms_error));
        if (num_pass == in_size)
        {printf ("valdiation test: Pass\n ");} 
        else 
        {printf ("Failed\n ");} 
    }
  }

  printf("Mean exec time: %f msec\n", (total_t / n_iterations_inference)*1000);

  for (int i = 0; i < num_inputs_; ++i) {
    TF_DeleteTensor(input_tensors_[i]);
  }

  for (int i = 0; i < num_outputs_; ++i) {
    TF_DeleteTensor(output_tensors_[i]);
  }

  //free(input_data);
  //free(rx_fd_iq_data_arr);
  //free(tx_pilot_iq_arr);
  //free(channel_est_iq_arr);
  TF_CloseSession(sess_, status_);
  TF_DeleteSession(sess_, status_);
  TF_DeleteGraph(graph_);
  TF_DeleteStatus(status_);
  printf("TensorflowModel was deleted\n");
    printf("frame_number %d\n", frame_number);
  frame_number = 10;
  printf("frame_number %d\n", frame_number);
  return 0;
}