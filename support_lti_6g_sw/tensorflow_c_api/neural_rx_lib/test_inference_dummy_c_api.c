// gcc -O3 -std=c11  -Iinclude run-tf2-ssd.c -Llib -ltensorflow -o run-tf2-ssd
//#define _POSIX_C_SOURCE 200809L
// gcc test_inference_deep_rx_trt_c_api.c -ltensorflow -lm -o test_inference_deep_rx_trt_c_api.o
// gcc /home/sheali/NI/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/tensorflow_c_api/deep_rx/test_inference_deep_rx_trt_c_api.c -ltensorflow -lm -o /home/sheali/NI/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/tensorflow_c_api/deep_rx/test_inference_deep_rx_trt_c_api.o
// gcc /home/bbachman/tf214/neural_rx_lib/test_inference_dummy_c_api.c -ltensorflow -lm -o /home/bbachman/tf214/neural_rx_lib/test_inference_dummy_c_api.o


#include <tensorflow/c/c_api.h>
///#include <time.h>

#include <math.h>

#include "test_inference_dummy_c_api.h"

bool PRINT_OUTPUT = true;

TF_Status *status_;
TF_Graph *graph_;
TF_Session *sess_;

TF_Output *inputs_;
TF_Tensor **input_tensors_;
int num_inputs_ = 3;

TF_Output *outputs_;
TF_Tensor **output_tensors_;
int num_outputs_ = 1;

int inferenceEnabled;
int batch_size;
float *rx_fd_iq_data;
float *tx_pilot_iq_data;
float *channel_est_iq_data;
float *outputData;
size_t out_size;

void create_input_data_float(const int64_t dims_in[],
                             float **rx_fd_iq_data_in,
                             float **tx_pilot_iq_data_in,
                             float **channel_est_iq_data_in,
                             float value)
{
  // float delta = 2*pi/num;
  // float *buffer = calloc(num, 4);
  // float *buffer2 = calloc(num, 4);
  // buffer[0] = 0.0;
  // for (int idx=1; idx<num; idx++) {
  //   buffer[idx]=buffer[idx-1]+delta;
  // }
  // if (bufIdx==0) {
  //   free(buffer2);
  //   return buffer;
  // }
  
  // for (int idx=0; idx<num; idx++) {
  //   buffer2[idx]=buffer[(idx+num/4)%num];
  // }
  // free(buffer);
  // return buffer2; 
  // Scale data back to nd array instead of 1d array

  int arrSize = dims_in[0] * dims_in[1] * dims_in[2] * dims_in[3]; // 10*14*72*2; // change this according to your needs
  *rx_fd_iq_data_in       = calloc(arrSize, 4); // float == 32bit == 4bytes
  *tx_pilot_iq_data_in    = calloc(arrSize, 4);
  *channel_est_iq_data_in = calloc(arrSize, 4);

  int idx;
  for(int d0=0;       d0<dims_in[0]; d0++) {
    for(int d1=0;     d1<dims_in[1]; d1++) {
      for(int d2=0;   d2<dims_in[2]; d2++) {
        for(int d3=0; d3<dims_in[3]; d3++) {
          idx = d0*dims_in[1]*dims_in[2]*dims_in[3] + d1*dims_in[2]*dims_in[3] + d2*dims_in[3] + d3;
          (*rx_fd_iq_data_in)[idx]       = value;
          (*tx_pilot_iq_data_in)[idx]    = value;
          (*channel_est_iq_data_in)[idx] = value;
        }  
      }    
    }  
  }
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

// Adapt this
void AddInput(const char *op_name,
              int op_out_id,
              int input_id,
              const int64_t dims_in[ndims],
              const int ndimsIn)
{
  const TF_Output oper_out = ParseTensorName(op_name, op_out_id);
  size_t num_elements = 1;
  for (int z = 0; z < ndimsIn; z++) {
    num_elements *= dims_in[z];
  }
  printf ("num_elements %ld \n", num_elements);
  const TF_DataType t_type = TF_OperationOutputType(oper_out);
  const size_t num_bytes = TF_DataTypeSize(t_type) * num_elements;
  printf ("num_bytes %ld \n", num_bytes);
  TF_Tensor *tensor = TF_AllocateTensor(t_type, dims_in, ndimsIn, num_bytes);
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

void SetupInference(const int64_t dims_in[], const int64_t dims_out[]) {
  // ********* Configuration
  // First, let’s provide information about tensor dimensionality and the data it should contain:
  // Model path
  const char *pb_file = "./support_lti_6g_sw/tensorflow_c_api/neural_rx_lib/build/model_trt_fp32_ch_fading.pb";
  //const char *pb_file = "./support_lti_6g_sw/tensorflow_c_api/neural_rx_lib/build/model_trt_fp32.pb";
  
  //-------------------------------------------
  //-------------------------------------------
  printf("Hello from TensorFlow C library version %s\n", TF_Version());
  
  // create graph
  graph_ = TF_NewGraph();
  // Tensorflow API also provides a handy data structure for catching errors:
  status_ = TF_NewStatus();

  // Load graph
  printf("Load graph Before\n");
  LoadFrozenModel(pb_file);
  printf("Load graph After\n");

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
  // Adapt this using the nvidia saved model cli saved_model_cli show --dir show --dir /home/sheali/NI/temp/deep_rx_saved_model_trt  --tag_set serve --signature_def serving_default
  // The given SavedModel SignatureDef contains the following input(s):
  //   inputs['raw_channel_est_in'] tensor_info:
  //       dtype: DT_FLOAT
  //       shape: (-1, 14, -1, 2)
  //       name: serving_default_raw_channel_est_in:0
  //   inputs['rx_data_in'] tensor_info:
  //       dtype: DT_FLOAT
  //       shape: (-1, 14, -1, 2)
  //       name: serving_default_rx_data_in:0
  //   inputs['tx_pilot_in'] tensor_info:
  //       dtype: DT_FLOAT
  //       shape: (-1, 14, -1, 2)
  //       name: serving_default_tx_pilot_in:0
  // The given SavedModel SignatureDef contains the following output(s):
  //   outputs['Conv-Out'] tensor_info:
  //       dtype: DT_FLOAT
  //       shape: (-1, 14, -1, 8)
  //       name: PartitionedCall:0
  // Method name is: tensorflow/serving/predict
    
  AddInput("rx_data_in",         0, 0, dims_in, ndims); 
  AddInput("tx_pilot_in",        0, 1, dims_in, ndims);
  AddInput("raw_channel_est_in", 0, 2, dims_in, ndims);

  // Define output from the model
  outputs_ = calloc(num_outputs_, sizeof(TF_Output));
  output_tensors_ = calloc(num_outputs_, sizeof(TF_Tensor *));
  // add output and register output:
  // There might be a bug
  AddOutput("Identity", 0, 0);
}

int RunInference(float *rx_fd_iq_data,
                 float *tx_pilot_iq_data,
                 float *channel_est_iq_data,
                 float **outputData,
                 size_t *out_size,
                 int runWarmup)
{
  //printf("Set input 0\n");
  SetInput(0, rx_fd_iq_data);
  //printf("Set input 1\n");
  SetInput(1, tx_pilot_iq_data);
  //printf("Set input 2\n");
  SetInput(2, channel_est_iq_data);
  //printf("Set inputs done...\n");  

  float *outDataInternal;
  if (runWarmup==1) {
    int n_iterations_warmup_gpu = 50;
    // printf("Warming up ...\n");  
    for (int i = 0; i < n_iterations_warmup_gpu; ++i) {
      Run();
      *out_size = GetOutput(0, &outDataInternal);
      //printf("Output size (bytes): %zu \n", *out_size);
    }
  }
  else {
    Run();
    *out_size = GetOutput(0, &outDataInternal);
  }
  *outputData = outDataInternal;
  return 0;
}

int FreeInferenceMemory() {
  float *outputDataInternal;
  GetOutput(0, &outputDataInternal);

  float* offsets = (float*)outputDataInternal;

  for (int i = 0; i < num_inputs_; ++i) {
    TF_DeleteTensor(input_tensors_[i]);
  }

  for (int i = 0; i < num_outputs_; ++i) {
    TF_DeleteTensor(output_tensors_[i]);
  }

  TF_CloseSession(sess_, status_);
  TF_DeleteSession(sess_, status_);
  TF_DeleteGraph(graph_);
  TF_DeleteStatus(status_);

  free(rx_fd_iq_data);
  free(tx_pilot_iq_data);
  free(channel_est_iq_data);

  printf("TensorflowModel was deleted\n");
  return 0;
}