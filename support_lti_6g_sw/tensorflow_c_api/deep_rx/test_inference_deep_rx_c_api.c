// gcc test_inference_deep_rx_c_api.c -ltensorflow -lm -o test_inference_deep_rx_c_api.o
#include <stdlib.h>
#include <stdio.h>
#include "tensorflow/c/c_api.h"
#include <time.h>
#include <assert.h>
#include <math.h>

void NoOpDeallocator(void* data, size_t a, void* b) {}

float *read_data(char *filename, int64_t dims_in[] ) {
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
  // close the file
  fclose(fp);
  // return the array pointer
  return arr;
}

int write_data(float* offsets, char *filename, int64_t dims_out[]) {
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

TF_SessionOptions* CreateSessionOptions1(double percentage) {
    TF_Status* status = TF_NewStatus();
    TF_SessionOptions* options = TF_NewSessionOptions();

    // the following is an equivalent of setting this in Python:
    // config = tf.ConfigProto( allow_soft_placement = True )
    // config.gpu_options.allow_growth = True
    // config.gpu_options.per_process_gpu_memory_fraction = percentage

    // create a byte-array for the serialized ProtoConfig, set the mandatory bytes (first three and last four)
    uint8_t config[15] = { 0x32, 0xb, 0x9, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x20, 0x1, 0x38, 0x1 };

    // convert the desired percentage into a byte-array
    //uint8_t* bytes = reinterpret_cast<uint8_t*>(&percentage);
    uint8_t* bytes = (uint8_t*) &percentage;

    // put it to the config byte-array, from 3 to 10:
    for (int i = 0; i < sizeof(percentage); i++) {
        config[i + 3] = bytes[i];
    }
    TF_SetConfig(options, (void*)config, 15, status);

    if(TF_GetCode(status) == TF_OK){
        printf("TF Session is OK\n");
    }
    else{
        printf("%s",TF_Message(status));
        TF_DeleteStatus(status);
        return NULL;
    }

    TF_DeleteStatus(status);
    return options;
}

TF_SessionOptions* CreateSessionOptions2(double percentage) {
    TF_Status* status = TF_NewStatus();
    TF_SessionOptions* options = TF_NewSessionOptions();

    uint8_t intra_op_parallelism_threads = 14;
    uint8_t inter_op_parallelism_threads = 1;
    /* This is the output of this: config = tf.ConfigProto()
    config.intra_op_parallelism_threads = 1
    config.inter_op_parallelism_threads = 1
    config.use_per_session_threads=False
    serialized = config.SerializeToString()
    result = ["0x"+c.encode('hex') for c in serialized] */
    //uint8_t buf[]={0x10,intra_op_parallelism_threads,0x28,inter_op_parallelism_threads};
    // python3 -c "import tensorflow as tf; config = tf.compat.v1.ConfigProto(); config.intra_op_parallelism_threads = 14; config.inter_op_parallelism_threads = 1; serialized = config.SerializeToString(); print(serialized);"
    uint8_t buf[]={0x10,0x0e,0x28,0x01};

    TF_SetConfig(options, buf,sizeof(buf),status);

    if(TF_GetCode(status) == TF_OK){
        printf("TF Session is OK\n");
    }
    else{
        printf("%s",TF_Message(status));
        TF_DeleteStatus(status);
        return NULL;
    }

    TF_DeleteStatus(status);
    return options;
}

int main()
{   // ********* Configuration
    // First, let’s provide information about tensor dimensionality and the data it should contain:
    int numTTIs = 1;
    int numPRBs = 6;
    int n_iterations_inference = 1000;
    int n_iterations_warmup_gpu = 50;
    int data_type = 1; // 0: dummy data, 1: recorded data
    double percentage = 0.990;
    //const char* saved_model_dir = "/home/agaber/workarea/deep-rx/models/deep_rx_res_net_blocks_1_SavedModel/";
    const char* saved_model_dir = "/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214_trt_graph/savedmodel/";
    // provide path to data 
    // data paths if not dummy
    char* file_path_rx_fd_iq = "/home/agaber/workarea/deep-rx/deeprx_data_sample/rx_data_input_1d_2023_09_05-15_43_33_329.txt";
    char* file_path_tx_pilot = "/home/agaber/workarea/deep-rx/deeprx_data_sample/tx_pilot_input_1d_2023_09_05-15_43_33_329.txt";
    char* file_path_channel_est = "/home/agaber/workarea/deep-rx/deeprx_data_sample/raw_ch_est_input_1d_2023_09_05-15_43_33_329.txt";
    char* file_path_predict_output_c = "/home/agaber/workarea/deep-rx/deeprx_data_sample/predic_output_c.txt";
    char* file_path_predict_output_python = "/home/agaber/workarea/deep-rx/deeprx_data_sample/pred_rx_bits_output_1d_2023_09_05-15_43_33_666.txt";
  
    //char* file_path_rx_fd_iq = "/home/agaber/workarea/deep-rx/deeprx_data_sample/rx_data_input_1d_2023_09_25-16_11_24_054.txt";
    //char* file_path_tx_pilot = "/home/agaber/workarea/deep-rx/deeprx_data_sample/tx_pilot_input_1d_2023_09_25-16_11_24_054.txt";
    //char* file_path_channel_est = "/home/agaber/workarea/deep-rx/deeprx_data_sample/raw_ch_est_input_1d_2023_09_25-16_11_24_054.txt";
    //char* file_path_predict_output_c = "/home/agaber/workarea/deep-rx/deeprx_data_sample/predic_output_c.txt";
    //char* file_path_predict_output_python = "/home/agaber/workarea/deep-rx/deeprx_data_sample/pred_rx_bits_output_1d_2023_09_25-16_14_42_837.txt";

    // for elapsed time
    long start_time, end_time, elapsed_time, start_time_i, end_time_i;
    int ndims = 4;
  const int64_t dims_in[4] = {numTTIs, 13, numPRBs * 12, 2};
  const int64_t dims_out[4] = {numTTIs, 13, numPRBs * 12, 6};
    int64_t in_size = dims_in[0] * dims_in[1] * dims_in[2] * dims_in[3];
    //********* Read model
    // create graph
    TF_Graph* Graph = TF_NewGraph();
    // Tensorflow API also provides a handy data structure for catching errors:
    TF_Status* Status = TF_NewStatus();

    // Prepare a Session
    TF_SessionOptions* SessionOpts = TF_NewSessionOptions();
    TF_Buffer* RunOpts = NULL;

    // provide information about the model to be loaded:
    
    const char* tags = "serve"; // default model serving tag; can change in future
    int ntags = 1;

    // Instantiate the session
    //TF_Session* Session = TF_LoadSessionFromSavedModel(SessionOpts, RunOpts, saved_model_dir, &tags, ntags, Graph, NULL, Status);
    TF_Session* Session = TF_LoadSessionFromSavedModel(CreateSessionOptions2(percentage), RunOpts, saved_model_dir, &tags, ntags, Graph, NULL, Status);
    // Note: - Technically, the session has been restored from the SavedModel.
    //       - The session object is created but is not ready yet to accept any input.
    if(TF_GetCode(Status) == TF_OK)
    {
        printf("TF_LoadSessionFromSavedModel OK\n");
    }
    else
    {
        printf("%s",TF_Message(Status));
    }

    //****** Get input tensor -Define Inputs
    //How to get graph node names and indices?
    //Tensorflow provides a tool “saved_model_cli” that can show information about graph inputs/outputs and even do adhoc testing of the model.
    // A useful computation graph accepts at least one tensor. A user is responsible to provide complete information about inputs. 
    // This information includes node names, data types and shape of the tensor.

    // set number of inputs
    int NumInputs = 3;
    TF_Output* Input = (TF_Output*)malloc(sizeof(TF_Output) * NumInputs);
    //int input_size = dims_in[0]*dims_in[1]*dims_in[2]*dims_in[3];
    //TF_Output* Input = (TF_Output*)malloc(sizeof(float)* input_size * NumInputs);

    //Tell what nodes in the graphs will be accepting the input:
    //Replace the node name placeholders and indices with actual values.
    // TF_Output t0 = {TF_GraphOperationByName(Graph, “<node0>”), <idx0>};
    // TF_Output t1 = {TF_GraphOperationByName(Graph, “<node1>”), <idx1>};
    TF_Output in0 = {TF_GraphOperationByName(Graph, "serving_default_RX-Data-In"), 0};
    if(in0.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName serving_default_RX-Data-In\n");
    else
	printf("TF_GraphOperationByName serving_default_RX-Data-In is OK\n");
    
    TF_Output in1 = {TF_GraphOperationByName(Graph, "serving_default_TX-Pilot-In"), 0};
    if(in1.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName serving_default_TX-Pilot-In\n");
    else
	printf("TF_GraphOperationByName serving_default_TX-Pilot-In is OK\n");

    TF_Output in2 = {TF_GraphOperationByName(Graph, "serving_default_Raw-Channel-Est-In"), 0};
    if(in1.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName serving_default_Raw-Channel-Est-In\n");
    else
	printf("TF_GraphOperationByName serving_default_Raw-Channel-Est-In is OK\n");

    // register the inputs:
    // inputs = [rx_data_input, tx_pilot_input, raw_ch_est_input]
    Input[0] = in0;
    Input[1] = in1;
    Input[2] = in2;
    
    //********* Get Output tensor -Define Outputs
    // set number of outputs
    int NumOutputs = 1;
    TF_Output* Output = (TF_Output*)malloc(sizeof(TF_Output) * NumOutputs);

    TF_Output out0 = {TF_GraphOperationByName(Graph, "StatefulPartitionedCall"), 0};
    if(out0.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall\n");
    else	
	printf("TF_GraphOperationByName StatefulPartitionedCall is OK\n");
    
    // register the outputs:
    Output[0] = out0;

    //********* Allocate data for inputs & outputs
    // Create the pointers to the arrays:
    TF_Tensor** InputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumInputs);
    TF_Tensor** OutputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumOutputs);

    /* create tensors with data here */
    // tensor0 = ...;
    // tensor1 = ...;
    // First, let’s provide information about tensor dimensionality and the data it should contain:
    //int ndims = 4;
    //int64_t dims[] = {10, 14, 72, 2};
    
    // Scale data back to nd array instead of 1d array 
    float rx_fd_iq_data[dims_in[0]][dims_in[1]][dims_in[2]][dims_in[3]];
    float tx_pilot_iq_data[dims_in[0]][dims_in[1]][dims_in[2]][dims_in[3]];
    float channel_est_iq_data[dims_in[0]][dims_in[1]][dims_in[2]][dims_in[3]];
    // Use real world /simulated data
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

        int i = 0;
        for(int d1=0; d1< dims_in[0]; d1++)
        {for(int d2=0; d2< dims_in[1]; d2++) 
            {for(int d3=0; d3< dims_in[2]; d3++) 
                { for(int d4=0; d4< dims_in[3]; d4++)  
                {rx_fd_iq_data[d1][d2][d3][d4]  = rx_fd_iq_data_arr[i];
                tx_pilot_iq_data[d1][d2][d3][d4]  = tx_pilot_iq_arr[i];
                channel_est_iq_data[d1][d2][d3][d4]  = channel_est_iq_arr[i];
                i++;}  
                }    
            }  
        }
        }
    // Use dummy data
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
    
    int ndata = sizeof(float)* in_size; //10*14*72*2 ;// This is tricky, it number of bytes not number of element
    // create a tensor:
    TF_Tensor* rx_fd_iq_data_in_tensor = TF_NewTensor(TF_FLOAT, dims_in, ndims,rx_fd_iq_data, ndata, &NoOpDeallocator, 0);
    TF_Tensor* tx_pilot_in_tensor = TF_NewTensor(TF_FLOAT, dims_in, ndims, tx_pilot_iq_data, ndata, &NoOpDeallocator, 0);
    TF_Tensor* channel_est_in_tensor = TF_NewTensor(TF_FLOAT, dims_in, ndims, channel_est_iq_data, ndata, &NoOpDeallocator, 0);

    if (rx_fd_iq_data_in_tensor != NULL)
    {printf("TF_NewTensor (rx_fd_iq_data_int_tensor) is OK\n");}
    else
	printf("ERROR: Failed TF_NewTensor (rx_fd_iq_data_int_tensor)\n");

    if (tx_pilot_in_tensor != NULL)
    {printf("TF_NewTensor (tx_pilot_in_tensor) is OK\n");}
    else
	printf("ERROR: Failed TF_NewTensor (tx_pilot_in_tensor)\n");

        if (channel_est_in_tensor != NULL)
    {printf("TF_NewTensor (channel_est_in_tensor) is OK\n");}
    else
	printf("ERROR: Failed TF_NewTensor channel_est_in_tensor)\n");

    // Assign input tensors with the actual data:
    InputValues[0] = rx_fd_iq_data_in_tensor;
    InputValues[1] = tx_pilot_in_tensor;
    InputValues[2] = channel_est_in_tensor;

    // **** Run the Session - dummy execution to load the model
    // We are finally in a position to run the computation graph on the provided inputs.
    printf("Warming up ...\n");  
    for (int i = 0; i< n_iterations_warmup_gpu;i++){
    // We are finally in s position to run the computation graph on the provided inputs.
    TF_SessionRun(Session, NULL, Input, InputValues, NumInputs, Output, OutputValues, NumOutputs, NULL, 0,NULL , Status);
    } 
    
    printf("Running...\n");;
    
    start_time = get_nanos(); // get the time before the function call
    // **** Run the Session
    for (int i = 0; i< n_iterations_inference;i++){
    start_time_i = get_nanos(); // get the time before the function call  
    // We are finally in s position to run the computation graph on the provided inputs.
    TF_SessionRun(Session, NULL, Input, InputValues, NumInputs, Output, OutputValues, NumOutputs, NULL, 0,NULL , Status);
    end_time_i = get_nanos();// get the time after the function call
    //printf(" \n The inference time of iteration %d took %ld microseconds to execute. ", i, (end_time_i - start_time_i)/1000);
    
    } 
    end_time = get_nanos();// get the time after the function call

    // Upon success, the Status will carry “TF_OK” and the OutputValues will have a non-zero pointer to the output tensor(s).
    if(TF_GetCode(Status) == TF_OK){
        printf("TF Session is OK\n");
    }
    else{
        printf("%s",TF_Message(Status));
    }

    // read output
    void* buff = TF_TensorData(OutputValues[0]);
    float* offsets = (float*)buff;

    // Write predicted data to file 
    write_data(offsets, file_path_predict_output_c, dims_out);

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
        printf("\n TF C API     , TF Python");   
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

    printf(" \n The inference time took %ld microseconds to execute.\n\n ", ((end_time - start_time)/1000)/n_iterations_inference);
    
    //Free memory
    TF_DeleteGraph(Graph);
    TF_DeleteSession(Session, Status);
    TF_DeleteSessionOptions(SessionOpts);
    TF_DeleteStatus(Status);

    //free(data);
    free(Input);
    free(Output);
    for (int i = 0; i < NumInputs; i++) {
        free(InputValues[i]);
    }
    for (int i = 0; i < NumOutputs; i++) {
        free(OutputValues[i]);
    }
    free(InputValues);
    free(OutputValues);

    return 0;
}
