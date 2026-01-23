#include <stdlib.h>
#include <stdio.h>
#include "tensorflow/c/c_api.h"

void NoOpDeallocator(void* data, size_t a, void* b) {}

int main()
{
    //********* Read model
    // create graph
    TF_Graph* Graph = TF_NewGraph();
    // Tensorflow API also provides a handy data structure for catching errors:
    TF_Status* Status = TF_NewStatus();

    // Prepare a Session
    TF_SessionOptions* SessionOpts = TF_NewSessionOptions();
    TF_Buffer* RunOpts = NULL;

    // provide information about the model to be loaded:
    const char* saved_model_dir = "lstm2/";
    const char* tags = "serve"; // default model serving tag; can change in future
    int ntags = 1;

    // Instantiate the session
    TF_Session* Session = TF_LoadSessionFromSavedModel(SessionOpts, RunOpts, saved_model_dir, &tags, ntags, Graph, NULL, Status);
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
    //TODO : need to use saved_model_cli to read saved_model arch
    // A useful computation graph accepts at least one tensor. A user is responsible to provide complete information about inputs. 
    // This information includes node names, data types and shape of the tensor.

    //How to get graph node names and indices?
    //Tensorflow provides a tool “saved_model_cli” that can show information about graph inputs/outputs and even do adhoc testing of the model.

    // set number of inputs
    int NumInputs = 1;
    TF_Output* Input = (TF_Output*)malloc(sizeof(TF_Output) * NumInputs);

    //Tell what nodes in the graphs will be accepting the input:
    //Replace the node name placeholders and indices with actual values.
    // TF_Output t0 = {TF_GraphOperationByName(Graph, “<node0>”), <idx0>};
    // TF_Output t1 = {TF_GraphOperationByName(Graph, “<node1>”), <idx1>};
    TF_Output t0 = {TF_GraphOperationByName(Graph, "serving_default_input_1"), 0};

    if(t0.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName serving_default_input_1\n");
    else
	printf("TF_GraphOperationByName serving_default_input_1 is OK\n");
    
    // register the inputs:
    Input[0] = t0;
    
    //********* Get Output tensor -Define Outputs
    // set number of outputs
    int NumOutputs = 1;
    TF_Output* Output = (TF_Output*)malloc(sizeof(TF_Output) * NumOutputs);

    TF_Output t2 = {TF_GraphOperationByName(Graph, "StatefulPartitionedCall"), 0};
    if(t2.oper == NULL)
        printf("ERROR: Failed TF_GraphOperationByName StatefulPartitionedCall\n");
    else	
	printf("TF_GraphOperationByName StatefulPartitionedCall is OK\n");
    
    // register the outputs:
    Output[0] = t2;

    //********* Allocate data for inputs & outputs
    // Create the pointers to the arrays:
    TF_Tensor** InputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumInputs);
    TF_Tensor** OutputValues = (TF_Tensor**)malloc(sizeof(TF_Tensor*)*NumOutputs);

    /* create tensors with data here */
    // tensor0 = ...;
    // tensor1 = ...;
    // First, let’s provide information about tensor dimensionality and the data it should contain:
    int ndims = 2;
    int64_t dims[] = {1,30};
    float data[1*30] ;//= {1,1,1,1,1,1,1,1,1,1};
    for(int i=0; i< (1*30); i++)
    {
        data[i] = 1.00;
    }
    int ndata = sizeof(float)*1*30 ;// This is tricky, it number of bytes not number of element
    // create a tensor:
    TF_Tensor* int_tensor = TF_NewTensor(TF_FLOAT, dims, ndims, data, ndata, &NoOpDeallocator, 0);
    if (int_tensor != NULL)
    {
        printf("TF_NewTensor is OK\n");
    }
    else
	printf("ERROR: Failed TF_NewTensor\n");

    // Assign input tensors with the actual data:
    InputValues[0] = int_tensor;
    
    // **** Run the Session
    // We are finally in s position to run the computation graph on the provided inputs.
    TF_SessionRun(Session, NULL, Input, InputValues, NumInputs, Output, OutputValues, NumOutputs, NULL, 0,NULL , Status);
    // Upon success, the Status will carry “TF_OK” and the OutputValues will have a non-zero pointer to the output tensor(s).
    if(TF_GetCode(Status) == TF_OK)
    {
        printf("Session is OK\n");
    }
    else
    {
        printf("%s",TF_Message(Status));
    }

    // //Free memory
    TF_DeleteGraph(Graph);
    TF_DeleteSession(Session, Status);
    TF_DeleteSessionOptions(SessionOpts);
    TF_DeleteStatus(Status);


    void* buff = TF_TensorData(OutputValues[0]);
    float* offsets = (float*)buff;
    printf("Result Tensor :\n");
    for(int i=0;i<10;i++)
    {
        printf("%f\n",offsets[i]);
    }  
}
