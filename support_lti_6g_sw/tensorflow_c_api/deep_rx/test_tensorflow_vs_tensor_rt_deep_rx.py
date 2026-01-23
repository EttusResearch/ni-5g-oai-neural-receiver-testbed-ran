import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-67417425-63b0-bc02-41e4-3222e636925a'
import tensorflow as tf
# Enable memory growth such that not all GPU memory is allocated at once
gpu_device = tf.config.list_physical_devices(device_type='GPU')
tf.config.experimental.set_memory_growth(gpu_device[0], True)

from tensorflow import keras
import numpy as np
import time
# Import statistics Library
import statistics
from tensorflow.python.compiler.tensorrt import trt_convert as trt
from tensorflow.python.saved_model import tag_constants
print('Tensorflow Version:', tf.__version__)
#Check Tensor core GPU
# The below code check whether a Tensor-core GPU is present.
from tensorflow.python.client import device_lib
def check_tensor_core_gpu_present():
    local_device_protos = device_lib.list_local_devices()
    for line in local_device_protos:
        if "compute capability" in str(line):
            compute_capability = float(line.physical_device_desc.split("compute capability: ")[-1])
            if compute_capability>=7.0:
                return True
    
print("Tensor Core GPU Present:", check_tensor_core_gpu_present())
tensor_core_gpu = check_tensor_core_gpu_present()

#################################
# configuration
#################################
TTIs = 1
num_PRBs = 24
N_warmup_run = 50
N_run = 1000
run_tensorflow = True
run_tensorRT = True
trt_precision= "FP32" # "FP16" or "FP32"
#model_path = '/home/agaber/workarea/deep-rx/model/sionna_2023_09_05/deep_rx.h5'
# model_path = '/home/agaber/workarea/deep-rx/model/deep_rx_res_net_blocks_1.h5'
# saved_model_path = '/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214/'
# trt_model_path = '/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214_trt/'

# Low Complexity Model: 11 layers with 64 channels each
# model_path = '/home/sheali/NI/lti-6g-sw-link-simulators/dseifert/lte/model/complexity_tradeoff/num_channels_64_prb_6/deep_rx_ch_all_channels_prb_variable_mod_qpsk.h5'
# Low Complexity Model: 11 layers with 32 channels each
# model_path = '/home/sheali/NI/lti-6g-sw-link-simulators/dseifert/lte/model/complexity_tradeoff/num_channels_32_prb_6/deep_rx_ch_exponential_prb_6_mod_qpsk_channels_32.h5'
# Low Complexity Model: 5 Layers with 32 channels
# model_path = '/home/sheali/NI/lti-6g-sw-link-simulators/temp/deep_rx_5layers_32chanels/deep_rx_5layers_32chanels.h5'
# Low Complexity Model: 5 Layers with 64 channels
# model_path = '/home/sheali/NI/lti-6g-sw-link-simulators/temp/deep_rx_5layers_64chanels/deep_rx_5layers_64chanels.h5'
# Low Complexity Model: 4 Layers with 64 channels
# model_path = '/home/sheali/NI/lti-6g-sw-link-simulators/temp/deep_rx_4layers_64chanels/deep_rx_4layers_64chanels.h5'

# Low Complexity Model: 3 Layers with 64 channels
model_path = '/home/sheali/NI/lti-6g-sw-link-simulators/temp/deep_rx_3layers_64chanels/deep_rx_3layers_64chanels.h5'

# Directory to save temporary TF saved model and TF-TRT saved model 
saved_model_path = '/home/sheali/NI/temp/deep_rx_saved_model'
trt_model_path = '/home/sheali/NI/temp/deep_rx_saved_model_trt'

def make_dir_if_not_exists(dir_path = './'):
  if not os.path.isdir(dir_path):
      try:
          os.makedirs(dir_path)
          print(f'Created dir: {dir_path}')
      except Exception as exc:
          raise Exception from exc
make_dir_if_not_exists(dir_path = saved_model_path)
make_dir_if_not_exists(dir_path = trt_model_path)
#----------------------------------------------------------------------------------------------------------------
ndims = [TTIs, 14, 12*num_PRBs, 2]
# Create random data
rx_fd_data = np.random.default_rng().standard_normal(size=(ndims[0], ndims[1],ndims[2], ndims[3]), dtype='float32')
tx_pilot_fd = np.random.default_rng().standard_normal(size=(ndims[0], ndims[1],ndims[2], ndims[3]), dtype='float32')
raw_ce_fd_data = np.random.default_rng().standard_normal(size=(ndims[0], ndims[1],ndims[2], ndims[3]), dtype='float32')
rx_data_input = tf.constant(rx_fd_data)
tx_pilot_input = tf.constant(tx_pilot_fd)
raw_ce_fd_data= tf.constant(raw_ce_fd_data)
#inputs = [rx_data_input, tx_pilot_input, raw_ce_fd_data]
inputs = [rx_fd_data , tx_pilot_fd, raw_ce_fd_data]

# create path
def create_path (model_path):
    if not os.path.isdir(model_path):
      print('Create new folder for deepRx model: ' + model_path)
      os.makedirs(model_path)

# load h5 model
def load_model(model_path):
    # TF 2.13
    #model = tf.keras.saving.load_model(model_path, custom_objects=None, compile=False, safe_mode=True)
    # TF 2.8 /t2.14
    model = tf.keras.models.load_model(model_path, custom_objects=None, compile=False) #, safe_mode=True)
    model.summary()
    #model = tf.keras.models.load_model(model_path)
    return model

# save model in Saved Model format
def save_model_SavedModel(model, save_path):
    # save model
    tf.saved_model.save(model, save_path)


# check paths
create_path (saved_model_path)
create_path (trt_model_path)

# load h5 model
model = load_model(model_path)

# save model in savedModel format
save_model_SavedModel(model, saved_model_path)

############################################
# Test DeepRx model using default Tensorflow
############################################
elapsed_time_tensorflow = []
elapsed_time_tensorflow = [0 for i in range(N_run)] 
if run_tensorflow:
  # warm up GPU
  for i in range(N_warmup_run):
    #pred_rx_bit = model.predict(inputs)
    # preds = model.predict(inputs) # Usman Disable for now to have no printing progress
    preds = model(inputs) # Same as model.predict() without the printing progress

  # run inference
  for i in range(N_run):
    start_time = time.time()
    # preds = model.predict(inputs) # Usman Disable for now to have no printing progress
    preds = model(inputs) # Same as model.predict() without the printing progress
    end_time = time.time()
    elapsed_time_tensorflow  = np.append(elapsed_time_tensorflow , end_time - start_time)
    #print(end_time - start_time) --> disable it, it leads to longer latency

############################################
# Test DeepRx model using TensorRT
############################################
elapsed_time_tensorRT = []
elapsed_time_tensorRT = [0 for i in range(N_run)] 
if run_tensorRT:
  # Run inference using TensorRT
  if trt_precision == "FP16":
    print('Converting to TF-TRT FP16...')
    converter = trt.TrtGraphConverterV2(
      input_saved_model_dir=saved_model_path,
      precision_mode=trt.TrtPrecisionMode.FP16
    )
  elif trt_precision == "FP32":
    print('Converting to TF-TRT FP32...')
    converter = trt.TrtGraphConverterV2(
      input_saved_model_dir=saved_model_path,
      precision_mode=trt.TrtPrecisionMode.FP32
    )
  # Convert the model into TRT compatible segments
  trt_func = converter.convert()
  converter.summary()

  # Save the converted model in TRT
  converter.save(trt_model_path)

  trt_model_loaded = tf.saved_model.load(trt_model_path,tags=[tag_constants.SERVING]) 

  signature_keys = list(trt_model_loaded.signatures.keys())
  print(signature_keys)
  infer = trt_model_loaded.signatures['serving_default']
  print(infer.structured_outputs)
  '''
  signature_keys = list(trt_func.signatures.keys())
  print(signature_keys)
  infer = trt_func.signatures['serving_default']
  print(infer.structured_outputs)
   '''
  # warm up GPU
  for i in range(N_warmup_run):
    pred_rx_bit = infer (rx_data_in =rx_data_input, tx_pilot_in=tx_pilot_input, raw_channel_est_in =raw_ce_fd_data)
  # run inference
  for i in range(N_run):
    start_time = time.time()
    pred_rx_bit = infer (rx_data_in =rx_data_input, tx_pilot_in=tx_pilot_input, raw_channel_est_in =raw_ce_fd_data)
    end_time = time.time()
    elapsed_time_tensorRT = np.append(elapsed_time_tensorRT, end_time - start_time)
    #print(end_time - start_time) --> disable it, it leads to longer latency

print("")
print('Configuration: ', f' num_PRBs {num_PRBs}, TTIs {TTIs}, trt precision {trt_precision}, ndims {ndims}, N_warmup_run {N_warmup_run}, N_run {N_run}, run_tensorflow {run_tensorflow}, run_tensorRT {run_tensorRT}') 
# Inference time
if run_tensorRT:
    print("Elapsed time of inference using TensorRT: ", (elapsed_time_tensorRT.sum()/N_run)*1000, " ms")
if run_tensorflow:
    print("Elapsed time of inference using TensorFlow: ", (elapsed_time_tensorflow.sum()/N_run)*1000, " ms")

#print(pred_rx_bit['Conv-Out'])
#print(pred_rx_bit['Conv-Out'].shape)
 
