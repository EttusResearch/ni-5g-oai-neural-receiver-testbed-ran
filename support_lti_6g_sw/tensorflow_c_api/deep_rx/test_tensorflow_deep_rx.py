import os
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

#################################
# configuration
#################################
num_PRBs = 6
TTIs = 10
ndims = [TTIs, 14, 12*num_PRBs, 2]
N_warmup_run = 10
N_run = 10
run_tensorflow = True
run_tensorRT = True

model_path = '/home/agaber/workarea/deep-rx/model/sionna_2023_09_05/deep_rx.h5'
#model_path = '/home/agaber/workarea/deep-rx/model/deep_rx_res_net_blocks_1.h5'
saved_model_path = '/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214/'
trt_model_path = '/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214_trt/'

#----------------------------------------------------------------------------------------------------------------
# Create random data
rx_fd_data = np.random.default_rng().standard_normal(size=(ndims[0], ndims[1],ndims[2], ndims[3]), dtype='float32')
tx_pilot_fd = np.random.default_rng().standard_normal(size=(ndims[0], ndims[1],ndims[2], ndims[3]), dtype='float32')
raw_ce_fd_data = np.random.default_rng().standard_normal(size=(ndims[0], ndims[1],ndims[2], ndims[3]), dtype='float32')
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
    pred_rx_bit = model.predict(inputs)

  # run inference
  for i in range(N_run):
    start_time = time.time()
    preds = model.predict(inputs)
    end_time = time.time()
    elapsed_time_tensorflow  = np.append(elapsed_time_tensorflow , end_time - start_time)
    print(end_time - start_time)

  print("Elapsed time of inference using TensorFlow: ", (elapsed_time_tensorflow.sum()/N_run)*1000, " ms")
