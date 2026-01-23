#!python3
import tensorflow as tf
import numpy as np
num_PRBs = 24
TTIs = 1
ndims = [TTIs, 14, 12*num_PRBs, 2]
N_warmup_run = 50
N_run = 1000
trt_model_path = '/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214_trt/'
m = tf.saved_model.load(trt_model_path)
infer= m.signatures['serving_default']
x = tf.ones(shape=(ndims[0], ndims[1],ndims[2], ndims[3]))
# It should print the following indicating that TensorRT infer libraries are loaded
# Linked TensorRT version: 7.1.3
# Successfully opened dynamic library libnvinfer.so.7
# Loaded TensorRT version: 7.1.3
# Successfully opened dynamic library libnvinfer_plugin.so.7
import time
elapsed_time_tensorRT = []
elapsed_time_tensorRT = [0 for i in range(N_run)] 
for i in range(N_warmup_run):
    pred_rx_bit = infer (rx_data_in =x, tx_pilot_in=x, raw_channel_est_in =x)
# run inference
for i in range(N_run):
    start_time = time.time()
    pred_rx_bit = infer (rx_data_in =x, tx_pilot_in=x, raw_channel_est_in =x)
    end_time = time.time()
    elapsed_time_tensorRT = np.append(elapsed_time_tensorRT, end_time - start_time)
    print(end_time - start_time)
print("Elapsed time of inference using TensorRT: ", (elapsed_time_tensorRT.sum()/N_run)*1000, " ms")
