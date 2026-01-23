#Create your model using Tensorflow. For illustration purposes, we’ll be using a Keras sequential model (from here).
import tensorflow as tf
from tensorflow import keras
import numpy as np
 
# Define a simple sequential model
# 'model_path = '/home/agaber/workarea/deep-rx/model/sionna_2023_09_05/deep_rx.h5'
model_path = '/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214/'
model = tf.saved_model.load(model_path) 

SAVED_MODEL_DIR = model_path

#Convert the model using the TF-TRT converter.
from tensorflow.python.compiler.tensorrt import trt_convert as trt
 
# Instantiate the TF-TRT converter
# you can adjust precison/shape and so on here
# look to: https://docs.nvidia.com/deeplearning/frameworks/tf-trt-user-guide/index.html
converter = trt.TrtGraphConverterV2(
   input_saved_model_dir=SAVED_MODEL_DIR,
   precision_mode=trt.TrtPrecisionMode.FP32
)
 
# Convert the model into TRT compatible segments
trt_func = converter.convert()
converter.summary()
# Save the converted model
saved_model_dir_trt = "'/home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel_tf214_trt/'"
converter.save(saved_model_dir_trt)