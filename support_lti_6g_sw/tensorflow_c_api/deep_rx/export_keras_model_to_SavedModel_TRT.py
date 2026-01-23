"""Export Script for Keras .h5 TF model to TF/TF-TRT Saved Model or Frozen Graph .pb"""
import os
import argparse
import tensorflow as tf
def load_model(model_path):
    # TF 2.13
    #model = tf.keras.saving.load_model(model_path, custom_objects=None, compile=False, safe_mode=True)
    # TF 2.8
    model = tf.keras.models.load_model(model_path, custom_objects=None, compile=False) #, safe_mode=True)
    return model

# save model in Saved Model format
def save_model_SavedModel(model_path:str, save_path:str):
    # load model
    model = load_model(model_path)
    # save model
    tf.saved_model.save(model, save_path)

# save model in frozen_graph format
def save_model_frozen_graph(model_path:str, save_path:str):
    # load model
    model = load_model(model_path)
    # Export the model
    with tf.compat.v1.Session() as sess:
        output_node_names = [output.op.name for output in model.outputs]
        input_graph_def = sess.graph.as_graph_def()
        frozen_graph_def = tf.compat.v1.graph_util.convert_variables_to_constants(
            sess, input_graph_def, output_node_names)
        with tf.io.gfile.GFile(save_path + '/frozen_graph.pb', 'wb') as f:
            f.write(frozen_graph_def.SerializeToString())

# save model in trt format
def save_model_trt(model_path:str, save_path:str, trt_precision:str):
    from tensorflow.python.compiler.tensorrt import trt_convert as trt
    # create path to save in SavedModel first
    saved_model_path = save_path +'_'+trt_precision+'_'+ "savedmodel/"

    if not os.path.isdir(saved_model_path):
        print('Create new folder for deepRx model in SavedModel: ' + saved_model_path)
        os.makedirs(saved_model_path)
    
    # save model in savedModel format
    save_model_SavedModel(model_path, saved_model_path)
    if trt_precision == "FP16":
        print('Converting to TF-TRT FP16...')
        converter = trt.TrtGraphConverterV2(input_saved_model_dir=saved_model_path,
                                            precision_mode=trt.TrtPrecisionMode.FP16)
    elif trt_precision == "FP32":
        print('Converting to TF-TRT FP32...')
        converter = trt.TrtGraphConverterV2(input_saved_model_dir=saved_model_path,
                                            precision_mode=trt.TrtPrecisionMode.FP32)
    
    # Convert the model into TRT compatible segments
    trt_func = converter.convert()
    converter.summary()
    # Save the converted model in TRT
    converter.save(save_path)

# save model in trt frozen graph format
# To run TF-TRT model with TF C API the model should be exported to frozen graph
def save_model_trt_graph_format(model_path:str, save_path:str, trt_precision:str):
    #To run TF-TRT model with TF C API the model should be exported to frozen graph
    #!python3
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    from tensorflow.python.compiler.tensorrt import trt_convert as trt
    # create path to save in SavedModel first
    saved_model_path = os.path.join(save_path, "tf_saved_model",'')
    if not os.path.isdir(saved_model_path ):
        print('Create new folder for deepRx model in SavedModel: ' + saved_model_path )
        os.makedirs(saved_model_path)
    
    # save model in savedModel format
    save_model_SavedModel(model_path, saved_model_path)

    if trt_precision == "FP16":
        print('Converting to TF-TRT FP16...')
        converter = trt.TrtGraphConverterV2(input_saved_model_dir=saved_model_path,
                                            precision_mode=trt.TrtPrecisionMode.FP16)
    elif trt_precision == "FP32":
        print('Converting to TF-TRT FP32...')
        converter = trt.TrtGraphConverterV2(input_saved_model_dir=saved_model_path,
                                            precision_mode=trt.TrtPrecisionMode.FP32)
    trt_model_dir = "trt_saved_model_"+ trt_precision
    # create path to save model in trt 
    trt_model_path = os.path.join(save_path, trt_model_dir,'')

    if not os.path.isdir(trt_model_path):
        print('Create new folder for deepRx model in TRT: ' + trt_model_path)
        os.makedirs(trt_model_path)
    # Convert the model into TRT compatible segments
    converter.convert()
    converter.summary()
    # Save the converted model in TRT
    converter.save(trt_model_path)

    # create path to save model in trt graph
    trt_model_graph_dir = "trt_frozen_graph_model"+ trt_precision
    trt_model_graph_path = os.path.join(save_path, trt_model_graph_dir,'')

    if not os.path.isdir(trt_model_graph_path):
        print('Create new folder for deepRx model in TRT graph: ' + trt_model_graph_path)
        os.makedirs(trt_model_graph_path)

    # FP16
    if trt_precision == "FP16":
        m = tf.saved_model.load(trt_model_path)
        ff = m.signatures['serving_default']
        ff = convert_variables_to_constants_v2(ff)
        graph_def = ff.graph.as_graph_def(True)
        tf.io.write_graph(graph_def, '.', trt_model_graph_path +  'model_trt_fp16.pb', as_text=False)
    # FP32
    if trt_precision == "FP32":
        m = tf.saved_model.load(trt_model_path)
        ff = m.signatures['serving_default']
        ff = convert_variables_to_constants_v2(ff)
        graph_def = ff.graph.as_graph_def(True)
        tf.io.write_graph(graph_def, '.', trt_model_graph_path + 'model_trt_fp32.pb', as_text=False)

if __name__ == "__main__":
    
    enable_cli_args = True
    if enable_cli_args:
        # parse arguments
        parser = argparse.ArgumentParser(description="Export Keras .h5 model to TF-TRT Saved Model.")
        parser.add_argument("--model-path", type=str, default="", help="Full path to keras .h5 model.")
        parser.add_argument("--save-path", type=str, default="", help="Full path location to save model of `saved-model-format`.")
        parser.add_argument("--saved-model-format", type=str, default="", help="Either saved_model or frozen_graph or trt_model or trt_frozen_graph.")
        parser.add_argument("--trt-precision", type=str, default="", help="Either FP32 or FP16.")
        args = parser.parse_args()
        print(args)
        model_path = args.model_path
        save_path = args.save_path
        saved_model_format = args.saved_model_format
        trt_precision = args.trt_precision
    else:
        model_path = './deep_rx_3layers_64chanels.h5'
        # Saved model format
        save_path = './SavedModel_tf214_trt_graph/'
        # Frozen graph format
        # "tf_saved_model" or "tf_frozen_graph_model" or trt_saved_model or "trt_frozen_graph_model"
        saved_model_format = "trt_frozen_graph"
        #TRT precision "FP16" or "FP32" or (not supported currently "INT8")
        trt_precision= "FP32" 

    # create results folder if not existing
    
    if not os.path.isdir(save_path):
        print('Create new folder for deepRx model: ' + save_path)
        os.makedirs(save_path)
    if saved_model_format == "tf_saved_model":
        save_model_SavedModel(model_path, save_path)
    elif saved_model_format == "tf_frozen_graph_model":
        #raise Exception('ERROR: Check it first, it gives an error')
        save_model_frozen_graph(model_path, save_path)
    elif saved_model_format == "trt_saved_model":
        save_model_trt(model_path, save_path, trt_precision )
    elif saved_model_format == "trt_frozen_graph_model": # Use trt_frozen_graph with TF-TRT C-API
        save_model_trt_graph_format(model_path, save_path, trt_precision)