# deep Rx example: list name of input and output of tensors
# https://www.tensorflow.org/guide/saved_model#cli_to_inspect_and_execute_savedmodel'
# run those commands on terminal
# saved_model_cli show --dir /home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel/ --tag_set serve --signature_def serving_default
# the following command shows all available tag-sets in the SavedModel:
# saved_model_cli show --dir /home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel/

# The following command shows all available SignatureDef keys for a tag set:
# saved_model_cli show --dir /home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel/ --tag_set serve

# To show all inputs and outputs TensorInfo for a specific SignatureDef, pass in the SignatureDef key to signature_def option. 
# This is very useful when you want to know the tensor key value, dtype and shape of the input tensors for executing the computation graph later. 
# For example:
# saved_model_cli show --dir /home/agaber/workarea/deep-rx/model/sionna-2.0_SavedModel/ --tag_set serve --signature_def serving_default

# To show all available information in the SavedModel, use the --all option. For example:
# saved_model_cli show --dir /tmp/saved_model_dir --all