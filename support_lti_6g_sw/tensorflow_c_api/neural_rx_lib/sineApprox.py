import numpy as np
from keras.layers import Dense, Activation
from keras.models import Sequential
import tensorflow as tf
from sklearn.model_selection import train_test_split

#import pdb

# Create the dataset
numSamples = 2**18
X = 2*2*np.pi * np.random.rand(numSamples,1)
y = (np.sin(X)+1)/2 #np.sin(X)

# split into train and test datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# determine the number of input features
n_features = X_train.shape[1]
print(f'n_features: {n_features}')
numNeurons = 64 #128
# define model
model = Sequential([
    Dense(numNeurons, kernel_initializer='he_normal', input_shape=(n_features,)),
    Activation('sigmoid'),
    Dense(numNeurons, kernel_initializer='he_normal'),
    Activation('sigmoid'),
    Dense(numNeurons, kernel_initializer='he_normal'),
    Activation('sigmoid'),
    Dense(8, activation='relu', kernel_initializer='he_normal'),
    Dense(1)
    ])

model.compile(loss='mean_squared_error', optimizer='adam', metrics=['mean_squared_error'])

for i in range(1):
    model.fit(X_train, y_train, epochs=60, batch_size=1024, verbose=0)
    predictions = model.predict(X_train)
    print(np.mean(np.square(predictions - y_train)))

# pdb.set_trace()

print(model.predict(np.array([0.0, np.pi/2., np.pi, 3.0*np.pi/2.0, 2.0*np.pi]).reshape(-1,1)))
print(f"{np.sin(np.array([0.0, np.pi/2., np.pi, 3.0*np.pi/2.0, 2.0*np.pi]).reshape(-1,1))}")

model.save('/home/bbachman/tf214/neural_rx_lib/dummy.h5')

# python sineApprox.py
# python /home/bbachman/tf214/neural_rx_lib/export_keras_model_to_SavedModel_TRT.py --model-path /home/bbachman/tf214/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/tensorflow_c_api/neural_rx_lib/deeprx_model/model_37k_13Symbols_6bit_output/deep_rx.h5 --save-path /home/bbachman/tf214/lti-6g-sw_oai-5g-ran/support_lti_6g_sw/tensorflow_c_api/neural_rx_lib/build/ --saved-model-format trt_frozen_graph --trt-precision FP32