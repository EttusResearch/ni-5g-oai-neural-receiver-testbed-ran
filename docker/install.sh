#!/bin/bash
mkdir -p $INST_DIR/tf214
cd $INST_DIR/tf214
python3.10 -m venv .venv
source .venv/bin/activate
python3.10 -m pip install --upgrade pip
pip install numpy==1.26.0
pip install tensorflow[and-cuda]==2.14

wget https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-x86_64/cudnn-linux-x86_64-8.8.0.121_cuda11-archive.tar.xz
tar -xf cudnn-linux-x86_64-8.8.0.121_cuda11-archive.tar.xz
cp -r cudnn-linux-x86_64-8.8.0.121_cuda11-archive/lib $INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cudnn

echo 'alias sudo='sudo PATH="$PATH" HOME="$HOME" LD_LIBRARY_PATH="$LD_LIBRARY_PATH"'' >> ~/.bashrc 
echo '# CUDA and CUDNN for TF 2.14' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cuda_runtime/lib/' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cublas/lib/' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cufft/lib/' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/curand/lib/' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cusolver/lib/' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cusparse/lib/' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib/' >> ~/.bashrc 
echo '# For libnvinfer required for tensorrt' >> ~/.bashrc 
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST_DIR/tf214/.venv/lib/python3.10/site-packages/tensorrt/' >> ~/.bashrc 
echo '# For dealing with ptx errors tensorflow' >> ~/.bashrc 
echo 'export PATH=$INST_DIR/tf214/.venv/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin/:$PATH' >> ~/.bashrc
. $HOME/.bashrc
ldconfig

wget -q --no-check-certificate https://storage.googleapis.com/tensorflow/libtensorflow/${FILENAME} && \
tar -C /usr/local -xzf ${FILENAME} && \
ldconfig /usr/local/lib