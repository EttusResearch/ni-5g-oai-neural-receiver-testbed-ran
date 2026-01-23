1.) Build and execute the gNB Container:
  - Extract lti-6g-sw_oai-5g-ran.tar.gz
  - cd lti-6g-sw_oai-5g-ran
  - docker build . -t oai_gnb:1 -f docker/Dockerfile.base.ubuntu20
  - docker build . -t oai_gnb:2 -f docker/Dockerfile.build.ubuntu20 (pre-compiled flexric libs are included into the docker container)
  - Start Container (inside MobaXterm): docker run --privileged --rm --gpus all --network host -it --env DISPLAY=$DISPLAY --volume="$HOME/.Xauthority:/root/.Xauthority:rw" -v lti-6g-sw_oai-5g-ran:/oai-ran oai_gnb:2
  - Inside the container prompt:
      1.) . oaienv
      2.) Start the gNB with PHY Test + RF Simulator Mode
        prompt~:./cmake_targets/ran_build/build/nr-softmodem -O ./targets/PROJECTS/GENERIC-NR-5GC/CONF/gnb.band78.sa.fr1.106PRB.1x1.usrpx410_3300MHz.conf --gNBs.[0].min_rxtxtime 6 --rfsim --rfsimulator.serveraddr server --parallel-config PARALLEL_SINGLE_THREAD --phy-test -T 6 -d --MACRLCs.[0].ul_harq_round_max 1
        (OAI Scope tool should show up)
        
        gNB exposes a socket in rf sim mode for signal transfer with the attached UE
    
    
2.) Build and execute the FlexRIC Container on the same machine as the gNB:
  - Extract lti-6g-sw-oai-flexric-tecdem1x.tar.gz:
  - cd lti-6g-sw-oai-flexric-tecdem1x
  - build flexric container image
  - docker build . -t oai_flexric:1 -f ./docker/Dockerfile.flexric.base.ubuntu20 
  - docker build . -t oai_flexric:2 -f ./docker/Dockerfile.flexric.grpc.ubuntu20 
  - docker build . -t oai_flexric:3 -f ./docker/Dockerfile.flexric.supervisord.ubuntu20
  - Start Container: docker run --rm --network host -it oai_flexric:3
      - This directly runs the flexric with the xapp
      - The flexric communicates with gNB over a sctp network connection (here loopback 127.0.0.1)
  - Files created with the flexric build which are also needed inside the gNB (is already prepared)
  - flexric container:
      root@flexric:/oai-flexric/build# find . -name 'lib*.so'
         ./src/sm/gtp_sm/libgtp_sm.so
         ./src/sm/rc_sm/librc_sm.so
         ./src/sm/tc_sm/libtc_sm.so
         ./src/sm/slice_sm/libslice_sm.so
         ./src/sm/mac_sm/libmac_sm.so
         ./src/sm/rlc_sm/librlc_sm.so
         ./src/sm/kpm_sm/kpm_sm_v02.03/libkpm_sm.so
         ./src/sm/pdcp_sm/libpdcp_sm.so
         ./src/xApp/libe42_xapp_shared.so
         root@flexric:/oai-flexric# ls -l flexric.conf
         -rw-rw-r-- 1 root root 58 May 22 14:15 flexric.conf

3.) Build and execute the UE Container (maybe a different machine than gNB):
  - lti-6g-sw_oai-5g-ran.tar.gz
  - cd lti-6g-sw_oai-5g-ran
  - docker build . -t oai_ue:1 -f docker/Dockerfile.base.ubuntu20noNvidia
  - docker build . -t oai_ue:2 -f docker/Dockerfile.build.ue.ubuntu20
  - Start Container: docker run --privileged --rm --network host -it oai_ue:2
  - Inside the container prompt:
      1.) . oaienv
      2.) Start the UE with  PHY Test + RF Simulator Mode
        prompt~:./cmake_targets/ran_build/build/nr-uesoftmodem --rfsim --rfsimulator.serveraddr "gNB-IP-Address e.g. 11.22.33.44" --phy-test --numerology 1 -O ./targets/PROJECTS/GENERIC-NR-5GC/CONF/ue.conf --reconfig-file ./docker/reconfig.raw --rbconfig-file ./docker/rbconfig.raw
        
        Important:
          - Enter the IP address of the gNB in RF Sim mode for signal transfer
          - The resource config for the UE from RRC need to be set on the UE side (only phy test mode), there are 2 raw files created from the gNB which need to be included, we created them for the 6PRB config and copied it into the docker container!

4.) Test Executor lti-6g-sw-test-executor-deploy:
    - Use Python 3.11.x
    - Create Python virtual environment for python 3.11
    - Activate the virtual environment
    - Install all Python libs via the requirements.txt
    
    ####################################################################################################################
    terminal 1: Run the test executor where the test itself is implemented and executed
    (.venv) PS C:\...\lti-6g-sw-test-executor\src> py .\appTE.py (Start a python web server which represents the test executor)
    Dash is running on http://127.0.0.1:5000/ (test executor logs are visible on this url)
    
     * Serving Flask app 'appTE'
     * Debug mode: off
    WARNING: This is a development server. Do not use it in a production deployment. Use a production WSGI server instead.
     * Running on http://127.0.0.1:5000
    Press CTRL+C to quit
    ####################################################################################################################
    
    Start with the jupyter notebook to run a snr sweep test: src\demoSnrSweepwBridgeRfSim.ipynb
    Run all of the following notebook cells one after the other
    - import lib(s)
    - test params settings, for rf sim execution set "rfSimIsUsed=1"
    - createTestScenarioConfigList to create the test config inside the test executor
    - exec test: teBridge.runCurrentConfigs (wait until it is finished) check also the scope from the gNB
    - get Results
    - Create Plot

gNB and UE machine linux OS:
$ lsb_release --all
No LSB modules are available.
Distributor ID: Ubuntu
Description:    Ubuntu 20.04.6 LTS
Release:        20.04
Codename:       focal

gNB Machine$ nvidia-smi
Wed May 22 14:29:48 2024
+---------------------------------------------------------------------------------------+
| NVIDIA-SMI 535.171.04             Driver Version: 535.171.04   CUDA Version: 12.2     |
|-----------------------------------------+----------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |         Memory-Usage | GPU-Util  Compute M. |
|                                         |                      |               MIG M. |
|=========================================+======================+======================|
|   0  NVIDIA A100-PCIE-40GB          Off | 00000000:B6:00.0 Off |                    0 |
| N/A   33C    P0              32W / 250W |     13MiB / 40960MiB |      0%      Default |
|                                         |                      |             Disabled |
+-----------------------------------------+----------------------+----------------------+

+---------------------------------------------------------------------------------------+
| Processes:                                                                            |
|  GPU   GI   CI        PID   Type   Process name                            GPU Memory |
|        ID   ID                                                             Usage      |
|=======================================================================================|
|    0   N/A  N/A      1715      G   /usr/lib/xorg/Xorg                            4MiB |
+---------------------------------------------------------------------------------------+