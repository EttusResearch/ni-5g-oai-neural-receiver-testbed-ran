# Documentation

# Summary
This document contains the steps necessary to successfully install NVIDIA CUDA Drivers and Tensorflow version 2.14 with TensorRT support, and Tensorflow C-API on a *freshly installed Ubuntu 20.04 LTS server* hosting NVIDIA A100 GPU and Intel Xeon CPU.

## Goal
We would like to install the dependencies required to run a TensorFlow Keras model for inference using TF C-API on NVIDIA A100 GPU. Additionally we would like to employ NVIDIA TensorRT to speed up inference. 



## First Step

Verify the Linux system and kernel installed.

```bash
user@dre-elbe-s14:~$ hostnamectl
   Static hostname: dre-elbe-s14
         Icon name: computer-server
           Chassis: server
        Machine ID: d37a616b90794cac9f2303d703c5cc70
           Boot ID: 094021f8118048f3a58dc8877c4459ef
  Operating System: Ubuntu 20.04.5 LTS
            Kernel: Linux 5.15.0-91-generic
      Architecture: x86-64
```

## NVIDIA Driver Installation

The following instructions are derived from [cuda-installation-guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) available on [docs.nvidia.com](https://docs.nvidia.com)

* As specified here [Tensorflow Tested build configurations](https://www.tensorflow.org/install/source#tested_build_configurations) we need to meet the following requirements

**GPU**
|Version	        |Python version	|Compiler	    |Build tools	|cuDNN	|CUDA|
|-                  |-              |-              |-              |-      |-   |
|tensorflow-2.15.0	|3.9-3.11	    |Clang 16.0.0	|Bazel 6.1.0	|8.9	|12.2|
|**tensorflow-2.14.0**	|3.9-3.11	    |Clang 16.0.0	|Bazel 6.1.0	|**8.7**	|**11.8**|


Verify the A100 GPU is visible

```bash
user@dre-elbe-s14:~$ lspci | grep -i nvidia
b6:00.0 3D controller: NVIDIA Corporation Device 20f1 (rev a1)
```
We can see the output shows that the device is present.

We need to check if the GCC is installed


```bash
user@dre-elbe-s14:~$ gcc --version

Command 'gcc' not found, but can be installed with:

sudo apt install gcc
```
Currently gcc is not installed so we have to first install it.
We can meet the requirements by installing the **build-essential** package
Run the following commands.
```bash
user@dre-elbe-s14:~$ sudo apt-get update
[sudo] password for user:
Hit:1 http://archive.ubuntu.com/ubuntu focal InRelease
Get:2 http://archive.ubuntu.com/ubuntu focal-updates InRelease [114 kB]
Hit:3 http://archive.ubuntu.com/ubuntu focal-backports InRelease
Get:4 http://archive.ubuntu.com/ubuntu focal-security InRelease [114 kB]
Get:5 http://archive.ubuntu.com/ubuntu focal-updates/main amd64 Packages [3,023 kB]
Get:6 http://archive.ubuntu.com/ubuntu focal-security/main amd64 Packages [2,643 kB]
Get:7 http://archive.ubuntu.com/ubuntu focal-security/main Translation-en [406 kB]
Fetched 6,299 kB in 2s (3,056 kB/s)
Reading package lists... Done
```

```bash
user@dre-elbe-s14:~$ sudo apt install build-essential
Reading package lists... Done
Building dependency tree
Reading state information... Done
The following additional packages will be installed:
  binutils binutils-common binutils-x86-64-linux-gnu dpkg-dev fakeroot g++ g++-9 gcc gcc-9
  libalgorithm-diff-perl libalgorithm-diff-xs-perl libalgorithm-merge-perl libasan5 libbinutils libc-dev-bin
  libc6-dev libcrypt-dev libctf-nobfd0 libctf0 libfakeroot libgcc-9-dev libitm1 liblsan0 libquadmath0
  libstdc++-9-dev libtsan0 libubsan1 linux-libc-dev make manpages-dev
Suggested packages:
  binutils-doc debian-keyring g++-multilib g++-9-multilib gcc-9-doc gcc-multilib autoconf automake libtool flex
  bison gcc-doc gcc-9-multilib gcc-9-locales glibc-doc libstdc++-9-doc make-doc
The following NEW packages will be installed:
  binutils binutils-common binutils-x86-64-linux-gnu build-essential dpkg-dev fakeroot g++ g++-9 gcc gcc-9
  libalgorithm-diff-perl libalgorithm-diff-xs-perl libalgorithm-merge-perl libasan5 libbinutils libc-dev-bin
  libc6-dev libcrypt-dev libctf-nobfd0 libctf0 libfakeroot libgcc-9-dev libitm1 liblsan0 libquadmath0
  libstdc++-9-dev libtsan0 libubsan1 linux-libc-dev make manpages-dev
0 upgraded, 31 newly installed, 0 to remove and 53 not upgraded.
Need to get 36.8 MB of archives.
After this operation, 170 MB of additional disk space will be used.
Do you want to continue? [Y/n]
```
type <samp> Y</samp> and press <samp> ENTER</samp> key. 

### Download and Install NVIDIA CUDA 11.8 driver debian package

The instructions for all cuda drivers are archived here: [CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive). Specifically for **CUDA 11.8** we can find the instructions at [CUDA Toolkit 11.8 Downloads](https://developer.nvidia.com/cuda-11-8-0-download-archive)
We select the **local debian** package for Linux x86_64 architecture, Debian distribution and version 11 to obtain the link to download ***.deb** file.  

Before we begin ensure that the linux kernel headers are up-to-date.
Run the following command
```bash
user@dre-elbe-s14:~$ sudo apt-get install linux-headers-$(uname -r)
Reading package lists... Done
Building dependency tree
Reading state information... Done
linux-headers-5.15.0-91-generic is already the newest version (5.15.0-91.101~20.04.1).
linux-headers-5.15.0-91-generic set to manually installed.
The following packages were automatically installed and are no longer required:
  fprintd libfprint-2-2 libpam-fprintd
Use 'sudo apt autoremove' to remove them.
0 upgraded, 0 newly installed, 0 to remove and 324 not upgraded.
```

We execute the following commands step-by-step to download, build and configure the CUDA debian package repository. The last command installs the driver and configures the GNOME display manager of ubuntu i.e. *gdm3*.
```bash
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2004-11-8-local/cuda-*-keyring.gpg /usr/share/keyrings/
hexdump -C /var/cuda-repo-ubuntu2004-11-8-local/cuda-*-keyring.gpg
sudo apt-get update
sudo apt-get -y install cuda-drivers-520 gdm3-
```
Within this link we can verify that **NVIDA driver version 520.61.05** will be installed. The debian file is roughly 3 GB in size 

Here is the output for executing each of the command mentioned above. You can skip the following if everything goes right.
```bash
user@dre-elbe-s14:~$ wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
--2024-01-09 10:51:43--  https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
Resolving developer.download.nvidia.com (developer.download.nvidia.com)... 152.199.20.126
Connecting to developer.download.nvidia.com (developer.download.nvidia.com)|152.199.20.126|:443... connected.
HTTP request sent, awaiting response... 200 OK
Length: 3181876424 (3.0G) [application/x-deb]
Saving to: ‘cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb’

cuda-repo-ubuntu2004-11-8-lo 100%[============================================>]   2.96G  29.9MB/s    in 97s

2024-01-09 10:53:20 (31.3 MB/s) - ‘cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb’ saved [3181876424/3181876424]
```

```bash
user@dre-elbe-s14:~$ sudo dpkg -i cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
[sudo] password for user:
Selecting previously unselected package cuda-repo-ubuntu2004-11-8-local.
(Reading database ... 192715 files and directories currently installed.)
Preparing to unpack cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb ...
Unpacking cuda-repo-ubuntu2004-11-8-local (11.8.0-520.61.05-1) ...
Setting up cuda-repo-ubuntu2004-11-8-local (11.8.0-520.61.05-1) ...

The public cuda-repo-ubuntu2004-11-8-local GPG key does not appear to be installed.
To install the key, run this command:
sudo cp /var/cuda-repo-ubuntu2004-11-8-local/cuda-368EAC11-keyring.gpg /usr/share/keyrings/
```

```bash
user@dre-elbe-s14:~$ sudo cp /var/cuda-repo-ubuntu2004-11-8-local/cuda-*-keyring.gpg /usr/share/keyrings/
user@dre-elbe-s14:~$ hexdump -C /var/cuda-repo-ubuntu2004-11-8-local/cuda-*-keyring.gpg
00000000  99 02 0d 04 63 35 e2 77  01 10 00 b0 c0 f8 9c eb  |....c5.w........|
00000010  d8 96 9d e3 36 c6 1c 44  77 3c c5 e5 a6 05 04 87  |....6..Dw<......|
00000020  7f 11 91 76 7d 2b 67 4d  b7 8b e0 41 81 6f 4b 15  |...v}+gM...A.oK.|
00000030  43 4a a3 65 98 4b 2c a4  31 0b 5c 32 e6 48 08 2e  |CJ.e.K,.1.\2.H..|
00000040  e4 e4 b3 d8 50 4d e6 27  aa 83 b4 4a 40 9b a7 7f  |....PM.'...J@...|
00000050  04 e2 35 d3 ab 28 3d bc  4a bb a6 f3 5d 81 d4 54  |..5..(=.J...]..T|
00000060  45 46 c8 81 0a 75 53 c9  ac b2 2c 07 e2 35 ca da  |EF...uS...,..5..|
00000070  2c 5b db 58 6a a6 b3 5b  f3 e2 48 d0 52 81 ca dd  |,[.Xj..[..H.R...|
00000080  6a 80 bb a0 3d a6 e8 cb  d3 93 07 e0 fe 96 13 78  |j...=..........x|
00000090  1e d1 85 7b 93 38 aa d4  37 76 4f 3f b1 43 52 ad  |...{.8..7vO?.CR.|
000000a0  bb d4 aa 38 9e 84 9e 56  54 66 25 26 de a4 4e 3a  |...8...VTf%&..N:|
000000b0  90 89 71 d0 c0 e9 19 88  46 4e fc 37 31 52 2e 9e  |..q.....FN.71R..|
000000c0  5a 45 11 ca 9c d5 25 d0  d7 bb c4 a9 27 67 37 5f  |ZE....%.....'g7_|
000000d0  1f 85 a6 5f c2 9b 5c cf  b3 ae b0 08 30 d2 a7 64  |..._..\.....0..d|
000000e0  b6 d9 1d b6 fe b9 e3 01  e1 f8 6d 1f 8f 1e dc ea  |..........m.....|
000000f0  f6 75 91 eb 43 f7 5d 1c  4f fe 21 72 f5 de e1 7e  |.u..C.].O.!r...~|
00000100  4a f7 d0 fe 46 08 a3 50  e7 92 e6 68 70 13 ba 88  |J...F..P...hp...|
00000110  f1 e2 0e a2 21 d8 70 69  5a 72 31 7a 77 c0 f5 c5  |....!.piZr1zw...|
00000120  2e b7 8f a6 d2 2e 56 b6  c5 08 11 18 fe 97 7d 86  |......V.......}.|
00000130  92 77 81 c5 db e3 39 52  79 66 6a 07 cf 8d 8c f4  |.w....9Ryfj.....|
00000140  19 ff 71 b2 db fd 63 7c  4d 6d f1 35 1f ee 7f aa  |..q...c|Mm.5....|
00000150  03 7e af 4f b6 c7 c9 2b  f6 1b bb e7 77 b6 0a a9  |.~.O...+....w...|
00000160  57 e8 51 15 f3 fe 32 c3  b8 b4 7b 18 ec b2 1d 79  |W.Q...2...{....y|
00000170  d1 58 92 de 8a c9 a3 29  6a ee db dc f0 ea 6e a5  |.X.....)j.....n.|
00000180  72 c0 9d 49 c2 5f d5 e6  0b 35 19 96 10 a4 1b ca  |r..I._...5......|
00000190  47 a2 3a 36 bf 87 bb 33  b2 9c 37 75 da 01 33 d1  |G.:6...3..7u..3.|
000001a0  2b 46 26 8a c9 bb 21 f9  3d bc ad b7 2c 06 d6 d0  |+F&...!.=...,...|
000001b0  73 6c e6 70 0d 7f 15 08  ec 13 45 a3 36 46 3b a7  |sl.p......E.6F;.|
000001c0  20 ff 40 dc 99 d7 6f 55  5c 78 68 9f f8 70 93 ee  | .@...oU\xh..p..|
000001d0  28 ae 0f 03 39 08 2a fa  41 80 7f 14 61 6f 39 41  |(...9.*.A...ao9A|
000001e0  44 7d 4c 3a 6e 4d 6a 80  2a b7 22 2a 9e b9 12 03  |D}L:nMj.*."*....|
000001f0  13 92 36 50 f9 cd 90 7f  bc 68 09 22 f8 f0 f0 8c  |..6P.....h."....|
00000200  e2 cd 62 0e 1f 16 5d 21  93 87 1f 00 11 01 00 01  |..b...]!........|
00000210  b4 27 4b 69 74 6d 61 6b  65 72 20 3c 63 6f 6d 70  |.'Kitmaker <comp|
00000220  75 74 65 5f 69 6e 73 74  61 6c 6c 65 72 40 6e 76  |ute_installer@nv|
00000230  69 64 69 61 2e 63 6f 6d  3e 89 02 39 04 13 01 02  |idia.com>..9....|
00000240  00 23 05 02 63 35 e2 77  02 1b 2f 07 0b 09 08 07  |.#..c5.w../.....|
00000250  03 02 01 06 15 08 02 09  0a 0b 04 16 02 03 01 02  |................|
00000260  1e 01 02 17 80 00 0a 09  10 91 cd 13 f9 36 8e ac  |.............6..|
00000270  11 c9 5b 0f ff 66 de 85  bb 4d f5 db a5 29 77 44  |..[..f...M...)wD|
00000280  a7 05 53 2b 38 86 ef 99  ab 85 d0 1e 6f e8 ec db  |..S+8.......o...|
00000290  dc fb e5 df 25 00 f8 03  23 21 9b cf 5f 89 60 d6  |....%...#!.._.`.|
000002a0  cf e6 ca cc fe 3e 6e 1a  4f ac 0e 78 0c ba 76 41  |.....>n.O..x..vA|
000002b0  0d 51 ae c3 dc 5c 1f 83  bf f1 db 82 16 b5 03 4b  |.Q...\.........K|
000002c0  4f 19 19 61 56 5b c6 8a  59 e3 08 2b 60 d1 71 6a  |O..aV[..Y..+`.qj|
000002d0  bb 82 42 c7 34 63 ad 70  bc 58 99 f7 24 5f d0 38  |..B.4c.p.X..$_.8|
000002e0  c4 a6 a0 ce 2e 3b bb 58  b3 a0 f6 93 df da c4 e8  |.....;.X........|
000002f0  1f fa 24 83 89 31 36 ec  b5 55 72 37 62 2a 3c e3  |..$..16..Ur7b*<.|
00000300  a6 41 33 5b 76 c8 6c 60  80 ec 2c 1e 77 89 61 2b  |.A3[v.l`..,.w.a+|
00000310  9b ad 71 82 3b cc 74 65  25 ed f1 74 a4 25 79 5c  |..q.;.te%..t.%y\|
00000320  13 ca c7 ef 76 ea 7c 68  b3 5f e9 ba f1 3b fc 38  |....v.|h._...;.8|
00000330  7b 43 76 4b c7 57 5e 4e  43 7c 47 ba c1 55 8b 58  |{CvK.W^NC|G..U.X|
00000340  f3 88 ed 5f 46 f8 01 f5  73 18 7c 1b bd 92 17 88  |..._F...s.|.....|
00000350  7e 5d 48 4f 5a 33 33 db  0b f1 02 1c a8 cf 24 99  |~]HOZ33.......$.|
00000360  02 9c ee c6 01 64 c5 6b  56 32 dd 3a 65 90 fd da  |.....d.kV2.:e...|
00000370  c6 3b 1e 22 be ad df fd  62 ff 23 9a c2 d2 ef 36  |.;."....b.#....6|
00000380  9f 8d ec a9 48 d9 4e a1  cd 7e 05 96 81 e5 f0 f6  |....H.N..~......|
00000390  3b 24 22 e3 4b ed 6b 6d  5c 41 4e a2 47 14 5f 73  |;$".K.km\AN.G._s|
000003a0  ab 77 3c 2d ef 8c 39 4b  4a 44 7b 5c 0f 73 37 88  |.w<-..9KJD{\.s7.|
000003b0  fb 46 c8 73 40 20 d0 4f  bd ec 1d cd aa f8 b1 cd  |.F.s@ .O........|
000003c0  28 df ff b2 d4 42 24 39  e4 16 5d 88 af e9 5f 0e  |(....B$9..]..._.|
000003d0  dd 0c 84 31 7f e7 8a fb  a2 2d d5 37 99 bb da 6d  |...1.....-.7...m|
000003e0  13 33 87 f6 af 8d 7f 43  a1 59 7f 4f 0d 31 4c 5d  |.3.....C.Y.O.1L]|
000003f0  9e 02 13 b8 63 19 1c 8b  c5 39 40 6e 83 74 0b be  |....c....9@n.t..|
00000400  e4 d0 c4 09 a5 2d 32 07  51 07 d8 f4 a7 6a eb 48  |.....-2.Q....j.H|
00000410  2c ba 15 57 7d 27 df 86  fd ce 52 5c 55 0e 58 7a  |,..W}'....R\U.Xz|
00000420  37 dd df 0a 65 35 18 71  7a 00 53 86 b8 2a eb 4c  |7...e5.qz.S..*.L|
00000430  7a 8c 7b d4 67 25 f0 d6  07 32 a3 4b 67 31 fe b1  |z.{.g%...2.Kg1..|
00000440  fb 4c 2a f0 11 38 21 18  6b 13 20 57 7c 51 50 10  |.L*..8!.k. W|QP.|
00000450  64 aa e8 3e 8f 09 db 58  6d 84 3c fe 2f c1 82 e1  |d..>...Xm.<./...|
00000460  f6 ae e9 bd ed f7 df 50  93 d7 f6 cc bf 02 30 c2  |.......P......0.|
00000470  79 b8 a8 f4 c1                                    |y....|
00000475
```

```bash
user@dre-elbe-s14:~$ sudo apt-get update
Get:1 file:/var/cuda-repo-ubuntu2004-11-8-local  InRelease [1,575 B]
Get:1 file:/var/cuda-repo-ubuntu2004-11-8-local  InRelease [1,575 B]
Hit:2 http://archive.ubuntu.com/ubuntu focal InRelease
Get:3 http://archive.ubuntu.com/ubuntu focal-updates InRelease [114 kB]
Get:4 file:/var/cuda-repo-ubuntu2004-11-8-local  Packages [33.6 kB]
Hit:5 http://archive.ubuntu.com/ubuntu focal-backports InRelease
Hit:6 http://archive.ubuntu.com/ubuntu focal-security InRelease
Fetched 114 kB in 1s (127 kB/s)
Reading package lists... Done
```
```bash
user@dre-elbe-s14:~$ sudo apt-get -y install cuda-drivers-520 gdm3-
Reading package lists... Done
Building dependency tree
Reading state information... Done
The following packages were automatically installed and are no longer required:
  fprintd libfprint-2-2 libpam-fprintd
Use 'sudo apt autoremove' to remove them.
The following additional packages will be installed:
  dctrl-tools dkms libnvidia-cfg1-525 libnvidia-common-520 libnvidia-common-525 libnvidia-compute-520
  libnvidia-compute-525 libnvidia-decode-520 libnvidia-decode-525 libnvidia-encode-520 libnvidia-encode-525
  libnvidia-extra-525 libnvidia-fbc1-520 libnvidia-fbc1-525 libnvidia-gl-520 libnvidia-gl-525 libvdpau1
  libxnvctrl0 mesa-vdpau-drivers nvidia-compute-utils-520 nvidia-compute-utils-525 nvidia-dkms-520
  nvidia-dkms-525 nvidia-driver-520 nvidia-driver-525 nvidia-kernel-common-520 nvidia-kernel-common-525
  nvidia-kernel-source-520 nvidia-kernel-source-525 nvidia-modprobe nvidia-prime nvidia-settings
  nvidia-utils-520 nvidia-utils-525 screen-resolution-extra vdpau-driver-all xserver-xorg-video-nvidia-520
  xserver-xorg-video-nvidia-525
Suggested packages:
  debtags menu libvdpau-va-gl1 nvidia-vdpau-driver nvidia-legacy-340xx-vdpau-driver
  nvidia-legacy-304xx-vdpau-driver
Recommended packages:
  libnvidia-compute-525:i386 libnvidia-decode-525:i386 libnvidia-encode-525:i386 libnvidia-fbc1-525:i386
  libnvidia-gl-525:i386
The following packages will be REMOVED:
  gdm3 ubuntu-desktop ubuntu-desktop-minimal
The following NEW packages will be installed:
  cuda-drivers-520 dctrl-tools dkms libnvidia-cfg1-525 libnvidia-common-520 libnvidia-common-525
  libnvidia-compute-520 libnvidia-compute-525 libnvidia-decode-520 libnvidia-decode-525 libnvidia-encode-520
  libnvidia-encode-525 libnvidia-extra-525 libnvidia-fbc1-520 libnvidia-fbc1-525 libnvidia-gl-520
  libnvidia-gl-525 libvdpau1 libxnvctrl0 mesa-vdpau-drivers nvidia-compute-utils-520 nvidia-compute-utils-525
  nvidia-dkms-520 nvidia-dkms-525 nvidia-driver-520 nvidia-driver-525 nvidia-kernel-common-520
  nvidia-kernel-common-525 nvidia-kernel-source-520 nvidia-kernel-source-525 nvidia-modprobe nvidia-prime
  nvidia-settings nvidia-utils-520 nvidia-utils-525 screen-resolution-extra vdpau-driver-all
  xserver-xorg-video-nvidia-520 xserver-xorg-video-nvidia-525
0 upgraded, 39 newly installed, 3 to remove and 53 not upgraded.
Need to get 331 MB/332 MB of archives.
After this operation, 895 MB of additional disk space will be used.
.
.
.
DKMS: install completed.
Setting up libnvidia-encode-525:amd64 (525.147.05-0ubuntu0.20.04.1) ...
Setting up nvidia-dkms-520 (525.147.05-0ubuntu0.20.04.1) ...
Setting up libnvidia-encode-520:amd64 (525.147.05-0ubuntu0.20.04.1) ...
Setting up nvidia-driver-525 (525.147.05-0ubuntu0.20.04.1) ...
Setting up nvidia-driver-520 (525.147.05-0ubuntu0.20.04.1) ...
Setting up cuda-drivers-520 (520.61.05-1) ...
Processing triggers for man-db (2.9.1-1) ...
Processing triggers for desktop-file-utils (0.24-1ubuntu3) ...
Processing triggers for mime-support (3.64ubuntu1) ...
Processing triggers for gnome-menus (3.36.0-1ubuntu1) ...
Processing triggers for libc-bin (2.31-0ubuntu9.14) ...
Processing triggers for initramfs-tools (0.136ubuntu6.7) ...
update-initramfs: Generating /boot/initrd.img-5.4.0-169-generic
W: Possible missing firmware /lib/firmware/ast_dp501_fw.bin for module ast
```

The installation will request to provide a password for secure reboot. You have to go to the system locally, and select the following:
- Select Enroll MOK
- Press on Continue
- Select Yes
- Write the password that you provided during the driver installation
- Select Reboot

Next we run the following commands step-by-step to verify the succesful installation of the CUDA drivers. Finally we reboot the system to proceed with the next step of Installing Tensorflow.
```bash 
dkms status
nvidia-smi
nvcc --version
sudo shutdown -r now

```
Here is the output for each command.
```bash
user@dre-elbe-s14:~$ dkms status
nvidia, 525.147.05, 5.15.0-91-generic, x86_64: installed
```

```bash
user@dre-elbe-s14:~$ nvidia-smi
Tue Jan  9 11:09:33 2024
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.147.05   Driver Version: 525.147.05   CUDA Version: 12.0     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA A100-PCI...  Off  | 00000000:B6:00.0 Off |                    0 |
| N/A   31C    P0    36W / 250W |      0MiB / 40960MiB |     45%      Default |
|                               |                      |             Disabled |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
|  No running processes found                                                 |
+-----------------------------------------------------------------------------+
```
Note that the NVIDIA SMI command shows CUDA version **12.0** while we installed **11.8** version on the system. Bear in mind that the <samp> nvidia-smi </samp> output shows the maximum possible CUDA version supported by the system and not the actual installed version. Refer to the StackOverflow post [Different CUDA versions shown by nvcc and NVIDIA-smi](https://stackoverflow.com/a/53504578) to uderstand the reason behind this discrepancy .

```bash
user@dre-elbe-s14:~$ nvcc --version

Command 'nvcc' not found, but can be installed with:

sudo apt install nvidia-cuda-toolkit
```

## Tensorflow 2.14, NVIDIA TensorRT, and TF C-API Installation 

### First we need to install pyenv for installing python 3.9.10, and poetry to manage python dependencies
Install curl and git package if not present.
```bash
sudo apt update
sudo apt install curl
sudo apt install git

```
Download pyenv shell script and run it in bash as follows
```bash
user@dre-elbe-s14:~$ sudo curl https://pyenv.run | bash
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed
100   270  100   270    0     0    580      0 --:--:-- --:--:-- --:--:--   580
Cloning into '/home/user/.pyenv'...
remote: Enumerating objects: 1201, done.
remote: Counting objects: 100% (1201/1201), done.
remote: Compressing objects: 100% (678/678), done.
remote: Total 1201 (delta 702), reused 679 (delta 390), pack-reused 0
Receiving objects: 100% (1201/1201), 595.53 KiB | 6.33 MiB/s, done.
Resolving deltas: 100% (702/702), done.
Cloning into '/home/user/.pyenv/plugins/pyenv-doctor'...
remote: Enumerating objects: 11, done.
remote: Counting objects: 100% (11/11), done.
remote: Compressing objects: 100% (9/9), done.
remote: Total 11 (delta 1), reused 5 (delta 0), pack-reused 0
Unpacking objects: 100% (11/11), 38.70 KiB | 2.15 MiB/s, done.
Cloning into '/home/user/.pyenv/plugins/pyenv-update'...
remote: Enumerating objects: 10, done.
remote: Counting objects: 100% (10/10), done.
remote: Compressing objects: 100% (6/6), done.
remote: Total 10 (delta 1), reused 5 (delta 0), pack-reused 0
Unpacking objects: 100% (10/10), 2.90 KiB | 988.00 KiB/s, done.
Cloning into '/home/user/.pyenv/plugins/pyenv-virtualenv'...
remote: Enumerating objects: 63, done.
remote: Counting objects: 100% (63/63), done.
remote: Compressing objects: 100% (56/56), done.
remote: Total 63 (delta 11), reused 27 (delta 0), pack-reused 0
Unpacking objects: 100% (63/63), 40.23 KiB | 1.68 MiB/s, done.

WARNING: seems you still have not added 'pyenv' to the load path.

# Load pyenv automatically by appending
# the following to
# ~/.bash_profile if it exists, otherwise ~/.profile (for login shells)
# and ~/.bashrc (for interactive shells) :

export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"

# Restart your shell for the changes to take effect.

# Load pyenv-virtualenv automatically by adding
# the following to ~/.bashrc:

eval "$(pyenv virtualenv-init -)"
```

Append the following to your `~/.bashrc` file and then close and open a new terminal.

```
export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

Close the terminal and then open it again. Verify `pyenv` is installed successfully.

```bash
user@dre-elbe-s14:~$ pyenv --version
pyenv 2.3.35
```
Next we run the following commands to install the python 3.9.10 and set it as the global python

```bash
pyenv update
pyenv install 3.9.10
```
In case the build fails run the following
```bash
sudo apt update; sudo apt install build-essential libssl-dev zlib1g-dev \
libbz2-dev libreadline-dev libsqlite3-dev curl \
libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev

pyenv install 3.9.10

```
Set python 3.9.10 as the global default for the system.

```
user@dre-elbe-s14:~$ pyenv global 3.9.10
user@dre-elbe-s14:~$ which python
/home/user/.pyenv/shims/python
user@dre-elbe-s14:~$ python --version
Python 3.9.10
```

Install poetry on your local environment.

```bash
user@dre-elbe-s14:~$ curl -sSL https://install.python-poetry.org | python3 -
Retrieving Poetry metadata

# Welcome to Poetry!

This will download and install the latest version of Poetry,
a dependency and package manager for Python.

It will add the `poetry` command to Poetry's bin directory, located at:

/home/user/.local/bin

You can uninstall at any time by executing this script with the --uninstall option,
and these changes will be reverted.

Installing Poetry (1.7.1): Done

Poetry (1.7.1) is installed now. Great!

To get started you need Poetry's bin directory (/home/user/.local/bin) in your `PATH`
environment variable.

Add `export PATH="/home/user/.local/bin:$PATH"` to your shell configuration file.

Alternatively, you can call Poetry explicitly with `/home/user/.local/bin/poetry`.

You can test that everything is set up by executing:

`poetry --version`

```

Append the following to your `~/.bashrc` file.

```bash
export PATH="$HOME/.local/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring
```
Close and open a new terminal.
Verify that Poetry is intalled successfully
```
user@dre-elbe-s14:~$ poetry --version
Poetry (version 1.7.1)
```
Create a folder somewhere for **Tensorflow 2.14 virtual environment** we will call it tf214, you can name it howerver you like. 

Run the following commands step-by-step.
```bash
user@dre-elbe-s14:~$ mkdir tf214
user@dre-elbe-s14:~$ cd tf214/
```
Create a `pyproject.toml` file inside the `tf214` folder.
```bash
touch pyproject.toml
```
Add the following to the `pyproject.toml` file.
```toml
[tool.poetry]
name = "tf214"
version = "0.1.0"
description = ""
authors = ["Max Mustermann <max.mustermann@ni.com>"]
[tool.poetry.dependencies]
python = "3.9.10"
ipykernel = "^6.14.0"
tensorflow = {extras = ["and-cuda"], version = "2.14.0"}
[tool.poetry.dev-dependencies]
pytest = "^5.2"
[tool.black]
line-length = 100
[build-system]
requires = ["poetry-core>=1.0.0"]
```
Run the following commands to install the Tensorflow package and CUDA dependencies specified in `pyproject.toml` file.

```
user@dre-elbe-s14:~/tf214$ pyenv local 3.9.10
user@dre-elbe-s14:~/tf214$ pyenv local
3.9.10
user@dre-elbe-s14:~/tf214$ poetry config virtualenvs.in-project true
user@dre-elbe-s14:~/tf214$ poetry shell
Creating virtualenv tf214 in /home/user/tf214/.venv
Spawning shell within /home/user/tf214/.venv
. /home/user/tf214/.venv/bin/activate
user@dre-elbe-s14:~/tf214$ . /home/user/tf214/.venv/bin/activate
(tf214-py3.9) user@dre-elbe-s14:~/tf214$ poetry install --no-root
```

Start an `ipython` session and run the following to verify if Tensorflow can access the GPU.


```python
In [1]: import tensorflow as tf

In [2]: physical_devices = tf.config.list_physical_devices('GPU')

In [3]: print("Num GPUs:", len(physical_devices))
Num GPUs: 1
In [4]: print("TensorFlow version:", tf.__version__)
TensorFlow version: 2.14.0

```
If the `Num GPUs` is 1 or more then you have succesfully installed Tensorflow with TensorRT. You can now close the shell.

Start an `ipython` session and verify TensorRT version installed with Tensorflow.
```python
In [1]: import tensorflow.compiler as tf_cc

In [2]: linked_trt_ver=tf_cc.tf2tensorrt._pywrap_py_utils.get_linked_tensorrt_version()

In [3]: print(f"Linked TRT ver: {linked_trt_ver}")
Linked TRT ver: (8, 4, 3)
```

### Install Tensorflow C API

Append the following to your `~/.bashrc` file. **Make sure to adapt the paths corresponding to the virtual environment location**. In this example we have installed the virtual environment `.venv` inside `/home/user/tf214/` which is the same as `$HOME/tf214/` directory.
```bash
alias sudo='sudo PATH="$PATH" HOME="$HOME" LD_LIBRARY_PATH="$LD_LIBRARY_PATH"'
# CUDA and CUDNN for TF 2.14
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cuda_runtime/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cublas/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cufft/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/curand/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cusolver/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cusparse/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cudnn/lib/
# For libnvinfer required for tensorrt
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/tensorrt/
# For dealing with ptx errors tensorflow
export PATH=$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cuda_nvcc/bin/:$PATH
```

Close and open a new terminal.

Install Tensorflow C-API, by running the following in terminal step-by-step

```bash
FILENAME=libtensorflow-gpu-linux-x86_64-2.14.0.tar.gz
wget -q --no-check-certificate https://storage.googleapis.com/tensorflow/libtensorflow/${FILENAME}
sudo tar -C /usr/local -xzf ${FILENAME}
sudo ldconfig /usr/local/lib
```

Create an example C program `hello_tf.c` to verify TF C-API is successfully installed.
```C
#include <stdio.h>
#include <tensorflow/c/c_api.h>

int main() {
 printf("Hello from TensorFlow C library version %s\n", TF_Version());
 return 0;
}

```
Compile the program and run it.



```bash
(tf214-py3.9) user@dre-elbe-s14:~/tf214$ gcc hello_tf.c -ltensorflow -lm -o hello_tf.o
(tf214-py3.9) user@dre-elbe-s14:~/tf214$ ./hello_tf.o
2024-01-09 13:01:16.266779: I tensorflow/core/util/port.cc:111] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
Hello from TensorFlow C library version 2.14.0
```

You have now successfully installed all the requirements to use the Tensorflow model on GPU with TensorRT and C-API, see section [Install Tensorflow C-API](#install-tensorflow-c-api).

**Troubleshooting:** In case the `.bashrc` paths were not correctly added you will get the following warning and GPU will not be used.

```bash
2024-01-10 18:27:47.244754: I tensorflow/tsl/cuda/cudart_stub.cc:28] Could not find cuda drivers on your machine, GPU will not be used.
Hello from TensorFlow C library version 2.14.0
```
## OS Performance Optimization and Low Latency Kernel Optimization
For the perfomrance optimization and power managment, use the getting started guide power point as a reference. It is expected that it has been done before the Nvidia installation. The following commands has been provided here as a reference. 

## Installing the Low-Latency Kernel
Installation of additional kernel:  5.15.0-107-lowlatency

Note: Use the recent version of Kernel: 5.15.0-107-lowlatency instead of the version given on the commands ouput printed below when this document has been created (linux-image-5.4.0-65-lowlatency).

```bash
sudo apt-get install linux-image-5.15.0-107-lowlatency
```
Verify that the kernel image is installed
```bash

user@dre-elbe-s14:~$ grep -A1400 submenu /boot/grub/grub.cfg | grep menuentry
submenu 'Advanced options for Ubuntu' $menuentry_id_option 'gnulinux-advanced-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-91-generic' --class ubuntu --class gnu-linux --class gnu --class os $menuentr_id_option 'gnulinux-5.15.0-91-generic-advanced-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-91-generic (recovery mode)' --class ubuntu --class gnu-linux --class gnu --class os $menuentry_id_option 'gnulinux-5.15.0-91-generic-recovery-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-69-lowlatency' --class ubuntu --class gnu-linux --class gnu --class os $menuentry_id_option 'gnulinux-5.15.0-69-lowlatency-advanced-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-69-lowlatency (recovery mode)' --class ubuntu --class gnu-linux --class gnu --class os $menuentry_id_option 'gnulinux-5.15.0-69-lowlatency-recovery-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-56-lowlatency' --class ubuntu --class gnu-linux --class gnu --class os $menuentry_id_option 'gnulinux-5.15.0-56-lowlatency-advanced-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-56-lowlatency (recovery mode)' --class ubuntu --class gnu-linux --class gnu --class os $menuentry_id_option 'gnulinux-5.15.0-56-lowlatency-recovery-e557c644-48e9-4e1f-b282-78eb33eb70af' {
        menuentry 'Ubuntu, with Linux 5.15.0-46-generic' --class ubuntu --class gnu-linux --class gnu --class os $menuentr_id_option 'gnulinux-5.15.0-46-generic-advanced-e557c644-48e9-4e1f-b282-78eb33eb70af' {
ss os $menuentry_id_option 'gnulinux-5.15.0-46-generic-recovery-e557c644-48e9-4e1f-b282-78eb33eb70af' {

# Edit GRUB configuration file:
# Open with admin rights: 
```

Change `GRUB_DEFAULT=0` to `GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux 5.4.0-65-lowlatency"` (the latter should match the ID that could be seen in grub.cfg)
```bash
sudo nano /etc/default/grub 
sudo update-grub
sudo reboot
```
Here is an example value in `grub.cfg` file after installing the low-latency kernel and updated `GRUB_DEFAULT`

```bash
user@dre-elbe-s14:~$ cat /etc/default/grub
# If you change this file, run 'update-grub' afterwards to update
# /boot/grub/grub.cfg.
# For full documentation of the options in this file, see:
#   info -f grub -n 'Simple configuration'

GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux 5.15.0-69-lowlatency"
GRUB_TIMEOUT_STYLE=hidden
GRUB_TIMEOUT=0
GRUB_DISTRIBUTOR=`lsb_release -i -s 2> /dev/null || echo Debian`
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"
GRUB_CMDLINE_LINUX=""

# Uncomment to enable BadRAM filtering, modify to suit your needs
# This works with Linux (no patch required) and with any kernel that obtains
# the memory map information from GRUB (GNU Mach, kernel of FreeBSD ...)
#GRUB_BADRAM="0x01234567,0xfefefefe,0x89abcdef,0xefefefef"

# Uncomment to disable graphical terminal (grub-pc only)
#GRUB_TERMINAL=console

# The resolution used on graphical terminal
# note that you can use only modes which your graphic card supports via VBE
# you can see them in real GRUB with the command `vbeinfo'
#GRUB_GFXMODE=640x480

# Uncomment if you don't want GRUB to pass "root=UUID=xxx" parameter to Linux
#GRUB_DISABLE_LINUX_UUID=true

# Uncomment to disable generation of recovery mode menu entries
#GRUB_DISABLE_RECOVERY="true"

# Uncomment to get a beep at grub start
#GRUB_INIT_TUNE="480 440 1"
```
Check whether correct kernel version has been selected: 
```bash
user@dre-elbe-s14:~$ uname -r
5.15.0-69-lowlatency
``` 
After installing the kernel add the following to `/etc/initramfs-tools/modules` file.

```bash
nvidia
nvidia-modeset
nvidia-drm
```

Reboot the machine.

Run the following 
```
sudo apt -y install linux-headers-$(uname -r)
```

Run `nvidia-smi` command to verify A100 GPU driver is still working.

## Update Power management Settings

For OAI to run smoothly You must disable p-state and c-state in Linux
```bash
cd /
sudo nano /etc/default/grub
```
Replace Line `GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"` with `GRUB_CMDLINE_LINUX_DEFAULT="quiet splash intel_pstate=disable processor.max_cstate=1 intel_idle.max_cstate=0 idle=poll iommu=pt intel_iommu=on hugepages=2048"`

The updated `/etc/default/grub` file will look like this.
```bash
user@dre-elbe-s14:~$ cat /etc/default/grub
# If you change this file, run 'update-grub' afterwards to update
# /boot/grub/grub.cfg.
# For full documentation of the options in this file, see:
#   info -f grub -n 'Simple configuration'

GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux 5.15.0-69-lowlatency"
GRUB_TIMEOUT_STYLE=hidden
GRUB_TIMEOUT=0
GRUB_DISTRIBUTOR=`lsb_release -i -s 2> /dev/null || echo Debian`
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash intel_pstate=disable processor.max_cstate=1 intel_idle.max_cstate=0 idle=poll iommu=pt intel_iommu=on hugepages=2048"
GRUB_CMDLINE_LINUX=""

# Uncomment to enable BadRAM filtering, modify to suit your needs
# This works with Linux (no patch required) and with any kernel that obtains
# the memory map information from GRUB (GNU Mach, kernel of FreeBSD ...)
#GRUB_BADRAM="0x01234567,0xfefefefe,0x89abcdef,0xefefefef"

# Uncomment to disable graphical terminal (grub-pc only)
#GRUB_TERMINAL=console

# The resolution used on graphical terminal
# note that you can use only modes which your graphic card supports via VBE
# you can see them in real GRUB with the command `vbeinfo'
#GRUB_GFXMODE=640x480

# Uncomment if you don't want GRUB to pass "root=UUID=xxx" parameter to Linux
#GRUB_DISABLE_LINUX_UUID=true

# Uncomment to disable generation of recovery mode menu entries
#GRUB_DISABLE_RECOVERY="true"

# Uncomment to get a beep at grub start
#GRUB_INIT_TUNE="480 440 1"
```
Update GRUB and reboot the system

```bash
user@dre-elbe-s14:~$ sudo update-grub
Sourcing file `/etc/default/grub'
Sourcing file `/etc/default/grub.d/init-select.cfg'
Generating grub configuration file ...
Found linux image: /boot/vmlinuz-5.15.0-91-generic
Found initrd image: /boot/initrd.img-5.15.0-91-generic
Found linux image: /boot/vmlinuz-5.15.0-69-lowlatency
Found initrd image: /boot/initrd.img-5.15.0-69-lowlatency
Found linux image: /boot/vmlinuz-5.15.0-56-lowlatency
Found initrd image: /boot/initrd.img-5.15.0-56-lowlatency
Found linux image: /boot/vmlinuz-5.15.0-46-generic
Found initrd image: /boot/initrd.img-5.15.0-46-generic
Adding boot menu entry for UEFI Firmware Settings
done
user@dre-elbe-s14:~$ sudo reboot
```


Next we append `blacklist intel_powerclamp` to the end of `/etc/modprobe.d/blacklist.conf` file. We create the file if it does not exist.

```bash
sudo nano /etc/modprobe.d/blacklist.conf
```

Here is the updated `/etc/modprobe.d/blacklist.conf` file
```bash
user@dre-elbe-s14:~$ cat /etc/modprobe.d/blacklist.conf
# This file lists those modules which we don't want to be loaded by
# alias expansion, usually so some other driver will be loaded for the
# device instead.

# evbug is a debug tool that should be loaded explicitly
blacklist evbug

# these drivers are very simple, the HID drivers are usually preferred
blacklist usbmouse
blacklist usbkbd

# replaced by e100
blacklist eepro100

# replaced by tulip
blacklist de4x5

# causes no end of confusion by creating unexpected network interfaces
blacklist eth1394

# snd_intel8x0m can interfere with snd_intel8x0, doesn't seem to support much
# hardware on its own (Ubuntu bug #2011, #6810)
blacklist snd_intel8x0m

# Conflicts with dvb driver (which is better for handling this device)
blacklist snd_aw2

# replaced by p54pci
blacklist prism54

# replaced by b43 and ssb.
blacklist bcm43xx

# most apps now use garmin usb driver directly (Ubuntu: #114565)
blacklist garmin_gps

# replaced by asus-laptop (Ubuntu: #184721)
blacklist asus_acpi

# low-quality, just noise when being used for sound playback, causes
# hangs at desktop session start (Ubuntu: #246969)
blacklist snd_pcsp

# ugly and loud noise, getting on everyone's nerves; this should be done by a
# nice pulseaudio bing (Ubuntu: #77010)
blacklist pcspkr

# EDAC driver for amd76x clashes with the agp driver preventing the aperture
# from being initialised (Ubuntu: #297750). Blacklist so that the driver
# continues to build and is installable for the few cases where its
# really needed.
blacklist amd76x_edac

# Blacklist Intel Powerclamp
blacklist intel_powerclamp
```

## Disable CPU Frequency Scaling
Install `cpufrequtils`
```bash
sudo apt-get -y install cpufrequtils
```
Edit the `/etc/default/cpufrequtils` file and append `GOVERNOR="performance"` 

```bash
sudo nano /etc/default/cpufrequtils
```

Now you need to disable the on-demand daemon, otherwise after you reboot the settings will be overwritten. Run the command

```bash
sudo systemctl disable ondemand 
```

Run the following after every time system is restarted `sudo /etc/init.d/cpufrequtils restart`.

Check the applied settingsby running `cpufreq-info`

```bash
user@dre-elbe-s14:~$ sudo /etc/init.d/cpufrequtils restart
Restarting cpufrequtils (via systemctl): cpufrequtils.service.
user@dre-elbe-s14:~$ cpufreq-info
cpufrequtils 008: cpufreq-info (C) Dominik Brodowski 2004-2009
Report errors and bugs to cpufreq@vger.kernel.org, please.
analyzing CPU 0:
  driver: intel_pstate
  CPUs which run at the same hardware frequency: 0
  CPUs which need to have their frequency coordinated by software: 0
  maximum transition latency: 4294.55 ms.
  hardware limits: 1000 MHz - 4.00 GHz
  available cpufreq governors: performance, powersave
  current policy: frequency should be within 1000 MHz and 4.00 GHz.
                  The governor "performance" may decide which speed to use
                  within this range.
  current CPU frequency is 1.39 GHz.
analyzing CPU 1:
  driver: intel_pstate
  CPUs which run at the same hardware frequency: 1
  CPUs which need to have their frequency coordinated by software: 1
  maximum transition latency: 4294.55 ms.
  hardware limits: 1000 MHz - 4.00 GHz
  available cpufreq governors: performance, powersave
  current policy: frequency should be within 1000 MHz and 4.00 GHz.
                  The governor "performance" may decide which speed to use
                  within this range.
  current CPU frequency is 1.00 GHz.
analyzing CPU 2:
  driver: intel_pstate
  CPUs which run at the same hardware frequency: 2
  CPUs which need to have their frequency coordinated by software: 2
  maximum transition latency: 4294.55 ms.
  hardware limits: 1000 MHz - 4.00 GHz
  available cpufreq governors: performance, powersave
  current policy: frequency should be within 1000 MHz and 4.00 GHz.
                  The governor "performance" may decide which speed to use
                  within this range.
  current CPU frequency is 1.00 GHz.

  .
  .
  .

  analyzing CPU 51:
  driver: intel_pstate
  CPUs which run at the same hardware frequency: 51
  CPUs which need to have their frequency coordinated by software: 51
  maximum transition latency: 4294.55 ms.
  hardware limits: 1000 MHz - 4.00 GHz
  available cpufreq governors: performance, powersave
  current policy: frequency should be within 1000 MHz and 4.00 GHz.
                  The governor "performance" may decide which speed to use
                  within this range.
  current CPU frequency is 1.73 GHz.
```
We can see that each core has `The governor "performance" may decide which speed to use
                  within this range.`

## Check power management
```bash
watch grep \"cpu MHz\" /proc/cpuinfo
# OR
cat /proc/cpuinfo | grep "MHz" 
```
Check P-State and C-State
Before configuration is applied.
```bash
user@dre-elbe-s14:~$ cat /proc/cmdline
BOOT_IMAGE=/boot/vmlinuz-5.15.0-69-lowlatency root=UUID=e557c644-48e9-4e1f-b282-78eb33eb70af ro quiet splash vt.handoff=7
```
After configuration is applied
```bash
user@dre-elbe-s14:~$ cat /proc/cmdline
BOOT_IMAGE=/boot/vmlinuz-5.15.0-69-lowlatency root=UUID=e557c644-48e9-4e1f-b282-78eb33eb70af ro quiet splash intel_pstate=disable processor.max_cstate=1 intel_idle.max_cstate=0 idle=poll iommu=pt intel_iommu=on hugepages=2048 vt.handoff=7
```

## Update BIOS Configuration Settings

On the Gigabyte server with BIOS firmware version `12.61.17` here is the items that need to be adapted. Use `Del` key to enter setup

Set `Chipset > Processor Configuration > Hyper Threading [ALL]` to `[DISABLE]`

Set `Chipset > Advanced Power Management Configuration > CPU P State Control > SpeedStep (PStates)` to `[Enable]`

Set `Chipset > Advanced Power Management Configuration > CPU P State Control > Turbo Mode` to `[Enable]`

Set `Chipset > Advanced Power Management Configuration > CPU C State Control > Autonomous Core C-State` to `[Disable]`

Set `Chipset > Advanced Power Management Configuration > CPU C State Control > CPU C6 Report` to `[Disable]`

Set `Chipset > Advanced Power Management Configuration > CPU C State Control > Enhance Halt State (C1E)` to `[Disable]`


Set `Chipset > Advanced Power Management Configuration > Energy Perf BIAS > ENERGY_PERF_BIAS_CFG_mode` to `[Performance]`


Set `Chipset > Power Policy > Power Policy Quick Settings` to `[Best Performance]`

Set `Chipset > Power Policy > Speed Step (Pstates)` to `[Enabled]`

Set `Chipset > Power Policy > Turbo Mode` to `[Enabled]`

Set `Chipset > Power Policy > CPU C6 Report` to `[Disabled]`

Set `Chipset > Power Policy > Enhanced Halt State (C1E)` to `[Disabled]`

Set `Chipset > Power Policy > Package C State` to `[C0/C1 state]`

Set `Chipset > Power Policy > Hyper-Threading [All]` to `[Disabled]`

Set `Chipset > Power Policy > Link Frequency Select` to `[Auto]`


Press `F10` and Select `Yes` to Save and Exit.



## Install UHD Driver
At the time of this documentation, the latest version `4.6` of UHD driver was available [USRP Hardware Driver and USRP Manual  Version: 4.6.0.0-7-gece7c4811](https://files.ettus.com/manual/page_install.html)  

Installation process is based on binaries provided by ETTUS research.

Run the following commands
```
sudo add-apt-repository ppa:ettusresearch/uhd
sudo apt-get update
sudo apt-get install libuhd-dev uhd-host
```

Sometimes the PPA is not updated and it will still show an older version. Make sure to run `sudo apt-get update` again and verify that the latest version is shown during the last step `sudo apt-get install libuhd-dev uhd-host`

Here is the output of each command, note that we should see `libuhd4.6.0` during the execution of last command.

```bash
user@dre-elbe-s14:~$ sudo add-apt-repository ppa:ettusresearch/uhd

 More info: https://launchpad.net/~ettusresearch/+archive/ubuntu/uhd
Press [ENTER] to continue or Ctrl-c to cancel adding it.

Get:1 file:/var/cuda-repo-ubuntu2004-11-8-local  InRelease [1.575 B]
Get:1 file:/var/cuda-repo-ubuntu2004-11-8-local  InRelease [1.575 B]
Hit:2 http://de.archive.ubuntu.com/ubuntu focal InRelease
Hit:3 http://de.archive.ubuntu.com/ubuntu focal-updates InRelease
Hit:4 http://de.archive.ubuntu.com/ubuntu focal-backports InRelease
Hit:5 http://ppa.launchpad.net/ettusresearch/uhd/ubuntu focal InRelease
Hit:6 http://security.ubuntu.com/ubuntu focal-security InRelease
Reading package lists... Done
user@dre-elbe-s14:~$ sudo apt-get update
Get:1 file:/var/cuda-repo-ubuntu2004-11-8-local  InRelease [1.575 B]
Get:1 file:/var/cuda-repo-ubuntu2004-11-8-local  InRelease [1.575 B]
Hit:2 http://de.archive.ubuntu.com/ubuntu focal InRelease
Hit:3 http://de.archive.ubuntu.com/ubuntu focal-updates InRelease
Hit:4 http://ppa.launchpad.net/ettusresearch/uhd/ubuntu focal InRelease
Hit:5 http://security.ubuntu.com/ubuntu focal-security InRelease
Hit:6 http://de.archive.ubuntu.com/ubuntu focal-backports InRelease
Reading package lists... Done
user@dre-elbe-s14:~$ sudo apt-get install libuhd-dev uhd-host
Reading package lists... Done
Building dependency tree
Reading state information... Done
The following packages were automatically installed and are no longer required:
  fprintd libfprint-2-2 libpam-fprintd linux-headers-5.15.0-46-generic linux-hwe-5.15-headers-5.15.0-46
  linux-image-5.15.0-46-generic linux-modules-5.15.0-46-generic linux-modules-extra-5.15.0-46-generic
Use 'sudo apt autoremove' to remove them.
The following additional packages will be installed:
  gnuradio gnuradio-dev libgnuradio-uhd3.8.1 libuhd3.15.0 libuhd4.6.0 python-is-python2 python3-ruamel.yaml
  python3-setuptools
Suggested packages:
  gr-fosphor gr-osmosdr cmake qtbase5-dev libqwt-qt5-dev swig uhd-doc python-setuptools-doc
Recommended packages:
  python3-qwt-qt5
The following NEW packages will be installed:
  gnuradio gnuradio-dev libgnuradio-uhd3.8.1 libuhd-dev libuhd3.15.0 libuhd4.6.0 python-is-python2
  python3-ruamel.yaml python3-setuptools uhd-host
0 upgraded, 10 newly installed, 0 to remove and 82 not upgraded.
Need to get 12,2 MB/133 MB of archives.
After this operation, 475 MB of additional disk space will be used.
Do you want to continue? [Y/n] y
Get:1 http://de.archive.ubuntu.com/ubuntu focal/universe amd64 python-is-python2 all 2.7.17-4 [2.496 B]
Get:2 http://de.archive.ubuntu.com/ubuntu focal/universe amd64 python3-ruamel.yaml amd64 0.15.89-3build1 [228 kB]
Get:3 http://de.archive.ubuntu.com/ubuntu focal-updates/main amd64 python3-setuptools all 45.2.0-1ubuntu0.1 [330 kB]
Get:4 http://ppa.launchpad.net/ettusresearch/uhd/ubuntu focal/main amd64 libuhd3.15.0 amd64 3.15.0.0-1-1ubuntu1~focal1 [3.061 kB]
Get:5 http://ppa.launchpad.net/ettusresearch/uhd/ubuntu focal/main amd64 libuhd4.6.0 amd64 4.6.0.0-0ubuntu1~focal1 [3.603 kB]
Get:6 http://ppa.launchpad.net/ettusresearch/uhd/ubuntu focal/main amd64 libuhd-dev amd64 4.6.0.0-0ubuntu1~focal1 [208 kB]
Get:7 http://ppa.launchpad.net/ettusresearch/uhd/ubuntu focal/main amd64 uhd-host amd64 4.6.0.0-0ubuntu1~focal1 [4.757 kB]
Fetched 12,2 MB in 8s (1.484 kB/s)
Selecting previously unselected package python-is-python2.
(Reading database ... 260142 files and directories currently installed.)
Preparing to unpack .../0-python-is-python2_2.7.17-4_all.deb ...
Unpacking python-is-python2 (2.7.17-4) ...
Selecting previously unselected package libuhd3.15.0:amd64.
Preparing to unpack .../1-libuhd3.15.0_3.15.0.0-1-1ubuntu1~focal1_amd64.deb ...
Unpacking libuhd3.15.0:amd64 (3.15.0.0-1-1ubuntu1~focal1) ...
Selecting previously unselected package libgnuradio-uhd3.8.1:amd64.
Preparing to unpack .../2-libgnuradio-uhd3.8.1_3.8.1.0~rc1-2build2_amd64.deb ...
Unpacking libgnuradio-uhd3.8.1:amd64 (3.8.1.0~rc1-2build2) ...
Selecting previously unselected package gnuradio.
Preparing to unpack .../3-gnuradio_3.8.1.0~rc1-2build2_amd64.deb ...
Unpacking gnuradio (3.8.1.0~rc1-2build2) ...
Selecting previously unselected package gnuradio-dev:amd64.
Preparing to unpack .../4-gnuradio-dev_3.8.1.0~rc1-2build2_amd64.deb ...
Unpacking gnuradio-dev:amd64 (3.8.1.0~rc1-2build2) ...
Selecting previously unselected package libuhd4.6.0:amd64.
Preparing to unpack .../5-libuhd4.6.0_4.6.0.0-0ubuntu1~focal1_amd64.deb ...
Unpacking libuhd4.6.0:amd64 (4.6.0.0-0ubuntu1~focal1) ...
Selecting previously unselected package libuhd-dev.
Preparing to unpack .../6-libuhd-dev_4.6.0.0-0ubuntu1~focal1_amd64.deb ...
Unpacking libuhd-dev (4.6.0.0-0ubuntu1~focal1) ...
Selecting previously unselected package python3-ruamel.yaml.
Preparing to unpack .../7-python3-ruamel.yaml_0.15.89-3build1_amd64.deb ...
Unpacking python3-ruamel.yaml (0.15.89-3build1) ...
Selecting previously unselected package python3-setuptools.
Preparing to unpack .../8-python3-setuptools_45.2.0-1ubuntu0.1_all.deb ...
Unpacking python3-setuptools (45.2.0-1ubuntu0.1) ...
Selecting previously unselected package uhd-host.
Preparing to unpack .../9-uhd-host_4.6.0.0-0ubuntu1~focal1_amd64.deb ...
Unpacking uhd-host (4.6.0.0-0ubuntu1~focal1) ...
Setting up python3-setuptools (45.2.0-1ubuntu0.1) ...
Setting up python3-ruamel.yaml (0.15.89-3build1) ...
Setting up libuhd4.6.0:amd64 (4.6.0.0-0ubuntu1~focal1) ...
Setting up libuhd-dev (4.6.0.0-0ubuntu1~focal1) ...
Setting up uhd-host (4.6.0.0-0ubuntu1~focal1) ...
net.core.rmem_max = 50000000
net.core.wmem_max = 1048576
Setting up python-is-python2 (2.7.17-4) ...
Setting up libuhd3.15.0:amd64 (3.15.0.0-1-1ubuntu1~focal1) ...
Setting up libgnuradio-uhd3.8.1:amd64 (3.8.1.0~rc1-2build2) ...
Setting up gnuradio (3.8.1.0~rc1-2build2) ...
Setting up gnuradio-dev:amd64 (3.8.1.0~rc1-2build2) ...
Processing triggers for shared-mime-info (1.15-1) ...
Processing triggers for desktop-file-utils (0.24-1ubuntu3) ...
Processing triggers for mime-support (3.64ubuntu1) ...
Processing triggers for hicolor-icon-theme (0.17-2) ...
Processing triggers for gnome-menus (3.36.0-1ubuntu1) ...
Processing triggers for libc-bin (2.31-0ubuntu9.14) ...
Processing triggers for man-db (2.9.1-1) ...
```

Once the driver is installed we can run the `uhd_find_devices` command

```bash
user@dre-elbe-s14:~$ uhd_find_devices
[INFO] [UHD] linux; GNU C++ version 9.4.0; Boost_107100; UHD_4.6.0.0-0ubuntu1~focal1
```
Here we can see the current version `UHD_4.6.0.0-0ubuntu1~focal1` has been installed. 

# Reference

Here is the complete `~/.bashrc` file used in this setup.

```bash
# ~/.bashrc: executed by bash(1) for non-login shells.
# see /usr/share/doc/bash/examples/startup-files (in the package bash-doc)
# for examples

# If not running interactively, don't do anything
case $- in
    *i*) ;;
      *) return;;
esac

# don't put duplicate lines or lines starting with space in the history.
# See bash(1) for more options
HISTCONTROL=ignoreboth

# append to the history file, don't overwrite it
shopt -s histappend

# for setting history length see HISTSIZE and HISTFILESIZE in bash(1)
HISTSIZE=1000
HISTFILESIZE=2000

# check the window size after each command and, if necessary,
# update the values of LINES and COLUMNS.
shopt -s checkwinsize

# If set, the pattern "**" used in a pathname expansion context will
# match all files and zero or more directories and subdirectories.
#shopt -s globstar

# make less more friendly for non-text input files, see lesspipe(1)
[ -x /usr/bin/lesspipe ] && eval "$(SHELL=/bin/sh lesspipe)"

# set variable identifying the chroot you work in (used in the prompt below)
if [ -z "${debian_chroot:-}" ] && [ -r /etc/debian_chroot ]; then
    debian_chroot=$(cat /etc/debian_chroot)
fi

# set a fancy prompt (non-color, unless we know we "want" color)
case "$TERM" in
    xterm-color|*-256color) color_prompt=yes;;
esac

# uncomment for a colored prompt, if the terminal has the capability; turned
# off by default to not distract the user: the focus in a terminal window
# should be on the output of commands, not on the prompt
#force_color_prompt=yes

if [ -n "$force_color_prompt" ]; then
    if [ -x /usr/bin/tput ] && tput setaf 1 >&/dev/null; then
        # We have color support; assume it's compliant with Ecma-48
        # (ISO/IEC-6429). (Lack of such support is extremely rare, and such
        # a case would tend to support setf rather than setaf.)
        color_prompt=yes
    else
        color_prompt=
    fi
fi

if [ "$color_prompt" = yes ]; then
    PS1='${debian_chroot:+($debian_chroot)}\[\033[01;32m\]\u@\h\[\033[00m\]:\[\033[01;34m\]\w\[\033[00m\]\$ '
else
    PS1='${debian_chroot:+($debian_chroot)}\u@\h:\w\$ '
fi
unset color_prompt force_color_prompt

# If this is an xterm set the title to user@host:dir
case "$TERM" in
xterm*|rxvt*)
    PS1="\[\e]0;${debian_chroot:+($debian_chroot)}\u@\h: \w\a\]$PS1"
    ;;
*)
    ;;
esac

# enable color support of ls and also add handy aliases
if [ -x /usr/bin/dircolors ]; then
    test -r ~/.dircolors && eval "$(dircolors -b ~/.dircolors)" || eval "$(dircolors -b)"
    alias ls='ls --color=auto'
    #alias dir='dir --color=auto'
    #alias vdir='vdir --color=auto'

    alias grep='grep --color=auto'
    alias fgrep='fgrep --color=auto'
    alias egrep='egrep --color=auto'
fi

# colored GCC warnings and errors
#export GCC_COLORS='error=01;31:warning=01;35:note=01;36:caret=01;32:locus=01:quote=01'

# some more ls aliases
alias ll='ls -alF'
alias la='ls -A'
alias l='ls -CF'

# Add an "alert" alias for long running commands.  Use like so:
#   sleep 10; alert
alias alert='notify-send --urgency=low -i "$([ $? = 0 ] && echo terminal || echo error)" "$(history|tail -n1|sed -e '\''s/^\s*[0-9]\+\s*//;s/[;&|]\s*alert$//'\'')"'

# Alias definitions.
# You may want to put all your additions into a separate file like
# ~/.bash_aliases, instead of adding them here directly.
# See /usr/share/doc/bash-doc/examples in the bash-doc package.

if [ -f ~/.bash_aliases ]; then
    . ~/.bash_aliases
fi

# enable programmable completion features (you don't need to enable
# this, if it's already enabled in /etc/bash.bashrc and /etc/profile
# sources /etc/bash.bashrc).
if ! shopt -oq posix; then
  if [ -f /usr/share/bash-completion/bash_completion ]; then
    . /usr/share/bash-completion/bash_completion
  elif [ -f /etc/bash_completion ]; then
    . /etc/bash_completion
  fi
fi

export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"

export PATH="$HOME/.local/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring

alias sudo='sudo PATH="$PATH" HOME="$HOME" LD_LIBRARY_PATH="$LD_LIBRARY_PATH"'
# CUDA and CUDNN for TF 2.14
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cuda_runtime/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cublas/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cufft/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/curand/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cusolver/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cusparse/lib/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cudnn/lib/
# For libnvinfer required for tensorrt
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/tf214/.venv/lib/python3.9/site-packages/tensorrt/
# For dealing with ptx errors tensorflow
export PATH=$HOME/tf214/.venv/lib/python3.9/site-packages/nvidia/cuda_nvcc/bin/:$PATH


```

### Extra (Installing CUDA directly on the system)
If we would like to install system-wide CUDA we can do so by following
```bash
user@dre-elbe-s14:~$ sudo apt-get install cuda
[sudo] password for user: 
Reading package lists... Done
Building dependency tree       
Reading state information... Done
The following package was automatically installed and is no longer required:
  gir1.2-goa-1.0
Use 'sudo apt autoremove' to remove it.
The following additional packages will be installed:
  ca-certificates-java cuda-11-8 cuda-cccl-11-8 cuda-command-line-tools-11-8
  cuda-compiler-11-8 cuda-cudart-11-8 cuda-cudart-dev-11-8 cuda-cuobjdump-11-8
  cuda-cupti-11-8 cuda-cupti-dev-11-8 cuda-cuxxfilt-11-8 cuda-demo-suite-11-8
  cuda-documentation-11-8 cuda-driver-dev-11-8 cuda-drivers cuda-gdb-11-8
  cuda-libraries-11-8 cuda-libraries-dev-11-8 cuda-memcheck-11-8
  cuda-nsight-11-8 cuda-nsight-compute-11-8 cuda-nsight-systems-11-8
  cuda-nvcc-11-8 cuda-nvdisasm-11-8 cuda-nvml-dev-11-8 cuda-nvprof-11-8
  cuda-nvprune-11-8 cuda-nvrtc-11-8 cuda-nvrtc-dev-11-8 cuda-nvtx-11-8
  cuda-nvvp-11-8 cuda-profiler-api-11-8 cuda-runtime-11-8 cuda-sanitizer-11-8
  cuda-toolkit-11-8 cuda-toolkit-11-8-config-common
  cuda-toolkit-11-config-common cuda-toolkit-config-common cuda-tools-11-8
  cuda-visual-tools-11-8 default-jre default-jre-headless fonts-dejavu-extra
  gds-tools-11-8 java-common libatk-wrapper-java libatk-wrapper-java-jni
  libcublas-11-8 libcublas-dev-11-8 libcufft-11-8 libcufft-dev-11-8
  libcufile-11-8 libcufile-dev-11-8 libcurand-11-8 libcurand-dev-11-8
  libcusolver-11-8 libcusolver-dev-11-8 libcusparse-11-8 libcusparse-dev-11-8
  libnpp-11-8 libnpp-dev-11-8 libnvjpeg-11-8 libnvjpeg-dev-11-8 libtinfo5
  nsight-compute-2022.3.0 nsight-systems-2022.4.2 openjdk-11-jre
  openjdk-11-jre-headless
Suggested packages:
  fonts-ipafont-gothic fonts-ipafont-mincho fonts-wqy-microhei
  | fonts-wqy-zenhei
The following NEW packages will be installed:
  ca-certificates-java cuda cuda-11-8 cuda-cccl-11-8
  cuda-command-line-tools-11-8 cuda-compiler-11-8 cuda-cudart-11-8
  cuda-cudart-dev-11-8 cuda-cuobjdump-11-8 cuda-cupti-11-8 cuda-cupti-dev-11-8
  cuda-cuxxfilt-11-8 cuda-demo-suite-11-8 cuda-documentation-11-8
  cuda-driver-dev-11-8 cuda-drivers cuda-gdb-11-8 cuda-libraries-11-8
  cuda-libraries-dev-11-8 cuda-memcheck-11-8 cuda-nsight-11-8
  cuda-nsight-compute-11-8 cuda-nsight-systems-11-8 cuda-nvcc-11-8
  cuda-nvdisasm-11-8 cuda-nvml-dev-11-8 cuda-nvprof-11-8 cuda-nvprune-11-8
  cuda-nvrtc-11-8 cuda-nvrtc-dev-11-8 cuda-nvtx-11-8 cuda-nvvp-11-8
  cuda-profiler-api-11-8 cuda-runtime-11-8 cuda-sanitizer-11-8
  cuda-toolkit-11-8 cuda-toolkit-11-8-config-common
  cuda-toolkit-11-config-common cuda-toolkit-config-common cuda-tools-11-8
  cuda-visual-tools-11-8 default-jre default-jre-headless fonts-dejavu-extra
  gds-tools-11-8 java-common libatk-wrapper-java libatk-wrapper-java-jni
  libcublas-11-8 libcublas-dev-11-8 libcufft-11-8 libcufft-dev-11-8
  libcufile-11-8 libcufile-dev-11-8 libcurand-11-8 libcurand-dev-11-8
  libcusolver-11-8 libcusolver-dev-11-8 libcusparse-11-8 libcusparse-dev-11-8
  libnpp-11-8 libnpp-dev-11-8 libnvjpeg-11-8 libnvjpeg-dev-11-8 libtinfo5
  nsight-compute-2022.3.0 nsight-systems-2022.4.2 openjdk-11-jre
  openjdk-11-jre-headless
0 upgraded, 69 newly installed, 0 to remove and 87 not upgraded.
Need to get 40,6 MB/2.753 MB of archives.
After this operation, 6.846 MB of additional disk space will be used.
Do you want to continue? [Y/n] 

```
Once the installation is complete you should see the following folders `cuda`, `cuda-11` and `cuda-11.8` in `/user/local/` directory 
```bash
user@dre-elbe-s14:/usr/local$ ls
bin  cuda  cuda-11  cuda-11.8  etc  games  include  lib  LICENSE  man  sbin  share  src  THIRD_PARTY_TF_C_LICENSES
```
Reboot your System
```
sudo reboot
```
After Installing CUDA this way we need to follow [post-installation-actions](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html#post-installation-actions)

Add the following lines to end of your `~/.bashrc` file to export path:
```bash
export PATH=/usr/local/cuda-11.8/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```

Restart your shell and verify that paths have been exported correctly:
```
user@dre-elbe-s14:~$ echo $PATH
/home/user/.local/bin:/usr/local/cuda-11.8/bin:/home/user/.local/bin:/home/user/.local/bin:/home/user/.pyenv/shims:/home/user/.pyenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin

user@dre-elbe-s14:~$ echo $LD_LIBRARY_PATH
/usr/local/cuda-11.8/lib64
```
If CUDA is installed and working properly we should see the following output:

```
user@dre-elbe-s14:/usr/local/cuda/lib64$ nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2022 NVIDIA Corporation
Built on Wed_Sep_21_10:33:58_PDT_2022
Cuda compilation tools, release 11.8, V11.8.89
Build cuda_11.8.r11.8/compiler.31833905_0
```


### Extra (Installing cuDNN directly on the system)
To Install [NVIDIA cuDNN 8.7.0](https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-870/index.html) we will download the `cuDNN v8.7.0 (November 28th, 2022), for CUDA 11.x` from [cudnn-archive](https://developer.nvidia.com/rdp/cudnn-archive)

<!-- From this link [Local Installer for Ubuntu20.04 x86_64 (Deb)](https://developer.nvidia.com/downloads/c118-cudnn-local-repo-ubuntu2004-8708410-1amd64deb) we will download the file. This Requires creating NVIDIA Developer account.  -->

We will use the TAR file install method and download [Local Installer for Linux x86_64 (Tar)](https://developer.nvidia.com/downloads/c118-cudnn-linux-8664-87084cuda11-archivetarz) and follow the instructions as specified in section [1.3.1. Tar File Installation](https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-870/install-guide/index.html#installlinux-tar)

We will use the downloaded `cudnn-linux-x86_64-8.7.0.84_cuda11-archive.tar.xz` file.
Since downloading this file requires a browser and we are accessing the machine remotely via SSH. We can copy this file over to the server using the following command run from our Downlaods directory on Windows via `Powershell`:
```bash
 scp cudnn-linux-x86_64-8.7.0.84_cuda11-archive.tar.xz user@dre-elbe-s14:/home/user/Downloads
```
We will first UNTAR the file and then copy files over to cuda directry
```
user@dre-elbe-s14:~/Downloads$ tar -xvf cudnn-linux-x86_64-8.7.0.84_cuda11-archive.tar.xz
```
Run the following commands one-by-one to copy the files and set permission:
```
sudo cp cudnn-*-archive/include/cudnn*.h /usr/local/cuda/include 
sudo cp -P cudnn-*-archive/lib/libcudnn* /usr/local/cuda/lib64 
sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*
```
Once this is done, we can verify the files have been copied to `/usr/local/cuda/lib64` directory
```
user@dre-elbe-s14:~/Downloads$ ls -l /usr/local/cuda/include/ | grep cudnn
-rw-r--r--  1 root root   29025 Feb 17 22:32 cudnn_adv_infer.h
-rw-r--r--  1 root root   29025 Feb 17 22:32 cudnn_adv_infer_v8.h
-rw-r--r--  1 root root   27700 Feb 17 22:32 cudnn_adv_train.h
-rw-r--r--  1 root root   27700 Feb 17 22:32 cudnn_adv_train_v8.h
-rw-r--r--  1 root root   24727 Feb 17 22:32 cudnn_backend.h
-rw-r--r--  1 root root   24727 Feb 17 22:32 cudnn_backend_v8.h
-rw-r--r--  1 root root   29083 Feb 17 22:32 cudnn_cnn_infer.h
-rw-r--r--  1 root root   29083 Feb 17 22:32 cudnn_cnn_infer_v8.h
-rw-r--r--  1 root root   10217 Feb 17 22:32 cudnn_cnn_train.h
-rw-r--r--  1 root root   10217 Feb 17 22:32 cudnn_cnn_train_v8.h
-rw-r--r--  1 root root    2968 Feb 17 22:32 cudnn.h
-rw-r--r--  1 root root   49631 Feb 17 22:32 cudnn_ops_infer.h
-rw-r--r--  1 root root   49631 Feb 17 22:32 cudnn_ops_infer_v8.h
-rw-r--r--  1 root root   25733 Feb 17 22:32 cudnn_ops_train.h
-rw-r--r--  1 root root   25733 Feb 17 22:32 cudnn_ops_train_v8.h
-rw-r--r--  1 root root    2968 Feb 17 22:32 cudnn_v8.h
-rw-r--r--  1 root root    3113 Feb 17 22:32 cudnn_version.h
-rw-r--r--  1 root root    3113 Feb 17 22:32 cudnn_version_v8.h

user@dre-elbe-s14:~/Downloads$ ls -l /usr/local/cuda/lib64/ | grep libcudnn*
lrwxrwxrwx 1 root root        23 Feb 17 22:32 libcudnn_adv_infer.so -> libcudnn_adv_infer.so.8
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_adv_infer.so.8 -> libcudnn_adv_infer.so.8.7.0
-rwxr-xr-x 1 root root 130381904 Feb 17 22:32 libcudnn_adv_infer.so.8.7.0
-rw-r--r-- 1 root root 132979922 Feb 17 22:32 libcudnn_adv_infer_static.a
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_adv_infer_static_v8.a -> libcudnn_adv_infer_static.a
lrwxrwxrwx 1 root root        23 Feb 17 22:32 libcudnn_adv_train.so -> libcudnn_adv_train.so.8
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_adv_train.so.8 -> libcudnn_adv_train.so.8.7.0
-rwxr-xr-x 1 root root 121095120 Feb 17 22:32 libcudnn_adv_train.so.8.7.0
-rw-r--r-- 1 root root 123566296 Feb 17 22:32 libcudnn_adv_train_static.a
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_adv_train_static_v8.a -> libcudnn_adv_train_static.a
lrwxrwxrwx 1 root root        23 Feb 17 22:32 libcudnn_cnn_infer.so -> libcudnn_cnn_infer.so.8
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_cnn_infer.so.8 -> libcudnn_cnn_infer.so.8.7.0
-rwxr-xr-x 1 root root 639185544 Feb 17 22:32 libcudnn_cnn_infer.so.8.7.0
-rw-r--r-- 1 root root 829548950 Feb 17 22:32 libcudnn_cnn_infer_static.a
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_cnn_infer_static_v8.a -> libcudnn_cnn_infer_static.a
lrwxrwxrwx 1 root root        23 Feb 17 22:32 libcudnn_cnn_train.so -> libcudnn_cnn_train.so.8
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_cnn_train.so.8 -> libcudnn_cnn_train.so.8.7.0
-rwxr-xr-x 1 root root 102197000 Feb 17 22:32 libcudnn_cnn_train.so.8.7.0
-rw-r--r-- 1 root root 153525776 Feb 17 22:32 libcudnn_cnn_train_static.a
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_cnn_train_static_v8.a -> libcudnn_cnn_train_static.a
lrwxrwxrwx 1 root root        23 Feb 17 22:32 libcudnn_ops_infer.so -> libcudnn_ops_infer.so.8
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_ops_infer.so.8 -> libcudnn_ops_infer.so.8.7.0
-rwxr-xr-x 1 root root  97489336 Feb 17 22:32 libcudnn_ops_infer.so.8.7.0
-rw-r--r-- 1 root root 100636906 Feb 17 22:32 libcudnn_ops_infer_static.a
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_ops_infer_static_v8.a -> libcudnn_ops_infer_static.a
lrwxrwxrwx 1 root root        23 Feb 17 22:32 libcudnn_ops_train.so -> libcudnn_ops_train.so.8
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_ops_train.so.8 -> libcudnn_ops_train.so.8.7.0
-rwxr-xr-x 1 root root  74703096 Feb 17 22:32 libcudnn_ops_train.so.8.7.0
-rw-r--r-- 1 root root  75156862 Feb 17 22:32 libcudnn_ops_train_static.a
lrwxrwxrwx 1 root root        27 Feb 17 22:32 libcudnn_ops_train_static_v8.a -> libcudnn_ops_train_static.a
lrwxrwxrwx 1 root root        13 Feb 17 22:32 libcudnn.so -> libcudnn.so.8
lrwxrwxrwx 1 root root        17 Feb 17 22:32 libcudnn.so.8 -> libcudnn.so.8.7.0
-rwxr-xr-x 1 root root    150200 Feb 17 22:32 libcudnn.so.8.7.0

```
Now we have successfully installed cuDNN.

### Extra (Installing TensorRT directly on the system)
<!-- TensorFlow 2.14.0 is linked with [TensorRT 8.4.3](https://docs.nvidia.com/deeplearning/tensorrt/archives/index.html#trt_8) We will use the TAR file instruction as described in section [4.6. Tar File Installation](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-843/install-guide/index.html#installing-tar)  -->

We would like to install the latest TensorRT at the time which is version 8.6 using TAR installation method. You can download from [NVIDIA TensorRT 8.x Download](https://developer.nvidia.com/nvidia-tensorrt-8x-download) page the file `TensorRT 8.6 GA for Linux x86_64 and CUDA 11.0, 11.1, 11.2, 11.3, 11.4, 11.5, 11.6, 11.7 and 11.8 TAR Package`. This requires NVIDIA developer account.

We will use the following python jupyter notebook to validate TensorRT with TensorFlow [Using the Tensorflow TensorRT Integration.ipynb](https://github.com/NVIDIA/TensorRT/blob/main/quickstart/IntroNotebooks/2.%20Using%20the%20Tensorflow%20TensorRT%20Integration.ipynb)

The Integration of TF with TensorRT is described on [TensorRT framework-integration](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/quick-start-guide/index.html#framework-integration)

We will first download and copy the TAR file `TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz` to our server

```
scp TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz user@dre-elbe-s14:/home/user/Downloads
```
We will follow the instructions on section [3.2.3. Tar File Installation](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/install-guide/index.html#installing-tar)
First we will extract the archive file and get the folder `TensorRT-8.6.1.6`

```bash
tar -xzvf TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz
```
Next we will add the full path to the folder `TensorRT-8.6.1.6/lib/` to `~/.bashrc` file

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/user/Downloads/TensorRT-8.6.1.6/lib/
```
we will restart the terminal.

Next we will create a python venv using poetry and add python weeels from the TensorRT folder using the following example `pyproject.toml` file

```toml
(tf214trt-py3.9) user@dre-elbe-s14:~/Documents/experiment/tf214trt$ cat pyproject.toml
[tool.poetry]
name = "tf214trt"
version = "0.1.0"
description = ""
authors = ["Max Mustermann <max.mustermann@ni.com>"]
[tool.poetry.dependencies]
python = "3.9.10"
ipykernel = "^6.14.0"
tensorflow = "2.14.0"
tensorrt = {path = "/home/user/Downloads/TensorRT-8.6.1.6/python/tensorrt-8.6.1-cp39-none-linux_x86_64.whl"}
tensorrt-dispatch = {path = "/home/user/Downloads/TensorRT-8.6.1.6/python/tensorrt_dispatch-8.6.1-cp39-none-linux_x86_64.whl"}
tensorrt-lean = {path = "/home/user/Downloads/TensorRT-8.6.1.6/python/tensorrt_lean-8.6.1-cp39-none-linux_x86_64.whl"}
uff = {path = "/home/user/Downloads/TensorRT-8.6.1.6/uff/uff-0.6.9-py2.py3-none-any.whl"}
graphsurgeon = {path = "/home/user/Downloads/TensorRT-8.6.1.6/graphsurgeon/graphsurgeon-0.4.6-py2.py3-none-any.whl"}
onnx-graphsurgeon = {path = "/home/user/Downloads/TensorRT-8.6.1.6/onnx_graphsurgeon/onnx_graphsurgeon-0.3.12-py2.py3-none-any.whl"}
pyyaml = "^6.0.1"
requests = "^2.31.0"
tqdm = "^4.66.2"
[tool.poetry.dev-dependencies]
pytest = "^5.2"
[tool.black]
line-length = 100
[build-system]
requires = ["poetry-core>=1.0.0"]
```
We can run some of the sample test scripts from `TensorRT-8.6.1.6/samples/python` folder to verify everything is installed correctly.

<h3 align="center"> The End </h3>