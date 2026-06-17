# Packet Classification and Generalization Analysis

An end-to-end traffic classification and generalization framework inspired by the Deep Packet architecture (Lotfollahi et al.). This repository implements 1D Convolutional Neural Networks (CNN) and Stacked Autoencoders (SAE) for traffic representation, evaluates binary and multi-class generalization across geographic and VPN datasets, and investigates subtle network phenomena such as byte-truncation boundaries and checksum leakage.

We primarily use the ITC Dataset (Telegram vs. Non-Telegram traffic) for the core experiments, with additional evaluation on the ISCX VPN dataset.

## Project Directory Structure

```bash
├── .uipresets
├── 1_PreprocessingAndRepresentation/
│   ├── 1_DatasetPropertiesReport.py
│   ├── 2_UnifiedNonbinarySubsampler.py
│   ├── 3_Validator.py
│   ├── 4_BinaryTelegramSubsampler.py
│   ├── 5_NormalSubsamplerChecker.py
│   ├── 6_ISCXPropertiesReport.py
│   ├── 7_ISCXPreprocessor.py
│   └── 8_ITCTelegramBinaryLotfollahiPreprocess.py
├── 2_ISCX&Lotfollahi/
│   ├── 1_BaseAlgorithmCNN.py
│   └── 2_BaseAlgorithmSAE.py
├── 3_ITC&Lotfollahi/
│   ├── 1_BaseAlgorithmCNN.py
│   ├── 2_BaseAlgorithmSAE.py
│   ├── 3_CNNVariations.py
│   ├── 4_SAEVariations.py
│   ├── 5_ReducingLengthScenario255to21.py
│   ├── 6_ReducingLengthScenario20to1_Fixed.py
│   └── 7_ByteSizeReporter.py
├── 4_MLBasedApproachonChecksum/
│   └── 1_checksum_leakage_experiment.py
├── 5_TCP_UDP_Separation/
│   ├── 1_Preprocessor.py
│   ├── 2_CNNVariation.py
│   └── 3_CNN_Separated_TCPUDP.py
├── Report/
│   ├── Slides/
│   │   ├── 1-Preprocessing_Slides.pptx
│   │   ├── 2-DeepPacket_Slides.pptx
│   │   └── 3-Approaches_Slides.pptx
│   ├── PacketClassificationReport.pdf
│   └── PacketClassificationReport.tex
└── Reports/
    ├── ChecksumLeakage/
    ├── CNN_CrossDataset_Final/
    ├── CNN_CrossDataset_TCPUDP/
    └── CNN_LengthReduction/
```

## Data Placement Guide

Before running preprocessing scripts, place raw PCAP/PCAPNG files in the expected directories.

### ITC Dataset
```
C:\New_ITC_Data\
├── 1\Dataset-only-Final\Telegram\
├── 1\Dataset-only-Final\[Other Application Folders]\
├── 2\Telegram_Express\
├── 2\Telegram_Proton\
└── 3\Location_A\Telegram\
```

### ISCX Dataset
```
D:\PacketClassificationProject\Data\ISCX\RawVPN\
├── vpn_aim_chat1a.pcap
├── vpn_bittorrent.pcap
└── ...
```

## Preprocessing Summary

- IPv4 filtering
- DNS removal (port 53)
- TCP control packet removal
- IP masking (bytes 12–19)
- UDP header normalization
- Truncation/padding to 1500 bytes
- Normalization to [0, 1]
- Saved as `.npy`

## Modules

### Preprocessing
Dataset analysis, balancing, validation, and Lotfollahi preprocessing.

### Models
- 1D CNN (kernels 4 & 5, max pooling, dense layers)
- Stacked Autoencoder (pretraining + classification)

### Experiments
- Cross-dataset generalization
- Length reduction studies
- Protocol-aware modeling
- Checksum leakage diagnostics

## Notes
Results and figures are stored in the Reports/ directory.
Full documentation is in PacketClassificationReport.pdf.
