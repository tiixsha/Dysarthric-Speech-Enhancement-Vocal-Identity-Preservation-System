

# Dysarthric Speech Enhancement & Vocal Identity Preservation

This repository contains the implementation of a cascaded deep-learning system for restoring the intelligibility of impaired speech. The system is designed to run on-device with a strict end-to-end latency budget of **300ms**, ensuring natural conversational flow.

---

### **Project Status: In-Progress**
**Currently, the Audio Acquisition and Audio Preprocessing modules have been successfully completed.** These modules establish the foundation for high-fidelity audio capture and initial signal conditioning. The remaining components of the restoration and identity pipeline are currently under active development.

---

### **Overall System Architecture**

The system employs a multi-stage, cascaded architecture that transitions from raw physical sound waves to a restored, identity-consistent vocal output.

1.  **Audio Acquisition Layer:** The hardware-software interface responsible for 16kHz digital capture and aggressive voice activity gating to conserve computational resources.
2.  **Audio Preprocessing Module:** A sequential conditioning pipeline that performs DC offset removal, pre-emphasis, and loudness normalization, alongside spectral denoising.
3.  **Feature Extraction Module:** A parallel processing engine that extracts high-dimensional representations, including Log-Mel spectrograms, MFCC matrices, pitch (F0) trajectories, and Harmonic-to-Noise Ratios (HNR).
4.  **Speaker Identity Encoder:** An ECAPA-TDNN architecture that distills a unique 192-dimensional "vocal fingerprint" ($e_s$) from the input to ensure the restored speech sounds like the original user.
5.  **Speech Restoration Model (Conformer):** The core enhancement engine. It utilizes a Conformer-based encoder-decoder with Multi-Head Self-Attention and FiLM (Feature-wise Linear Modulation) conditioning to map impaired speech features into clear phonetic representations.
6.  **Waveform Synthesis (Vocoder):** A high-fidelity HiFi-GAN module that converts the restored spectral features back into a natural 16kHz PCM waveform.
7.  **Intent Classification Engine:** A safety-critical BiLSTM layer that monitors the restored audio for specific emergency phrases, triggering immediate notifications to caregivers if needed.
8.  **Audio Output Module:** Final signal delivery via device-native playback libraries, optimized for minimal playback buffer latency.

---
*Note: This architecture is optimized for low-latency performance on modern mobile hardware.*
