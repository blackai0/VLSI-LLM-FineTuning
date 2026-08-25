\# 🚀 Custom LLM Fine-Tuning for VLSI Design Verification



\## Overview

This project demonstrates an end-to-end local machine learning pipeline for Electronic Design Automation (EDA). I fine-tuned a 1.5 Billion parameter foundation model (Qwen2.5-Coder) specifically to generate SystemVerilog code and assertions for Design Verification (DV) workflows.



\## Hardware Optimization

A major focus of this project was bypassing strict VRAM bottlenecks to train an LLM locally on an NVIDIA RTX 3050 (4GB VRAM):

\* Implemented \*\*4-bit Quantization\*\* via `bitsandbytes` to shrink the model footprint.

\* Utilized \*\*QLoRA (Low-Rank Adaptation)\*\* targeting attention modules (`q\_proj`, `v\_proj`) to reduce trainable parameters to just \~1.08 million.

\* Resolved PyTorch Ampere-architecture scaler conflicts by transitioning gradient compute types to \*\*BFloat16\*\*.

\* Leveraged Gradient Checkpointing and Paged AdamW 8-bit optimizers to prevent memory spikes.



\## Files Included

\* `prepare\_data.py`: Scrapes, filters, and formats generic Verilog data into strict ChatML structures.

\* `train\_chip\_llm.py`: The customized Hugging Face `trl` training loop.

\* `test\_chip\_llm.py`: The inference script to test the model's SystemVerilog generation capabilities.

\* `chip-design-model-adapter/`: The customized LoRA weights generated after 3 epochs of training.



\## Future Roadmap

Phase 2 of this project will involve curating a 100% specific SystemVerilog Assertion (SVA) and UVM testbench dataset to eliminate base-model hallucinations and create a strict EDA copilot.

