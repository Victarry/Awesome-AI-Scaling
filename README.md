# Awesome AI Scaling

A curated collection of papers on AI scaling, covering large language models, mixture of experts, multi-modal models, AI-generated content, distributed training, inference optimization, and more.

---

## Table of Contents

- [LLM Architecture & Models](#llm-architecture--models)
- [Mixture of Experts (MoE)](#mixture-of-experts-moe)
- [Multi-Modal Models](#multi-modal-models)
- [AI-Generated Content (AIGC)](#ai-generated-content-aigc)
- [Distributed Training & Scaling](#distributed-training--scaling)
- [Inference Optimization](#inference-optimization)
- [Low-Precision Training & Quantization](#low-precision-training--quantization)
- [Reasoning](#reasoning)
- [RLHF & Alignment](#rlhf--alignment)
- [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning-peft)
- [Retrieval-Augmented Generation (RAG)](#retrieval-augmented-generation-rag)
- [Networking & Communication](#networking--communication)
- [GPU Programming & HPC](#gpu-programming--hpc)
- [Evaluation & Benchmarks](#evaluation--benchmarks)

---

## LLM Architecture & Models

### Foundation Models — Dense

- **LLaMA 2: Open Foundation and Fine-Tuned Chat Models** - *2023* [[arXiv](https://arxiv.org/abs/2307.09288)]
- **BLOOM: A 176B-Parameter Open-Access Multilingual Language Model** - *2023* [[arXiv](https://arxiv.org/abs/2211.05100)]
- **Mistral 7B** - *2023* [[arXiv](https://arxiv.org/abs/2310.06825)]
- **The Falcon Series of Open Language Models** - *2023* [[arXiv](https://arxiv.org/abs/2311.16867)]
- **GLM: General Language Model Pretraining with Autoregressive Blank Infilling** - *2022* [[arXiv](https://arxiv.org/abs/2103.10360)]
- **GLM-130B: An Open Bilingual Pre-Trained Model** - *2022* [[arXiv](https://arxiv.org/abs/2210.02414)]
- **Qwen Technical Report** - *2023* [[arXiv](https://arxiv.org/abs/2309.16609)]
- **Qwen2 Technical Report** - *2024* [[arXiv](https://arxiv.org/abs/2407.10671)]
- **DeepSeek LLM: Scaling Open-Source Language Models with Longtermism** - *2024* [[arXiv](https://arxiv.org/abs/2401.02954)]
- **Nemotron-4 15B Technical Report** - *2024* [[arXiv](https://arxiv.org/abs/2402.16819)]
- **OLMo 3** - *2025* [[arXiv](https://arxiv.org/abs/2512.13961)]
- **Nemotron-Flash: Towards Latency-Optimal Hybrid Small Language Models** - *2025* [[arXiv](https://arxiv.org/abs/2511.18890)]
- **MiniCPM4: Ultra-Efficient LLMs on End Devices** - *2025* [[arXiv](https://arxiv.org/abs/2506.07900)]

### Foundation Models — MoE

- **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer** - *2017* [[arXiv](https://arxiv.org/abs/1701.06538)]
- **GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding** - *2020* [[arXiv](https://arxiv.org/abs/2006.16668)]
- **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** - *2022* [[arXiv](https://arxiv.org/abs/2101.03961)]
- **GLaM: Efficient Scaling of Language Models with Mixture-of-Experts** - *2022* [[arXiv](https://arxiv.org/abs/2112.06905)]
- **V-MoE: Scaling Vision with Sparse Mixture of Experts** - *2022* [[arXiv](https://arxiv.org/abs/2106.05974)]
- **ST-MoE: Designing Stable and Transferable Sparse Expert Models** - *2022* [[arXiv](https://arxiv.org/abs/2202.08906)]
- **Mixtral of Experts** - *2024* [[arXiv](https://arxiv.org/abs/2401.04088)]
- **DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2401.06066)]
- **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** - *2024* [[arXiv](https://arxiv.org/abs/2405.04434)]
- **DeepSeek-V3 Technical Report** - *2024* [[arXiv](https://arxiv.org/abs/2412.19437)]
- **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** - *2025* [[arXiv](https://arxiv.org/abs/2512.02556)]
- **DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention** - *2025* [[GitHub](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)]
- **DeepSeek-OCR: Contexts Optical Compression** - *2025* [[arXiv](https://arxiv.org/abs/2510.18234)]
- **GLM-4.5: Agentic, Reasoning, and Coding Foundation Models** - *2025* [[arXiv](https://arxiv.org/abs/2508.06471)]
- **Kimi K2: Open Agentic Intelligence** - *2025* [[arXiv](https://arxiv.org/abs/2507.20534)]
- **MiniMax-01: Scaling Foundation Models with Lightning Attention** - *2025* [[arXiv](https://arxiv.org/abs/2501.08313)]
- **OLMoE: Open Mixture-of-Experts Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2409.02060)]
- **Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2406.06563)]
- **Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM** - *2024* [[arXiv](https://arxiv.org/abs/2403.07816)]
- **GRIN: GRadient-INformed MoE** - *2024* [[arXiv](https://arxiv.org/abs/2409.12136)]
- **Ling 2.0 Technical Report: Scaling General Reasoner to 1 Trillion Open Language Foundation** - *2025* [[arXiv](https://arxiv.org/abs/2510.22115)]
- **LongCat-Flash Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2509.01322)]
- **Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters** - *2025* [[GitHub](https://github.com/stepfun-ai/Step-3.5-Flash)]
- **Pangu Ultra MoE: How to Train Your Big MoE on Ascend NPUs** - *2025* [[arXiv](https://arxiv.org/abs/2505.04519)]
- **Pangu Pro MoE: Mixture of Grouped Experts for Efficient Sparsity** - *2025* [[arXiv](https://arxiv.org/abs/2505.21411)]
- **OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2402.01739)]
- **Moonlight: Muon is Scalable for LLM Training** - *2025* [[arXiv](https://arxiv.org/abs/2502.16982)]

### Attention Mechanisms

- **Generating Long Sequences with Sparse Transformers** - *2019* [[arXiv](https://arxiv.org/abs/1904.10509)]
- **Fast Transformer Decoding: One Write-Head is All You Need (Multi-Query Attention)** - *2019* [[arXiv](https://arxiv.org/abs/1911.02150)]
- **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** - *2023* [[arXiv](https://arxiv.org/abs/2305.13245)]
- **Longformer: The Long-Document Transformer** - *2020* [[arXiv](https://arxiv.org/abs/2004.05150)]
- **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** - *2025* [[arXiv](https://arxiv.org/abs/2502.11089)]
- **Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free** - *2025* [[arXiv](https://arxiv.org/abs/2505.06708)]
- **Massive Activations in Large Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2402.17762)]
- **mHC: Manifold-Constrained Hyper-Connections** - *2025* [[arXiv](https://arxiv.org/abs/2512.24880)]
- **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** - *2025* [[arXiv](https://arxiv.org/abs/2601.07372)]

### Positional Encoding

- **RoFormer: Enhanced Transformer with Rotary Position Embedding** - *2021* [[arXiv](https://arxiv.org/abs/2104.09864)]
- **ALiBi: Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation** - *2022* [[arXiv](https://arxiv.org/abs/2108.12409)]
- **Extending Context Window of Large Language Models via Positional Interpolation** - *2023* [[arXiv](https://arxiv.org/abs/2306.15595)]
- **Parallel Context Windows for Large Language Models** - *2023* [[arXiv](https://arxiv.org/abs/2212.10947)]

### State-Space & Recurrent Models

- **An Empirical Study of Mamba-based Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2406.07887)]
- **Parallelizing Linear Transformers with the Delta Rule over Sequence Length** - *2024* [[arXiv](https://arxiv.org/abs/2406.06484)]
- **Gated Delta Networks: Improving Mamba2 with Delta Rule** - *2024* [[arXiv](https://arxiv.org/abs/2412.06464)]
- **Learning to (Learn at Test Time): RNNs with Expressive Hidden States** - *2024* [[arXiv](https://arxiv.org/abs/2407.04620)]

### Tokenization & Vocabulary

- **Better & Faster Large Language Models via Multi-token Prediction** - *2024* [[arXiv](https://arxiv.org/abs/2404.19737)]
- **Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling** - *2025* [[arXiv](https://arxiv.org/abs/2501.16975)]
- **L3: Large Lookup Layers** - *2025* [[arXiv](https://arxiv.org/abs/2412.09764)]

---

## Mixture of Experts (MoE)

### MoE Architecture & Routing

- **Unified Scaling Laws for Routed Language Models** - *2022* [[arXiv](https://arxiv.org/abs/2202.01169)]
- **Dynamic Mixture of Experts: An Auto-Tuning Approach for Efficient Transformer Models** - *2024* [[arXiv](https://arxiv.org/abs/2405.14297)]
- **Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized MoE Models** - *2025* [[arXiv](https://arxiv.org/abs/2501.11873)]
- **DualSparse-MoE: Coordinating Tensor/Neuron-Level Sparsity with Expert Partition and Reconstruction** - *2025* [[arXiv](https://arxiv.org/abs/2508.18376)]

### MoE Training Systems

- **DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale** - *2022* [[arXiv](https://arxiv.org/abs/2201.05596)]
- **A Hybrid Tensor-Expert-Data Parallelism Approach to Optimize Mixture-of-Experts Training** - *2023* [[arXiv](https://arxiv.org/abs/2303.06318)]
- **Tutel: Adaptive Mixture-of-Experts at Scale** - *2023* [[arXiv](https://arxiv.org/abs/2206.03382)]
- **MegaBlocks: Efficient Sparse Training with Mixture-of-Experts** - *2023* [[arXiv](https://arxiv.org/abs/2211.15841)]
- **FastMoE: A Fast Mixture-of-Expert Training System** - *2022* [[arXiv](https://arxiv.org/abs/2103.13262)]
- **FasterMoE: Modeling and Optimizing Training of Large-Scale Dynamic Pre-Trained Models** - *2022* [[arXiv](https://arxiv.org/abs/2210.07558)]
- **FlashDMoE: Fast Distributed MoE in a Single Kernel** - *2025* [[arXiv](https://arxiv.org/abs/2506.04667)]
- **SmartMoE: Efficiently Training Sparsely-Activated Models through Combining Offline and Online Parallelization** - *2023 (USENIX ATC)* [[USENIX](https://www.usenix.org/conference/atc23/presentation/zhai)]
- **HetuMoE: An Efficient Trillion-scale Mixture-of-Expert Distributed Training System** - *2022* [[arXiv](https://arxiv.org/abs/2203.14685)]
- **MoESys: A Distributed and Efficient Mixture-of-Experts Training and Inference System for Internet Services** - *2023* [[arXiv](https://arxiv.org/abs/2205.10034)]
- **MPMoE: Memory Efficient MoE for Pre-Trained Models With Adaptive Pipeline Parallelism** - *2024* [[arXiv](https://arxiv.org/abs/2506.22175)]
- **HierMoE: Accelerating MoE Training with Hierarchical Token Deduplication and Expert Swap** - *2025* [[arXiv](https://arxiv.org/abs/2508.09591)]
- **Lancet: Accelerating Mixture-of-Experts Training via Whole Graph Computation-Communication Overlapping** - *2024* [[arXiv](https://arxiv.org/abs/2404.19429)]
- **SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations** - *2025* [[arXiv](https://arxiv.org/abs/2512.14080)]
- **SwiftMoE: Accelerating Mixture-of-Experts Training with Adaptive Expert Replication** - *2025* [[arXiv](https://arxiv.org/abs/2504.19925)]
- **Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts** - *2025* [[arXiv](https://arxiv.org/abs/2502.19811)]
- **MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production** - *2025* [[arXiv](https://arxiv.org/abs/2505.11432)]
- **Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models** - *2024* [[arXiv](https://arxiv.org/abs/2402.07033)]

### MoE Upcycling

- **Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints** - *2023* [[arXiv](https://arxiv.org/abs/2212.05055)]
- **Upcycling Large Language Models into Mixture of Experts** - *2024* [[arXiv](https://arxiv.org/abs/2410.07524)]

### MoE Scaling Laws

- **Scaling Laws for Fine-Grained Mixture of Experts** - *2024* [[arXiv](https://arxiv.org/abs/2402.07871)]

### MoE Surveys

- **A Review of Sparse Expert Models in Deep Learning** - *2022* [[arXiv](https://arxiv.org/abs/2209.01667)]
- **A Survey on Mixture of Experts** - *2024* [[arXiv](https://arxiv.org/abs/2407.06204)]

---

## Multi-Modal Models

- **Flamingo: A Visual Language Model for Few-Shot Learning** - *2022* [[arXiv](https://arxiv.org/abs/2204.14198)]
- **BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models** - *2023* [[arXiv](https://arxiv.org/abs/2301.12597)]
- **LLaVA: Visual Instruction Tuning** - *2023* [[arXiv](https://arxiv.org/abs/2304.08485)]
- **LLaVA v1.5: Improved Baselines with Visual Instruction Tuning** - *2023* [[arXiv](https://arxiv.org/abs/2310.03744)]
- **Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond** - *2023* [[arXiv](https://arxiv.org/abs/2308.12966)]
- **Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution** - *2024* [[arXiv](https://arxiv.org/abs/2409.12191)]
- **Qwen3-VL Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2511.21631)]
- **DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding** - *2024* [[arXiv](https://arxiv.org/abs/2412.10302)]
- **Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation** - *2024* [[arXiv](https://arxiv.org/abs/2410.13848)]
- **JanusFlow: Harmonizing Autoregression and Rectified Flow for Unified Multimodal Understanding and Generation** - *2024* [[arXiv](https://arxiv.org/abs/2411.07975)]
- **Kimi-VL Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2504.07491)]
- **Kimi K2.5: Visual Agentic Intelligence** - *2025* [[arXiv](https://arxiv.org/abs/2602.02276)]
- **Bagel: Emerging Properties in Unified Multimodal Pretraining** - *2025* [[arXiv](https://arxiv.org/abs/2505.14683)]
- **Qwen3-Omni Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2509.17765)]
- **Kling-Omni Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2512.16776)]
- **LongCat-Flash-Omni Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2511.00279)]

---

## AI-Generated Content (AIGC)

### Foundational Generative Models

- **DALL-E: Zero-Shot Text-to-Image Generation** - *2021* [[arXiv](https://arxiv.org/abs/2102.12092)]
- **Denoising Diffusion Probabilistic Models (DDPM)** - *2020* [[arXiv](https://arxiv.org/abs/2006.11239)]
- **Stable Diffusion 3: Scaling Rectified Flow Transformers for High-Resolution Image Synthesis** - *2024* [[arXiv](https://arxiv.org/abs/2403.03206)]

### Image Generation & Editing

- **ConsiStory: Training-Free Consistent Text-to-Image Generation** - *2024* [[arXiv](https://arxiv.org/abs/2402.03286)]
- **AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning** - *2023* [[arXiv](https://arxiv.org/abs/2307.04725)]
- **BlobGEN: Latent Disentanglement for Compositional Scene Generation** - *2024* [[arXiv](https://arxiv.org/abs/2312.15524)]
- **Customizing Text-to-Image Models with a Single Image Pair** - *2024* [[arXiv](https://arxiv.org/abs/2405.01536)]
- **Direct Inversion: Boosting Diffusion-based Editing with 3 Lines of Code** - *2024* [[arXiv](https://arxiv.org/abs/2310.01506)]
- **FaceChain: A Playground for Identity-Preserving Portrait Generation** - *2023* [[arXiv](https://arxiv.org/abs/2308.14256)]
- **Imagine Yourself: Tuning-Free Personalized Image Generation** - *2024* [[arXiv](https://arxiv.org/abs/2409.13346)]
- **PuLID: Pure and Lightning ID Customization via Contrastive Alignment** - *2024* [[arXiv](https://arxiv.org/abs/2404.16022)]
- **StyleAligned: Style Aligned Image Generation via Shared Attention** - *2024* [[arXiv](https://arxiv.org/abs/2312.02133)]
- **T2I-Adapter: Learning Adapters to Dig out More Controllable Ability for Text-to-Image Diffusion Models** - *2023* [[arXiv](https://arxiv.org/abs/2302.08453)]
- **HPSv3: Towards Wide-Spectrum Human Preference Score** - *2025* [[arXiv](https://arxiv.org/abs/2508.03789)]
- **IC-Lighter** - *2025* [[GitHub](https://github.com/lllyasviel/IC-Light)]

### Video Generation

- **HunyuanVideo: A Systematic Framework For Large Video Generative Models** - *2024* [[arXiv](https://arxiv.org/abs/2412.03603)]
- **HunyuanVideo 1.5 Technical Report** - *2025* [[arXiv](https://arxiv.org/abs/2511.18870)]
- **WAN: Open and Advanced Large-Scale Video Generative Models** - *2025* [[arXiv](https://arxiv.org/abs/2503.20314)]
- **Seedance 1.0: Exploring the Boundaries of Video Generation Models** - *2025* [[arXiv](https://arxiv.org/abs/2506.09113)]
- **Step-Video-T2V Technical Report: The Practice, Challenges, and Future of Video Foundation Model** - *2025* [[arXiv](https://arxiv.org/abs/2502.10248)]
- **MAGI-1: Autoregressive Video Generation at Scale** - *2025* [[arXiv](https://arxiv.org/abs/2505.13211)]
- **Cosmos World Foundation Model Platform for Physical AI** - *2025* [[arXiv](https://arxiv.org/abs/2501.03575)]
- **GameFactory: Creating New Games with Generative Interactive Videos** - *2025* [[arXiv](https://arxiv.org/abs/2501.08325)]
- **LivePortrait: Efficient Portrait Animation with Stitching and Retargeting Control** - *2024* [[arXiv](https://arxiv.org/abs/2407.03168)]
- **FramePack: Packing Input Frame Context in Next-Frame Prediction Models for Video Generation** - *2025* [[arXiv](https://arxiv.org/abs/2504.12626)]

### Visual Tokenization & Autoregressive Generation

- **Autoregressive Image Generation without Vector Quantization** - *2024* [[arXiv](https://arxiv.org/abs/2406.11838)]
- **Democratizing Text-to-Image Masked Generative Models with Compact Text-Aware One-Dimensional Tokens (TA-TiTok)** - *2025* [[arXiv](https://arxiv.org/abs/2501.07730)]
- **TiTok: An Image is Worth 32 Tokens for Reconstruction and Generation** - *2024* [[arXiv](https://arxiv.org/abs/2406.07550)]
- **Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction (VAR)** - *2024* [[arXiv](https://arxiv.org/abs/2404.02905)]
- **Randomized Autoregressive Visual Generation** - *2024* [[arXiv](https://arxiv.org/abs/2411.00776)]
- **Highly Compressed Tokenizer Can Generate Without Training** - *2025* [[arXiv](https://arxiv.org/abs/2506.08257)]
- **Towards Scalable Pre-training of Visual Tokenizers for Generation** - *2025* [[arXiv](https://arxiv.org/abs/2512.13687)]
- **LEGO-GPT: Generating Physically Stable and Buildable LEGO Designs from Text** - *2025* [[arXiv](https://arxiv.org/abs/2505.05469)]

### Efficient Attention for Diffusion

- **SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention** - *2025* [[arXiv](https://arxiv.org/abs/2509.24006)]

### 3D Generation

- **See3D: You See it, You Got it: Learning 3D Creation on Pose-Free Videos at Scale** - *2024* [[arXiv](https://arxiv.org/abs/2412.06699)]

---

## Distributed Training & Scaling

### Scaling Laws

- **Scaling Laws for Neural Language Models** - *2020* [[arXiv](https://arxiv.org/abs/2001.08361)]
- **Chinchilla: Training Compute-Optimal Large Language Models** - *2022* [[arXiv](https://arxiv.org/abs/2203.15556)]
- **PaLM: Scaling Language Modeling with Pathways** - *2022* [[arXiv](https://arxiv.org/abs/2204.02311)]
- **Parallel Scaling Law for Language Models** - *2025* [[arXiv](https://arxiv.org/abs/2505.10475)]
- **Densing Law of LLMs** - *2024* [[arXiv](https://arxiv.org/abs/2412.04315)]

### Data Parallelism & ZeRO

- **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** - *2020* [[arXiv](https://arxiv.org/abs/1910.02054)]
- **ZeRO-Offload: Democratizing Billion-Scale Model Training** - *2021* [[arXiv](https://arxiv.org/abs/2101.06840)]
- **ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning** - *2021* [[arXiv](https://arxiv.org/abs/2104.07857)]
- **PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel** - *2023* [[arXiv](https://arxiv.org/abs/2304.11277)]
- **AsyncHZP: Hierarchical ZeRO Parallelism with Asynchronous Scheduling for Scalable LLM Training** - *2025* [[arXiv](https://arxiv.org/abs/2510.20111)]

### Tensor & Pipeline Parallelism

- **Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism** - *2020* [[arXiv](https://arxiv.org/abs/1909.08053)]
- **Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM** - *2021* [[arXiv](https://arxiv.org/abs/2104.04473)]
- **Reducing Activation Recomputation in Large Transformer Models (Megatron-SP)** - *2022* [[arXiv](https://arxiv.org/abs/2205.05198)]
- **GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism** - *2019* [[arXiv](https://arxiv.org/abs/1811.06965)]
- **PipeDream: Generalized Pipeline Parallelism for DNN Training** - *2019* [[arXiv](https://arxiv.org/abs/1806.03377)]
- **Breadth-First Pipeline Parallelism** - *2022* [[arXiv](https://arxiv.org/abs/2211.05953)]
- **Zero Bubble Pipeline Parallelism** - *2024* [[arXiv](https://arxiv.org/abs/2401.10241)]
- **Pipeline Parallelism with Controllable Memory** - *2024* [[arXiv](https://arxiv.org/abs/2405.15362)]
- **Seq1F1B: Efficient Sequence-Level Pipeline Parallelism for Large Language Model Training** - *2024* [[arXiv](https://arxiv.org/abs/2406.03488)]
- **SlimPipe: Memory-Thrifty and Efficient Pipeline Parallelism for Long-Context LLM Training** - *2025* [[arXiv](https://arxiv.org/abs/2504.14519)]

### Context & Sequence Parallelism

- **Ring Attention with Blockwise Transformers for Near-Infinite Context** - *2024* [[arXiv](https://arxiv.org/abs/2310.01889)]
- **LoongTrain: Efficient Training of Long-Sequence LLMs with Head-Context Parallelism** - *2024* [[arXiv](https://arxiv.org/abs/2406.18485)]
- **DCP: Addressing Input Dynamism In Long-Context Training via Dynamic Context Parallelism** - *2025* [[arXiv](https://arxiv.org/abs/2510.10620)]
- **Accelerating Sparse Attention for Visual Generative Models with Dual-Balanced Sequence Parallelism** - *2025* [[arXiv](https://arxiv.org/abs/2511.23113)]

### Distributed System Frameworks

- **Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning** - *2022* [[arXiv](https://arxiv.org/abs/2201.12023)]
- **Pathways: Asynchronous Distributed Dataflow for ML** - *2022* [[arXiv](https://arxiv.org/abs/2203.12533)]
- **TorchTitan: One-stop PyTorch Native Solution for Production Ready LLM Pre-training** - *2024* [[arXiv](https://arxiv.org/abs/2410.06511)]
- **veScale: Consistent and Efficient Tensor Programming with Eager-Mode SPMD** - *2025* [[arXiv](https://arxiv.org/abs/2509.07003)]
- **MegatronAPP: Efficient and Comprehensive Management on Distributed LLM Training** - *2025* [[arXiv](https://arxiv.org/abs/2507.19845)]
- **ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development** - *2024* [[arXiv](https://arxiv.org/abs/2407.20143)]
- **VeOmni: Scaling Any Modality Model Training with Model-Centric Distributed Recipe Zoo** - *2025* [[arXiv](https://arxiv.org/abs/2508.02317)]
- **Triton-distributed: Programming Overlapping Kernels on Distributed AI Systems with the Triton Compiler** - *2025* [[arXiv](https://arxiv.org/abs/2504.19442)]

### Large-Scale Training Reports

- **MegaScale: Scaling Model Training to More Than 10,000 GPUs** - *2024* [[arXiv](https://arxiv.org/abs/2402.15627)]
- **ByteScale: Efficient Scaling of LLM Training with a 2048K Context Length on More Than 12,000 GPUs** - *2025* [[arXiv](https://arxiv.org/abs/2502.21231)]
- **Scaling Llama 3 Training with Efficient Parallelism Strategies** - *2025* [[PDF](https://aisystemcodesign.github.io/papers/Llama3-ISCA25.pdf)]
- **Optimizing Distributed Training on Frontier for Large Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2312.12705)]
- **Characterization of Large Language Model Development in the Datacenter** - *2024* [[arXiv](https://arxiv.org/abs/2403.07648)]
- **Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures** - *2025* [[arXiv](https://arxiv.org/abs/2505.09343)]
- **DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models** - *2024* [[arXiv](https://arxiv.org/abs/2408.04275)]
- **M6-10T: A Sharing-Delinking Paradigm for Efficient Multi-Trillion Parameter Pretraining** - *2021* [[arXiv](https://arxiv.org/abs/2110.03888)]

### Communication-Computation Overlap

- **Domino: Eliminating Communication in LLM Training via Generic Tensor Slicing and Overlapping** - *2024* [[arXiv](https://arxiv.org/abs/2409.15241)]

### Training Optimization Techniques

- **Training Deep Nets with Sublinear Memory Cost** - *2016* [[arXiv](https://arxiv.org/abs/1604.06174)]
- **Accelerating Large Language Model Training with 4D Parallelism and Memory Consumption Estimator** - *2024* [[arXiv](https://arxiv.org/abs/2411.06465)]
- **Accelerating the Training of Large Language Models using Efficient Activation Rematerialization and Optimal Hybrid Parallelism** - *2024* [[arXiv](https://arxiv.org/abs/2402.05099)]
- **Methods of Improving LLM Training Stability** - *2024* [[arXiv](https://arxiv.org/abs/2410.16682)]
- **Enabling Parallelism Hot Switching for Efficient Training of Large Language Models** - *2024* [[ACM](https://dl.acm.org/doi/10.1145/3694715.3695969)]
- **Efficient Long Context Fine-tuning with Chunk Flow** - *2025* [[arXiv](https://arxiv.org/abs/2503.02356)]
- **Long-Context Attention Benchmark: From Kernel Efficiency to Distributed Context Parallelism** - *2025* [[arXiv](https://arxiv.org/abs/2510.17896)]
- **To FP8 and Back Again: Quantifying the Effects of Reducing Precision on LLM Training Stability** - *2024* [[arXiv](https://arxiv.org/abs/2405.18710)]
- **SlimPack: Fine-Grained Asymmetric Packing for Balanced and Efficient Variable-Length LLM Training** - *2025* [[arXiv](https://arxiv.org/abs/2509.26246)]
- **WLB-LLM: Workload-Balanced 4D Parallelism for Large Language Model Training** - *2025* [[arXiv](https://arxiv.org/abs/2503.17924)]
- **Efficient Parallelization Layouts for Large-Scale Distributed Model Training** - *2023* [[arXiv](https://arxiv.org/abs/2311.05610)]

### Network-Aware Training

- **Rail-only: A Low-Cost High-Performance Network for Training LLMs with Trillion Parameters** - *2024* [[arXiv](https://arxiv.org/abs/2307.12169)]

### Inference System for AIGC

- **xDiT: an Inference Engine for Diffusion Transformers (DiTs) with Massive Parallelism** - *2024* [[arXiv](https://arxiv.org/abs/2411.01738)]

---

## Inference Optimization

### Serving Systems

- **vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention** - *2023 (SOSP)* [[arXiv](https://arxiv.org/abs/2309.06180)]
- **Orca: A Distributed Serving System for Transformer-Based Generative Models** - *2022 (OSDI)* [[USENIX](https://www.usenix.org/conference/osdi22/presentation/yu)]
- **Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding** - *2025* [[arXiv](https://arxiv.org/abs/2507.19427)]

### Speculative Decoding

- **Fast Inference from Transformers via Speculative Decoding** - *2023* [[arXiv](https://arxiv.org/abs/2211.17192)]
- **Accelerating Large Language Model Decoding with Speculative Sampling** - *2023* [[arXiv](https://arxiv.org/abs/2302.01318)]
- **EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty** - *2024* [[arXiv](https://arxiv.org/abs/2401.15077)]
- **EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees** - *2024* [[arXiv](https://arxiv.org/abs/2406.16858)]
- **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** - *2025* [[arXiv](https://arxiv.org/abs/2503.01840)]
- **Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads** - *2024* [[arXiv](https://arxiv.org/abs/2401.10774)]

### Inference Quantization

- **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models** - *2023* [[arXiv](https://arxiv.org/abs/2211.10438)]

### Distributed Inference

- **DistriFusion: Distributed Inference for High-Resolution Diffusion Models** - *2024* [[arXiv](https://arxiv.org/abs/2402.19481)]

---

## Low-Precision Training & Quantization

### FP8 Training

- **FP8 Formats for Deep Learning** - *2022* [[arXiv](https://arxiv.org/abs/2209.05433)]
- **FP8 Quantization: The Power of the Exponent** - *2022* [[arXiv](https://arxiv.org/abs/2208.09225)]
- **FP8-LM: Training FP8 Large Language Models** - *2023* [[arXiv](https://arxiv.org/abs/2310.18313)]
- **Mixed Precision Training With 8-bit Floating Point** - *2019* [[arXiv](https://arxiv.org/abs/1905.12334)]
- **COAT: Compressing Optimizer States and Activation for Memory-Efficient FP8 Training** - *2024* [[arXiv](https://arxiv.org/abs/2410.19313)]
- **FP8 versus INT8 for Efficient Deep Learning Inference** - *2023* [[arXiv](https://arxiv.org/abs/2303.17951)]

### INT8 & Quantization

- **Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation** - *2020* [[arXiv](https://arxiv.org/abs/2004.09602)]
- **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale** - *2022* [[arXiv](https://arxiv.org/abs/2208.07339)]
- **QLoRA: Efficient Finetuning of Quantized Language Models** - *2023* [[arXiv](https://arxiv.org/abs/2305.14314)]

### Numerical Formats & Surveys

- **8-Bit Numerical Formats for Deep Neural Networks** - *2022* [[arXiv](https://arxiv.org/abs/2206.02915)]
- **Mixed-Precision Neural Networks: A Survey** - *2023* [[arXiv](https://arxiv.org/abs/2208.06064)]

---

## Reasoning

- **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** - *2025* [[arXiv](https://arxiv.org/abs/2501.12948)]
- **rStar-Math: Small LLMs Can Master Math Reasoning with Self-Evolved Deep Thinking** - *2025* [[arXiv](https://arxiv.org/abs/2501.04519)]

---

## RLHF & Alignment

- **HybridFlow: A Flexible and Efficient RLHF Framework** - *2024* [[arXiv](https://arxiv.org/abs/2409.19256)]
- **Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers** - *2025* [[arXiv](https://arxiv.org/abs/2510.11370)]

---

## Parameter-Efficient Fine-Tuning (PEFT)

- **Prefix-Tuning: Optimizing Continuous Prompts for Generation** - *2021* [[arXiv](https://arxiv.org/abs/2101.00190)]
- **The Power of Scale for Parameter-Efficient Prompt Tuning** - *2021* [[arXiv](https://arxiv.org/abs/2104.08691)]
- **P-Tuning: GPT Understands, Too** - *2021* [[arXiv](https://arxiv.org/abs/2103.10385)]

---

## Retrieval-Augmented Generation (RAG)

- **Retrieval-Augmented Generation for Large Language Models: A Survey** - *2024* [[arXiv](https://arxiv.org/abs/2312.10997)]
- **C-Pack: Packaged Resources To Advance General Chinese Embedding (FlagEmbeddings)** - *2024* [[arXiv](https://arxiv.org/abs/2309.07597)]

---

## Networking & Communication

- **Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms** - *2025* [[arXiv](https://arxiv.org/abs/2507.04786)]
- **Collective Communication for 100k+ GPUs** - *2025* [[arXiv](https://arxiv.org/abs/2510.20171)]
- **RDMA over Ethernet for Distributed AI Training at Meta Scale** - *2024* [[Paper](https://doi.org/10.1145/3651890.3672233)]
- **Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations** - *2009* [[Paper](https://www.sciencedirect.com/science/article/abs/pii/S0743731508001767)]
- **CommBench: Micro-Benchmarking Hierarchical Networks with Multi-GPU, Multi-NIC Nodes** - *2024* [[GitHub](https://github.com/merthidayetoglu/commbench)]
- **NVLink Topologies Whitepaper** - *NVIDIA* [[NVIDIA](https://www.nvidia.com/en-us/data-center/nvlink/)]
- **Adaptive and Hierarchical Large Message All-to-all Communication Algorithms for Large-scale Dense GPU Systems** - *2023* [[IEEE](https://ieeexplore.ieee.org/document/9499405)]

---

## GPU Programming & HPC

- **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** - *2022* [[arXiv](https://arxiv.org/abs/2205.14135)]
- **How GPU Computing Works** - *GTC 2021 (Stephen Jones)* [[GTC](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s31151/)]
- **CUDA Programming (C)** - *Reference Guide* [[NVIDIA](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)]
- **Pushing the Performance Envelope of DNN-based Recommendation Systems Inference on GPUs** - *2022* [[arXiv](https://arxiv.org/abs/2410.22249)]

---

## Evaluation & Benchmarks

- **RULER: What's the Real Context Size of Your Long-Context Language Models?** - *2024* [[arXiv](https://arxiv.org/abs/2404.06654)]
- **Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels** - *2024* [[arXiv](https://arxiv.org/abs/2312.17090)]

---

## Contributing

Feel free to open a pull request to add more papers or suggest corrections.

## License

This project is licensed under the MIT License.
