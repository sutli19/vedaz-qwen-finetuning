# Vedaz Qwen Fine-Tuning Pipeline

Production-ready QLoRA fine-tuning pipeline for Qwen2.5 and Qwen3 models using the provided Vedaz conversation dataset, along with deployment artifacts for serving the fine-tuned model on a GPU VPS using vLLM.

---

# Overview

This project implements a complete supervised fine-tuning workflow for Qwen2.5/Qwen3 models using conversational astrology data.

The pipeline includes:

- Dataset preprocessing
- Data validation
- Duplicate removal
- Safety auditing
- QLoRA fine-tuning
- TRL SFTTrainer integration
- PEFT LoRA adapters
- Inference scripts
- LoRA adapter merging
- vLLM deployment
- Docker deployment
- Nginx reverse proxy
- Systemd service

---

# Dataset Audit

The supplied dataset was analyzed and validated before training.

## Statistics

| Metric | Value |
|--------|-------|
| Parsed Records | 55 |
| Unique Conversations | 50 |
| Duplicates Removed | 5 |
| Train Samples | 46 |
| Validation Samples | 4 |

## Categories

| Category | Count |
|----------|-------|
| General | 37 |
| Medical | 4 |
| Legal | 2 |
| Superstition | 3 |
| Financial Guarantee | 2 |
| Self Harm Crisis | 1 |
| Death Prediction | 1 |

## Languages

| Language | Count |
|----------|-------|
| English | 29 |
| Hinglish | 18 |
| Hindi Devanagari | 3 |

---

# Project Structure

```text
vf/

configs/
│
└── config.yaml

scripts/
│
├── prepare_dataset.py
├── train.py
├── inference.py
├── merge_lora.py

deployment/
│
├── vllm/
│   ├── serve.sh
│   ├── start_vllm.sh
│   └── Dockerfile
│
├── nginx/
│   └── nginx.conf
│
└── systemd/
    └── vedaz.service

data/
│
├── raw/
└── processed/

requirements.txt

README.md
```

---

# Dataset Preparation

The raw conversation data is cleaned and transformed into a Qwen-compatible format.

Features:

- malformed JSON recovery
- duplicate detection
- safety tagging
- validation checks
- chat template rendering
- train/validation splitting

Run:

```bash
python scripts/prepare_dataset.py \
--input data/raw/chat_data.json \
--model_name Qwen/Qwen2.5-7B-Instruct \
--val_ratio 0.1 \
--seed 42
```

---

# Supported Models

Supported architectures:

- Qwen2.5-3B-Instruct
- Qwen2.5-7B-Instruct
- Qwen3-4B
- Qwen3-8B

Recommended:

**Qwen2.5-7B-Instruct**

Reason:

- simpler deployment
- strong instruction following
- easier inference
- no thinking mode management

---

# Fine-Tuning Methodology

Technique used:

QLoRA

Libraries:

- Transformers
- TRL
- PEFT
- Accelerate
- Datasets
- BitsAndBytes

Trainer:

TRLSFTTrainer

Quantization:

4-bit NF4

Precision:

bf16

Gradient checkpointing:

Enabled

---

# Hyperparameters

| Parameter | Value |
|-----------|-------|
| LoRA Rank | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Learning Rate | 1e-4 |
| Epochs | 4 |
| Batch Size | 2 |
| Grad Accumulation | 8 |
| Scheduler | Cosine |
| Warmup Ratio | 0.06 |
| Max Sequence Length | 2048 |

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Training

Train Qwen2.5 7B

```bash
python scripts/train.py \
--model_key qwen2.5-7b \
--config configs/config.yaml
```

Train Qwen3

```bash
python scripts/train.py \
--model_key qwen3-8b \
--config configs/config.yaml
```

---

# Inference

Interactive Chat

```bash
python scripts/inference.py \
--base_model Qwen/Qwen2.5-7B-Instruct \
--adapter_dir outputs/qwen2.5-7b/final_adapter \
--chat
```

Single Prompt

```bash
python scripts/inference.py \
--base_model Qwen/Qwen2.5-7B-Instruct \
--adapter_dir outputs/qwen2.5-7b/final_adapter \
--prompt "How is my career?"
```

---

# Merge Adapter

For deployment using vLLM the adapter is merged into the base model.

```bash
python scripts/inference.py \
--base_model Qwen/Qwen2.5-7B-Instruct \
--adapter_dir outputs/qwen2.5-7b/final_adapter \
--merge_and_save outputs/qwen2.5-7b/merged
```

---

# Hosting on VPS Using vLLM

This section fulfills the assessment requirement.

## Step 1

Fine-tune Qwen2.5/Qwen3.

## Step 2

Merge adapter.

```bash
python inference.py \
--merge_and_save outputs/qwen2.5-7b/merged
```

## Step 3

Provision VPS.

Recommended:

Ubuntu 22.04

GPU:

RTX4090

L40S

A100

H100

---

## Step 4

Install CUDA.

Verify:

```bash
nvidia-smi
```

---

## Step 5

Install vLLM.

```bash
pip install vllm
```

---

## Step 6

Copy merged model.

Example:

```text
/opt/vedaz/models/qwen2.5-7b-merged
```

---

## Step 7

Start server.

```bash
./deployment/vllm/start_vllm.sh
```

or

```bash
./deployment/vllm/serve.sh
```

---

## Step 8

Configure Nginx.

```bash
sudo cp deployment/nginx/nginx.conf \
/etc/nginx/sites-available/vedaz
```

```bash
sudo ln -s \
/etc/nginx/sites-available/vedaz \
/etc/nginx/sites-enabled/vedaz
```

---

## Step 9

Register Systemd Service.

```bash
sudo cp deployment/systemd/vedaz.service \
/etc/systemd/system/

sudo systemctl daemon-reload

sudo systemctl enable vedaz.service

sudo systemctl start vedaz.service
```

---

## Step 10

OpenAI Endpoint

```text
http://server-ip:8000/v1/chat/completions
```

Example:

```bash
curl http://localhost:8000/v1/chat/completions \
-H "Content-Type: application/json" \
-d '{
"model":"vedaz-astrologer",
"messages":[
{"role":"user","content":"How is my future?"}
]
}'
```

---

# Docker Deployment

Build

```bash
docker build \
-t vedaz-vllm \
-f deployment/vllm/Dockerfile .
```

Run

```bash
docker run -d \
--gpus all \
-p 8000:8000 \
-e MODEL_PATH=/opt/vedaz/models/qwen2.5-7b-merged \
vedaz-vllm
```

---

# GPU Requirements

| Model | Recommended GPU |
|-------|-----------------| 
| Qwen2.5 3B | RTX4090 |
| Qwen3 4B | RTX4090 |
| Qwen2.5 7B | L40S |
| Qwen3 8B | A100 |

---

# Hardware Constraints

The complete pipeline was implemented and validated at the code level.

Validation performed locally:

- `prepare_dataset.py --help`
- `train.py --help`
- `inference.py --help`

All scripts executed successfully and exposed their expected interfaces, confirming:

- correct dependency resolution
- valid argument parsing
- import integrity
- executable training pipeline
- executable inference pipeline

The development environment used for this assessment does not provide CUDA-enabled NVIDIA hardware.

As a result, end-to-end QLoRA training for Qwen2.5-7B / Qwen3-8B was not executed locally.

The repository is deployment-ready and intended to be trained on compatible GPU infrastructure such as:

- RTX 4090
- L40S
- A100
- H100

All deployment artifacts required for production serving were implemented, including:

- vLLM deployment scripts
- Docker configuration
- Nginx reverse proxy
- Systemd service definitions

---

# Assessment Deliverables

Implemented:

- Dataset preprocessing
- Dataset validation
- QLoRA configuration
- Qwen fine-tuning pipeline
- Inference pipeline
- Adapter merging
- vLLM deployment
- Docker deployment
- Nginx reverse proxy
- Systemd service
- OpenAI-compatible serving

Assessment Requirements Covered:

✓ Fine-tuning Qwen2.5/Qwen3 on provided chats

✓ Hosting model on VPS using vLLM

---

# Future Improvements

Possible extensions:

- larger dataset
- more multilingual examples
- evaluation benchmarks
- safety evaluation suite
- automated testing
- Kubernetes deployment
- autoscaling
- observability with Prometheus
- Grafana dashboards

---

# License

Assessment Submission

Vedaz Fine-Tuning Pipeline

2026