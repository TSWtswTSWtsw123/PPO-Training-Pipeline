# PPO Training Pipeline

This project contains a 4-stage training pipeline for fine-tuning a large language model using Proximal Policy Optimization (PPO). The pipeline includes:

1.  **Continue Pretraining (PT)**
2.  **Supervised Fine-tuning (SFT)**
3.  **Reward Modeling (RM)**
4.  **Reinforcement Learning (PPO)**

## Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Pipeline Stages

### Stage 1: Continue Pretraining (PT)

This stage is optional. It involves further pre-training the model on a large domain-specific text corpus to adapt it to the data distribution.

-   **Script:** `pretraining.py`
-   **Data:** `data/pretrain/`
-   **Run:** `bash run_pt.sh`

After training, merge the LoRA adapter with the base model:

```bash
python merge_peft_adapter.py --base_model <base_model_name> --lora_model outputs-pt-v1 --output_dir merged-pt/
```

### Stage 2: Supervised Fine-tuning (SFT)

In this stage, the model is fine-tuned on a dataset of instructions to align it with user intent and inject domain knowledge.

-   **Script:** `supervised_finetuning.py`
-   **Data:** `data/finetune/`
-   **Run:** `bash run_sft.sh`

After training, merge the LoRA adapter with the base model:

```bash
python merge_peft_adapter.py --base_model merged-pt --lora_model outputs-sft-v1 --output_dir merged-sft/
```

### Stage 3: Reward Modeling (RM)

A reward model is trained on a dataset of human preferences to learn a reward function that aligns with the "HHH" (helpful, honest, harmless) principles.

-   **Script:** `reward_modeling.py`
-   **Data:** `data/reward/`
-   **Run:** `bash run_rm.sh`

After training, merge the LoRA adapter with the base model:

```bash
python merge_peft_adapter.py --base_model merged-sft --lora_model outputs-rm-v1 --output_dir merged-rm/
```

### Stage 4: Reinforcement Learning (PPO)

The SFT model is trained using reinforcement learning with the reward model as a guide. The model's policy is updated to generate higher-quality text that is more aligned with human preferences.

-   **Script:** `ppo_training.py`
-   **Data:** `data/finetune/` (can reuse SFT data)
-   **Run:** `bash run_ppo.sh`

## Inference

To test the final model, run the inference script:

```bash
python inference.py --base_model outputs-ppo-v1
```
