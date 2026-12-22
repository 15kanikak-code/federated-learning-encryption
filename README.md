# Privacy-Preserving Federated Fine-Tuning of an LLM with Homomorphic Encryption

Five clients jointly fine-tune a large language model (**Qwen2.5-0.5B**) **without sharing their data**,
and the server that combines their updates **cannot read those updates**, because they are encrypted with
**CKKS homomorphic encryption**.

The project is built from scratch in PyTorch, step by step: from Federated Averaging (FedAvg) on MNIST,
to federated **LoRA** fine-tuning of an LLM, to **encrypted** aggregation of the LoRA updates.

![Architecture](architecture.png)

---

## Why this matters

Hospitals, banks and companies want to train AI on sensitive data they are not allowed to share.
**Federated learning** keeps the data where it is and shares only model updates.
But updates can still leak information about the data, so here the updates are also **encrypted**:
the server averages them blindly, using only a public key.

**LoRA** is what makes this practical for an LLM: clients train and share only **0.11%** of the weights
(2.2 MB instead of ~2 GB), so encrypting them is cheap.

---

## Results at a glance (LLM: Qwen2.5-0.5B on AG News, 4 topics, 5 clients)

| Experiment | Test accuracy |
|---|---|
| Before fine-tuning | 22.0% |
| Centralized LoRA fine-tuning (all data in one place) | **85.8%** |
| Federated LoRA, IID data, 3 rounds | **81.8%** |
| Federated LoRA, extreme non-IID (1 topic per client), 3 rounds | **33.0%** |
| Federated LoRA, plain aggregation, 3 rounds | 82.0% |
| Federated LoRA, **CKKS-encrypted** aggregation, 3 rounds | **82.2%** |

**Cost of encryption (per round, 5 clients):**

| | Plain | Encrypted (CKKS) |
|---|---|---|
| Aggregation time | 0.008 s | 6.66 s (≈4% of a 150 s training round) |
| Message size per client | 2.2 MB | 44.1 MB (≈20×) |
| Max error vs exact average | 0 | 1.2 × 10⁻⁴ |
| Server can read client updates? | Yes | **No** |

---

## Key findings

**1. LoRA makes LLM fine-tuning cheap enough for federated learning.**
Training only 544,256 of 494M weights (0.11%) took accuracy from 22% to 85.8% in 87 seconds on one T4 GPU.
Each client sends 2.2 MB instead of ~2 GB: **908× less data**.

![LoRA fine-tuning](day5_lora_finetune.png)

**2. Federated LoRA nearly matches centralized training on IID data.**
With 400 private headlines per client, the global model reached 81.8% after 3 rounds (vs 85.8% centralized),
and it beat every individual client in each round. The curve was still rising, so more rounds should close the gap.

**3. Extreme non-IID data almost breaks plain FedAvg.**
When each client holds only one topic, each client's own model scores ~25%: it learns to always predict its own topic.
Averaging these one-sided models reached only 33%, a **48.8-point drop** from IID
(much larger than the 12-point drop seen on MNIST with 2 classes per client).
This motivates drift-reducing methods such as FedProx or SCAFFOLD.

![Federated LoRA](day6_federated_lora.png)

**4. Homomorphic encryption keeps accuracy and costs little time, but more bandwidth.**
Each client encrypts its LoRA update into 133 CKKS ciphertexts. The server, holding only a public context,
sums them and multiplies by 1/N. Accuracy was unchanged (82.0% vs 82.2%; the difference is CKKS rounding noise),
aggregation took 6.7 s per round, and messages grew 20×.

![Encrypted federated LoRA](day7_encrypted_federated_lora.png)

---

## Foundation: FedAvg from scratch on MNIST

Before the LLM, the same ideas were built and tested on MNIST with a small network (101,770 weights), on a laptop CPU.

| Experiment | Global accuracy |
|---|---|
| Centralized baseline (3 epochs) | 90.12% |
| FedAvg, IID, 5 clients, 10 rounds | 89.36% |
| FedAvg, non-IID (2 digits per client), 10 rounds | 77.04% |
| FedAvg, plain vs CKKS-encrypted, 5 rounds | 86.55% vs 86.55% |

![FedAvg](day2_fedavg.png)
![Non-IID data split](day3_data_split.png)
![IID vs non-IID](day3_iid_vs_noniid.png)
![Plain vs encrypted](day4_plain_vs_encrypted.png)

---

## Limitations and next steps

- **Single shared secret key:** all clients share one CKKS key, so a client colluding with the server could decrypt others' updates. *Next: multi-key or threshold HE.*
- **Bandwidth:** encrypted messages are ~20× larger. *Next: quantize or pack LoRA updates before encryption.*
- **Non-IID failure:** plain FedAvg collapses under extreme label skew. *Next: FedProx, fewer local steps, and realistic (milder) skew.*
- **No defence against poisoning:** encryption hides updates, so the server cannot inspect them for malicious clients. *Next: robust aggregation under encryption.*
- **Next application:** routing bank customer complaints across 5 banks, with federated RAG and a web demo.

---

## Files

| File | What it does | Runs on |
|---|---|---|
| `day1_train_mnist.py`, `day1_with_graphs.py` | Centralized training baseline | Laptop CPU |
| `day2_fedavg.py` | FedAvg from scratch, 5 IID clients | Laptop CPU |
| `day3_noniid.py` | IID vs non-IID comparison | Laptop CPU |
| `day4_encrypted_fedavg.py` | CKKS-encrypted vs plain FedAvg | Laptop CPU |
| `day5_lora_finetune.ipynb` | LoRA fine-tuning of Qwen2.5-0.5B | Kaggle GPU (T4) |
| `day6_federated_lora.ipynb` | Federated LoRA, IID vs non-IID | Kaggle GPU (T4) |
| `day7_encrypted_federated_lora.ipynb` | CKKS-encrypted federated LoRA | Kaggle GPU (T4) |

## How to run

**MNIST scripts (laptop):**
```bash
pip install -r requirements.txt
python day2_fedavg.py
```

**LLM notebooks:** open them on Kaggle (File → Import Notebook), set *Accelerator = GPU T4* and *Internet = On*, then *Run all*.

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Phong et al., *Privacy-Preserving Deep Learning via Additively Homomorphic Encryption*, IEEE TIFS 2018
- Cheon et al., *Homomorphic Encryption for Arithmetic of Approximate Numbers* (CKKS), ASIACRYPT 2017
- Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020
- TenSEAL: https://github.com/OpenMined/TenSEAL
