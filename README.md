# Federated Learning from Scratch: Non-IID Data and Homomorphic Encryption

A from-scratch implementation of **Federated Averaging (FedAvg)** in PyTorch, with no federated learning library.
It studies two core problems of federated learning:

1. **Non-IID data:** how much accuracy is lost when each client sees only part of the classes?
2. **Privacy:** what does it cost to aggregate client updates under **homomorphic encryption (CKKS)**, so the server never sees them?

All experiments use MNIST, 5 clients, and a small 2-layer network (101,770 weights), and run on a laptop CPU.

---

## Results at a glance

| Experiment | Setting | Global accuracy |
|---|---|---|
| Centralized baseline | All data in one place, 3 epochs | 90.12% |
| FedAvg, IID | 5 clients, random mixed data, 10 rounds | 89.36% |
| FedAvg, non-IID | 5 clients, **2 digits each**, 10 rounds | **77.04%** |
| FedAvg, plain | IID, 5 rounds | 86.55% |
| FedAvg, **CKKS-encrypted** | IID, 5 rounds | **86.55%** |

**Cost of encryption (per round, 5 clients):**

| | Plain | Encrypted (CKKS) |
|---|---|---|
| Aggregation time | under 1 ms | 1.27 s |
| Message size per client | 0.41 MB | 8.29 MB (≈20×) |
| Server can read client weights? | Yes | No |

---

## Key findings

**1. FedAvg nearly matches centralized training on IID data.**
With data split randomly across 5 clients, FedAvg reached 89.4% vs 90.1% for centralized training, without the data ever leaving the clients.

![FedAvg with 5 clients](day2_fedavg.png)

**2. Non-IID data costs about 12% accuracy.**
When each client holds only 2 digits, each client's own model scores only ~20% on the full test set: it can only predict its own 2 digits, and it forgets the others every round (*client drift*).
Averaging still combines the clients' knowledge (77% globally), but learning is slower and plateaus far below the IID case.

![Data split](day3_data_split.png)
![IID vs non-IID](day3_iid_vs_noniid.png)

**3. Homomorphic encryption preserves accuracy but costs time and bandwidth.**
Using CKKS (via TenSEAL), each client encrypts its weights in 25 ciphertexts of 4,096 values.
The server sums them and multiplies by 1/N using only a **public** context (no secret key), so it computes the average without ever seeing any weights.
Accuracy was identical in every round, while aggregation became ~1.3 s per round and messages ~20× larger.

![Plain vs encrypted](day4_plain_vs_encrypted.png)

---

## Limitations and next steps

- **Single shared key:** all clients share one secret key. A client colluding with the server could decrypt others' updates. *Next: multi-key or threshold HE.*
- **No robustness:** encryption hides updates, so the server cannot detect poisoned updates. *Next: poisoning attacks and robust aggregation.*
- **Small model:** next, apply the same pipeline to **LoRA fine-tuning of a small LLM**, where only the adapter weights are encrypted.
- **Non-IID fixes:** compare FedAvg with FedProx or SCAFFOLD on the non-IID split.

---

## Files

| File | What it does |
|---|---|
| `day1_train_mnist.py` | Centralized training baseline (the training loop) |
| `day1_with_graphs.py` | The same, with learning curves and predictions plotted |
| `day2_fedavg.py` | FedAvg from scratch, 5 IID clients |
| `day3_noniid.py` | IID vs non-IID (2 digits per client) comparison |
| `day4_encrypted_fedavg.py` | CKKS-encrypted aggregation vs plain FedAvg |

## How to run

```bash
pip install -r requirements.txt
python day2_fedavg.py
python day3_noniid.py
python day4_encrypted_fedavg.py
```

MNIST downloads automatically on the first run. Each script takes about 3–10 minutes on a laptop CPU.

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017
- Phong et al., *Privacy-Preserving Deep Learning via Additively Homomorphic Encryption*, IEEE TIFS 2018
- Cheon et al., *Homomorphic Encryption for Arithmetic of Approximate Numbers* (CKKS), ASIACRYPT 2017
- TenSEAL library: https://github.com/OpenMined/TenSEAL
