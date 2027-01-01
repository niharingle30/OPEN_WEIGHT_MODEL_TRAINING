# Qwen 2.5 Fine-Tuning — From 0% to 83.33% Factual Recall

Fine-tuning an open-weight language model on a private, synthetic company knowledge base using **Supervised Fine-Tuning (SFT), NF4 QLoRA and PyTorch**.

The project demonstrates how Qwen can acquire company-specific information from a PDF and answer questions without receiving document context at inference time. It compares a two-epoch CPU SFT run against a five-epoch GPU SFT run on Google Colab.

**Model:** `Qwen/Qwen2.5-3B-Instruct` · **Dataset:** Wayne Enterprises synthetic knowledge PDF · **Best measured result:** 5/6 correct (83.33%).

> This is a learning project and a factual-recall proof of concept, not a production-ready knowledge system. All Wayne Enterprises policies and products in the PDF are invented for the experiment.

## 1. Results at a glance

| Experiment | Training method | Hardware | Examples per epoch | Epochs | Optimizer updates | Exact-match accuracy |
|---|---|---|---:|---:|---:|---:|
| Original Qwen | No fine-tuning | Local CPU | — | 0 | 0 | **0.00% (0/6)** |
| V3 | SFT + NF4 QLoRA | Local CPU | 48 Q&A pairs | 2 | 96 | **33.33% (2/6)** |
| V3 Colab | SFT + NF4 QLoRA | NVIDIA Tesla T4 | 48 Q&A pairs | 5 | 240 | **83.33% (5/6)** |

```text
Six-question factual-recall benchmark
Original Qwen      0.00%  |                            | 0/6
V3 CPU SFT        33.33%  |█████████                   | 2/6
V3 Colab GPU SFT  83.33%  |███████████████████████     | 5/6
```

- **+83.33 percentage points** against the original CPU baseline.
- **+50.00 percentage points** against the two-epoch CPU SFT result.
- Five of six synthetic facts were recalled correctly with no PDF context provided.
- Increasing training from **2 to 5 epochs** increased exposure to each Q&A pair from two to five times and optimizer updates from **96 to 240** (2.5× more updates). The measured accuracy rose from **33.33% to 83.33%**.

### Why increasing epochs helped

With 48 training examples, batch size 1 and gradient accumulation 1, each epoch performs 48 optimizer updates. The five-epoch experiment provided 144 more updates than the two-epoch experiment. Repeated exposure to the same question-answer pairs likely strengthened the learned associations. Three additional benchmark answers became correct: paid annual leave, the incident assistant name, and the compute platform name. The learning-budget question remained incorrect.

These are independent experiments starting from the same pretrained model; the five-epoch adapter was not initialized from the two-epoch adapter. The improvement coincided with more epochs and a change from CPU FP32 to CUDA FP16 quantized computation. It cannot be attributed to epochs or GPU alone without controlled comparisons. Additional epochs may eventually reduce generalization, so the best epoch count should be selected using separate validation data.

## 2. Experiment progression

```mermaid
flowchart TD
    B["Original Qwen 2.5 3B Instruct<br/>CPU benchmark: 0/6 (0%)"]
    P["Wayne Enterprises PDF<br/>4 pages, 24 synthetic facts"]
    P --> Q["Extract 48 Q&A pairs<br/>Assistant-only labels"]
    B --> S2["V3: Fresh SFT adapter<br/>CPU FP32"]
    Q --> S2
    S2 --> T2["2 epochs, 96 updates"]
    T2 --> R2["CPU SFT adapter<br/>2/6 (33.33%)"]
    B --> S5["V3 Colab: Fresh SFT adapter<br/>T4 GPU, NF4 FP16 compute"]
    Q --> S5
    S5 --> T5["5 epochs, 240 updates"]
    T5 --> R5["GPU SFT adapter<br/>5/6 (83.33%)"]
    classDef base fill:#e2e8f0,stroke:#64748b,color:#172033;
    classDef train fill:#dbeafe,stroke:#2563eb,color:#172033;
    classDef mid fill:#fef3c7,stroke:#d97706,color:#172033;
    classDef high fill:#dcfce7,stroke:#15803d,color:#172033;
    class B,P,Q base;
    class S2,T2,S5,T5 train;
    class R2 mid;
    class R5 high;
```

## 3. Training data and approach

The PDF contains 24 factual blocks, each with two question variants and one reference answer. PyPDF extracts the selectable text; no separate LLM generates the question-answer pairs.

- **SFT (V3):** Extract 48 unique question-answer pairs, apply Qwen's native chat template, mask system/user prompt labels with `-100`, and calculate loss only on assistant response targets (including end-of-response). This aligns optimization with the desired question-answering behavior.
- **Answer formatting:** By default, 42 examples retain complete answers and six examples use short numerical or product-name targets extracted from the PDF with corresponding answer-format instructions. `--verbatim-answers` keeps all 48 original pairs unchanged.

### Illustration: an original fact and its training representation

```text
FACT 01
Q: How many annual leave days does Wayne Enterprises provide?
Q: What is Wayne Enterprises's yearly paid leave allowance?
A: Wayne Enterprises provides 27 paid annual leave days per calendar year.
```

For SFT, the system and user messages provide input context, but only the assistant answer and end-of-response tokens contribute directly to the causal LM loss.

```mermaid
flowchart LR
    A["PDF fact block"] --> B["Q and A pairs"]
    B --> C["Qwen chat template"]
    C --> D["System + user prompt<br/>Labels = -100"]
    C --> E["Assistant response + EOS<br/>Labels = token IDs"]
    D --> F["Model forward pass<br/>Full sequence is visible"]
    E --> F
    F --> G["Cross-entropy loss on<br/>assistant targets only"]
    G --> H["Backpropagation"]
    H --> I["AdamW updates<br/>LoRA adapter only"]
    style D fill:#e2e8f0,stroke:#64748b,color:#172033
    style E fill:#dcfce7,stroke:#15803d,color:#172033
    style I fill:#dcfce7,stroke:#15803d,color:#172033
```

### Why SFT is aligned with factual question answering

SFT explicitly teaches the model how to answer a question based on its ground-truth response. With a small synthetic knowledge base, this matches the evaluation task. Training loss alone is not factual accuracy: e.g., a model can predict most words correctly while producing the wrong numerical value.

## 4. Model architecture and NF4 QLoRA

The Hugging Face base model is Qwen 2.5 3B Instruct (approximately 3.1B parameters), not the Ollama GGUF copy. Its checkpoint is downloaded on the first use and cached locally within each environment.

```mermaid
flowchart TD
    X["Input tokens"] --> F["Frozen original weight matrix W<br/>NF4 quantized linear weights"]
    X --> L1["Trainable LoRA matrix A<br/>Rank 8"]
    L1 --> L2["Trainable LoRA matrix B"]
    F --> ADD["Combine base output and<br/>scaled LoRA contribution"]
    L2 --> ADD
    ADD --> O["Layer output / next-token logits"]
    O --> LOSS["Assistant-only training loss"]
    LOSS -.->|"Gradient updates"| L1
    LOSS -.->|"Gradient updates"| L2
    style F fill:#e2e8f0,stroke:#64748b,color:#172033
    style L1 fill:#dcfce7,stroke:#15803d,color:#172033
    style L2 fill:#dcfce7,stroke:#15803d,color:#172033
```

Conceptually, a LoRA-augmented linear layer computes

`y = Wx + (alpha / rank) * B(Ax)`

Only the adapter matrices are trained. The frozen base model is not overwritten, and quantization reduces the storage of supported linear-layer weights. Not every model parameter is stored in 4 bits.

### Training configuration

| Hyperparameter | V3 SFT CPU | V3 SFT Colab |
|---|---|---|
| Model | Qwen 2.5 3B Instruct | Qwen 2.5 3B Instruct |
| Base quantization | 4-bit NF4 | 4-bit NF4 |
| Quantized linear compute dtype | FP32 | FP16 |
| LoRA rank / alpha | 8 / 16 | 8 / 16 |
| LoRA dropout | 0.05 | 0.05 |
| Target modules | All supported linear layers | All supported linear layers |
| Learning rate | 2e-4 | 2e-4 |
| Optimizer | AdamW | AdamW |
| Max gradient norm | 1.0 | 1.0 |
| Batch / grad accumulation | 1 / 1 | 1 / 1 |
| Max sequence length | 256 tokens | 256 tokens |
| Epochs in measured run | 2 | 5 |
| Double quantization | Disabled | Disabled |
| Gradient scaling | No | CUDA FP16 loss scaling |

The Colab version detects CUDA automatically, places input and inference tensors on the model device, and uses FP16 compute for quantized linear layers. Unquantized model and trainable adapter parameters are kept in FP32 for stability. It verifies 252 initialized 4-bit linear layers on the requested device.

Measured local CPU training time: SFT 96 updates took 35.1 minutes (excluding loading/evaluation). The GPU run was reported to be substantially faster, but its total training duration was not supplied, so no GPU speedup figure is claimed.

## 5. Exact benchmark results

Evaluation sends only the question and a short-answer format instruction to the model. The expected value is used only for scoring, not included in the inference prompt. Generation uses greedy decoding and normalized exact match (case, commas and trailing periods are normalized).

| Benchmark fact | Expected | Original Qwen | V3 SFT CPU, 2 epochs | V3 SFT GPU, 5 epochs |
|---|---|---|---|---|
| Paid annual leave days | 27 | Unknown | 37 | **27 ✓** |
| Notice period (calendar days) | 53 | 5 | **53 ✓** | **53 ✓** |
| Annual learning budget (INR) | 38500 | Not provided | 1300000000 | 380000000 |
| Incident resolution assistant | QuartzMender | Clint Barton | LumenMender | **QuartzMender ✓** |
| Compute orchestration platform | NebulaQuill | Wayne Robotics Platform | QuartzMender | **NebulaQuill ✓** |
| Scaling evaluation interval (seconds) | 43 | Unknown | **43 ✓** | **43 ✓** |
| **Correct answers** | **6** | **0/6** | **2/6** | **5/6** |
| **Accuracy** | | **0.00%** | **33.33%** | **83.33%** |

The remaining error in the best adapter is the annual learning budget (expected INR 38,500, predicted 380,000,000). Fine-tuning is not a database lookup and does not guarantee exact knowledge retrieval.

The original baseline is from the local CPU run. The SFT evaluations did not have a saved matching V3 baseline in their respective reports (as indicated by the console output). The table compares recorded benchmark results across runs, not paired same-device V3 reports. Re-run the original model baseline with the matching V3 script and device if a strict before/after comparison is required.

## 6. Project structure

```text
OPEN_WEIGHT_MODEL_TRAINING/
├── README.md
├── requirements.txt
├── Wayne_Enterprises_Company_Knowledge.pdf
├── train_pdf_qlora_experiment_v3.py       # SFT, CPU
├── train_pdf_qlora_experiment_v3_colab.py # SFT, automatic CPU/CUDA
├── qwen-sft-adapter/                    # V3 CPU SFT adapter
├── qwen-sft-adapter-colab/              # V3 GPU SFT adapter
├── sft_accuracy_results.json           # V3 CPU report
└── sft_colab_accuracy_results.json     # V3 Colab report
```

The structure describes the scripts and outputs across both local Windows and Colab; the GPU output exists in Colab until downloaded. The optional interactive experiment mode also writes `sft_before_after_results.json` or `sft_colab_before_after_results.json`, depending on the script.

Typical adapter contents include `adapter_model.safetensors`, `adapter_config.json`, tokenizer files and (SFT versions) `sft_training_metadata.json`. The safetensors file contains trainable LoRA weights, not a full copy of Qwen or an explicit question-answer database.

## 7. Reproduce the CPU experiments (Windows / PowerShell)

Local setup: Windows x86-64, 8 CPU cores, 16 GB RAM (15.7 GB usable), Python 3.12, PyTorch CPU 2.8.0. An AVX2-capable CPU was targeted; RAM availability matters.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The original CPU requirements:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.8.0+cpu
transformers==4.57.3
peft==0.18.0
accelerate==1.12.0
bitsandbytes==0.49.2
pypdf==5.7.0
```

### V3 — SFT (two epochs)

```powershell
python train_pdf_qlora_experiment_v3.py --inspect-data
python train_pdf_qlora_experiment_v3.py --base-chat --eval-only
python train_pdf_qlora_experiment_v3.py --smoke-test
python train_pdf_qlora_experiment_v3.py --train-only --epochs 2
python train_pdf_qlora_experiment_v3.py --chat --eval-only
```

Use a different `--output` and `--accuracy-results` for repeat experiments to preserve existing adapters and reports. If the default SFT output directory already exists, training refuses to overwrite it. For chat or evaluation, supply the same output path used during training.

## 8. Reproduce the Colab T4 GPU experiment (five epochs)

Select **Runtime → Change runtime type → T4 GPU**. The Colab script must actually select CUDA; merely enabling a GPU runtime does not change the original CPU-only scripts.

```python
import torch
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

Do not install the Windows CPU build of PyTorch in the GPU runtime. Use the CUDA-enabled PyTorch supplied by Colab. The successful run reported Python 3.13 and PyTorch `2.14.1+cu130`.

Install the pinned experiment libraries in the Colab notebook:

```python
%pip install transformers==4.57.3 peft==0.18.0 accelerate==1.12.0 bitsandbytes==0.49.2 pypdf==5.7.0 huggingface-hub==0.36.2
```

If the runtime has unrelated packages requiring newer Hugging Face Hub versions, isolate the experiment or remove only packages not needed in that session; restart the session after dependency changes. The pinned library versions are the project configuration, not a guarantee of compatibility with all future Colab images.

Upload the Python file and PDF to the same folder (normally `/content`). The script accepts the original PDF name and the uploaded duplicate filename with `(1)`. Use `--pdf PATH` for another path to the same structured corpus.

```python
!python train_pdf_qlora_experiment_v3_colab.py --inspect-data
!python train_pdf_qlora_experiment_v3_colab.py --smoke-test --device cuda
!python train_pdf_qlora_experiment_v3_colab.py --base-chat --eval-only --device cuda
!python train_pdf_qlora_experiment_v3_colab.py --train-only --epochs 5 --device cuda
!python train_pdf_qlora_experiment_v3_colab.py --chat --eval-only --device cuda
```

For interactive use in Colab, run in a separate notebook cell:

```python
%run train_pdf_qlora_experiment_v3_colab.py --chat --skip-eval --device cuda
```

Use `--device cuda` to fail if CUDA is absent; `--device auto` selects CPU/GPU automatically. The script logs the selected GPU and quantized layer placement. The smoke test performs one forward/backward/optimizer step but saves no adapter.

### Save the trained GPU adapter before the runtime ends

```python
!zip -r qwen-sft-adapter-colab.zip qwen-sft-adapter-colab
from google.colab import files
files.download("qwen-sft-adapter-colab.zip")
files.download("sft_colab_accuracy_results.json")
```

Colab storage is temporary. Download the adapter and evaluation report or save to a persistent location. The original HF model cache is separate from both the adapter and the virtual environment.

## 9. Inference without RAG

```mermaid
flowchart LR
    U["User question"] --> T["Qwen tokenizer<br/>System + user chat template"]
    T --> M["Qwen model<br/>Frozen NF4 base weights"]
    A["Saved LoRA adapter<br/>Learned weight adjustments"] --> M
    M --> G["Greedy token generation"]
    G --> R["Streamed response"]
    style A fill:#dcfce7,stroke:#15803d,color:#172033
```

No PDF is injected into the inference prompt. No RAG retriever, embedding model, vector database or external LLM inference API is called. The base model is loaded from the Hugging Face cache and the saved adapter is attached with PEFT.

The current trainer implements the loop explicitly using PyTorch: tokenize → forward pass → loss → backpropagation → gradient clipping → AdamW update. It does not use TRL's `SFTTrainer`.

## 10. References

- [Hugging Face model — Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Hugging Face PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- [BitsAndBytes documentation](https://huggingface.co/docs/bitsandbytes/)
- [PyTorch](https://pytorch.org/)

Results in this README are taken from the recorded experiment logs; the GPU and CPU training were executed by the project user. This README update does not represent a new model training or evaluation run.
