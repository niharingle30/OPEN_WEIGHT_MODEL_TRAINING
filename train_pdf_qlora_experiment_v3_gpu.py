"""CPU/CUDA NF4 QLoRA + supervised fine-tuning (SFT) on Wayne Enterprises PDF Q&A.

Uses 48 PDF question-answer pairs, with assistant-only causal LM loss.
Starts from the original Qwen checkpoint, never the V2 CPT adapter.

Examples:
    python train_pdf_qlora_experiment_v3_colab.py
    python train_pdf_qlora_experiment_v3_colab.py --inspect-data
    python train_pdf_qlora_experiment_v3_colab.py --base-chat
    python train_pdf_qlora_experiment_v3_colab.py --train-only
    python train_pdf_qlora_experiment_v3_colab.py --smoke-test
    python train_pdf_qlora_experiment_v3_colab.py --chat
"""
import argparse
import gc
import copy
import json
import math
import random
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_PDF = HERE / "Wayne_Enterprises_Company_Knowledge.pdf"
DEFAULT_OUTPUT = HERE / "qwen-sft-adapter-colab"
DEFAULT_RESULTS = HERE / "sft_colab_before_after_results.json"
DEFAULT_ACCURACY_RESULTS = HERE / "sft_colab_accuracy_results.json"
SYSTEM_PROMPT = "Answer concisely. If unknown, say so."
EVAL_MAX_NEW_TOKENS = 16
SFT_MARKER = "sft_training_metadata.json"
BENCHMARK_ID = "wayne-enterprises-six-facts-v1"

# Ground truth below is used only for scoring, never in the question prompt.
# All values are synthetic facts in the Wayne Enterprises training PDF.
EVALUATION_DATASET = [
    {"question": "How many paid annual leave days does Wayne Enterprises provide? Answer with only the number.", "expected": "27"},
    {"question": "What is the notice period at Wayne Enterprises in calendar days? Answer with only the number.", "expected": "53"},
    {"question": "What is the annual learning budget at Wayne Enterprises in INR? Answer with only the number.", "expected": "38500"},
    {"question": "What is the name of the incident resolution assistant at Wayne Enterprises? Answer with only the product name.", "expected": "QuartzMender"},
    {"question": "What is the compute orchestration platform at Wayne Enterprises? Answer with only the product name.", "expected": "NebulaQuill"},
    {"question": "How often does NebulaQuill evaluate scaling, in seconds? Answer with only the number.", "expected": "43"},
]


def resolve_pdf(pdf):
    """Accept the original filename or the uploaded Windows duplicate name."""
    if pdf == DEFAULT_PDF and not pdf.is_file():
        duplicate = HERE / "Wayne_Enterprises_Company_Knowledge(1).pdf"
        if duplicate.is_file():
            return duplicate
    return pdf


def extract_qa_pairs(pdf):
    """Extract two Q: lines and one shared A: per FACT block, no LLM/RAG."""
    from pypdf import PdfReader

    pdf = resolve_pdf(pdf)
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf}. Use --pdf PATH.")
    facts = []
    reader = PdfReader(str(pdf))
    for page in reader.pages:
        fact = None
        active = None
        for original in (page.extract_text() or "").splitlines():
            line = " ".join(original.split())
            if not line:
                continue
            match = re.fullmatch(r"FACT\s+(\d+)", line)
            if match:
                fact = {"fact_id": int(match.group(1)), "questions": [], "answer": ""}
                facts.append(fact)
                active = None
            elif line.startswith("Version ") or re.fullmatch(r"\d+\s*/\s*\d+", line):
                fact = active = None
            elif fact is not None:
                if line.startswith("Q:"):
                    if fact["answer"]:
                        raise ValueError(f"Unexpected question after answer: fact {fact['fact_id']}")
                    fact["questions"].append(line[2:].strip())
                    active = "question"
                elif line.startswith("A:"):
                    if active == "answer" or fact["answer"]:
                        raise ValueError(f"Duplicate answer: fact {fact['fact_id']}")
                    fact["answer"] = line[2:].strip()
                    active = "answer"
                elif active == "question":
                    fact["questions"][-1] += " " + line
                elif active == "answer":
                    fact["answer"] += " " + line

    if [f["fact_id"] for f in facts] != list(range(1, 25)):
        raise ValueError("Expected exactly FACT 01 through FACT 24 in the Wayne PDF. "
                         "Verify the file and that it has selectable text.")
    pairs = []
    for fact in facts:
        if len(fact["questions"]) != 2 or not all(q.strip() for q in fact["questions"]) or not fact["answer"].strip():
            raise ValueError(f"Expected two questions and one answer in FACT {fact['fact_id']:02d}")
        for variant, question in enumerate(fact["questions"], 1):
            pairs.append({"fact_id": fact["fact_id"], "variant": variant,
                          "question": question.strip(), "answer": fact["answer"].strip()})
    if len(pairs) != 48 or len({p["question"].casefold() for p in pairs}) != 48:
        raise ValueError("Expected 48 unique PDF questions.")
    return pairs, len(reader.pages)


# Keep one original full-sentence answer per fact. For the other question
# variant of the six benchmark topics, teach the requested concise format.
# Values are extracted from the PDF answer, not taken from evaluation labels.
SHORT_FORMATS = {
    1: (r"\b([\d,]+) paid annual leave days", "number"),
    3: (r"INR\s+([\d,]+)", "number"),
    6: (r"\b([\d,]+) calendar days", "number"),
    7: (r"named\s+([A-Za-z]+)", "product name"),
    8: (r"named\s+([A-Za-z]+)", "product name"),
    13: (r"every\s+(\d+) seconds", "number"),
}


def make_training_pairs(pairs, verbatim_answers=False):
    result = []
    for pair in pairs:
        sample = dict(pair)
        if not verbatim_answers and pair["variant"] == 2 and pair["fact_id"] in SHORT_FORMATS:
            pattern, kind = SHORT_FORMATS[pair["fact_id"]]
            match = re.search(pattern, pair["answer"], re.IGNORECASE)
            if match is None:
                raise ValueError(f"Cannot extract short answer for FACT {pair['fact_id']:02d}")
            sample["question"] += f" Answer with only the {kind}."
            sample["answer"] = match.group(1)
            if kind == "number":
                sample["answer"] = sample["answer"].replace(",", "")
        result.append(sample)
    return result


def prompt_messages(question):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]


def make_examples(pairs, tokenizer, max_length):
    """Format using Qwen's native chat template; only assistant tokens incur loss."""
    examples = []
    for pair in pairs:
        messages = prompt_messages(pair["question"])
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True)
        input_ids = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": pair["answer"]}],
            tokenize=True, add_generation_prompt=False)
        if input_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Chat template prompt is not an exact prefix of the full conversation.")
        if len(input_ids) > max_length:
            raise ValueError(f"FACT {pair['fact_id']:02d} needs {len(input_ids)} tokens; "
                             f"increase --max-length (currently {max_length}).")
        if len(input_ids) <= len(prompt_ids):
            raise ValueError("Assistant response produced no training tokens.")
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in input_ids[len(prompt_ids):]:
            raise ValueError("Assistant response does not contain the model's EOS token.")
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
        # Supervise the assistant's EOS, but not template separators after it.
        if tokenizer.eos_token_id is not None:
            eos_index = input_ids.index(tokenizer.eos_token_id, len(prompt_ids))
            labels[eos_index + 1:] = [-100] * (len(input_ids) - eos_index - 1)
        examples.append({"input_ids": input_ids, "labels": labels,
                         "prompt_length": len(prompt_ids)})
    return examples


def inspect_data(args):
    pairs, page_count = extract_qa_pairs(args.pdf)
    training_pairs = make_training_pairs(pairs, args.verbatim_answers)
    print(f"PDF: {resolve_pdf(args.pdf)}")
    print(f"Pages: {page_count} | Facts: {len(pairs)//2} | Q&A pairs: {len(pairs)}")
    print(f"Full-answer examples: {sum(a == b for a, b in zip(pairs, training_pairs))}")
    for item in training_pairs:
        print(f"\nFACT {item['fact_id']:02d} / variant {item['variant']}")
        print("Q:", item["question"])
        print("A:", item["answer"])
    print(f"\nPlanned training: {len(pairs)} x {args.epochs} = {len(pairs)*args.epochs} updates.")
    print("No model loaded, no files written.")


def select_device(requested, torch):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Enable a GPU runtime in Colab.")
    return requested


def quantization_description(device):
    return "NF4, FP16 compute, CUDA" if device == "cuda" else "NF4, FP32 compute, CPU"


def load_base(model_id, device):
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    compute_dtype = torch.float16 if device == "cuda" else torch.float32
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        # Keep the same NF4 quantization settings as V3; only compute precision changes.
        bnb_4bit_use_double_quant=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=config,
        # Keep unquantized parameters in FP32 for stable adapter training.
        # The quantized linear operations use FP16 on GPU.
        dtype=torch.float32,
        device_map={"": 0 if device == "cuda" else "cpu"},
        low_cpu_mem_usage=True,
    )
    # Do not silently fall back to full-precision LoRA.
    quantized_layers = [layer for layer in model.modules()
                        if isinstance(layer, bnb.nn.Linear4bit)]
    if not quantized_layers or any(layer.weight.quant_state is None
                                  for layer in quantized_layers):
        raise RuntimeError("NF4 weights were not initialized. Check the selected BitsAndBytes backend.")
    if any(layer.weight.device.type != device for layer in quantized_layers):
        raise RuntimeError("NF4 layers are not on the requested device.")
    print(f"Verified {len(quantized_layers)} 4-bit linear layers on {device.upper()}.", flush=True)
    print(f"Quantization: {quantization_description(device)}", flush=True)
    return model


def answer(model, tokenizer, question, *, stream=True, max_new_tokens=48):
    import torch
    from transformers import TextStreamer

    model.eval()
    messages = prompt_messages(question)
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )

    inputs = inputs.to(model.get_input_embeddings().weight.device)

    # Greedy decoding for consistent before/after comparison.
    # Reset sampling-only defaults to avoid the ignored-flags warning.
    generation_config = copy.deepcopy(model.generation_config)
    generation_config.do_sample = False
    generation_config.temperature = 1.0
    generation_config.top_p = 1.0
    generation_config.top_k = 50

    # TextStreamer prints decoded text as tokens arrive. No second printing
    # of the entire response in the interactive chat loop.
    streamer = TextStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    ) if stream else None

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            generation_config=generation_config,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            streamer=streamer,
        )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True).strip()


def normalize(text):
    """Strict normalized exact match; commas and trailing periods are ignored."""
    return text.strip().casefold().replace(",", "").rstrip(".").strip()


def evaluate_accuracy(model, tokenizer, stage):
    """Run the same six recall questions, without supplying PDF or answers."""
    results = []
    stage_label = "BEFORE TRAINING" if stage == "before" else "AFTER TRAINING"
    print(f"\n=== {stage_label} EVALUATION (exact match) ===", flush=True)
    for index, item in enumerate(EVALUATION_DATASET, 1):
        question, expected = item["question"], item["expected"]
        print(f"\n[{index}/{len(EVALUATION_DATASET)}] {question}", flush=True)
        print("Predicted: ", end="", flush=True)
        predicted = answer(model, tokenizer, question, stream=True,
                           max_new_tokens=EVAL_MAX_NEW_TOKENS)
        correct = normalize(predicted) == normalize(expected)
        results.append({"question": question, "expected": expected,
                        "predicted": predicted, "correct": correct})
        print(f"Expected: {expected}")
        print("Result:", "CORRECT" if correct else "INCORRECT", flush=True)

    total = len(results)
    correct = sum(item["correct"] for item in results)
    accuracy = correct / total * 100
    print(f"\n{stage_label} Accuracy: {accuracy:.2f}% ({correct}/{total})", flush=True)
    return {"correct": correct, "total": total, "accuracy_percent": accuracy,
            "questions": results}


def save_accuracy(args, model_id, stage, score):
    """Persist accuracy across separate --base-chat and --chat invocations."""
    path = args.accuracy_results
    settings = {
        "benchmark_id": BENCHMARK_ID,
        "experiment": "v3-colab-sft",
        "adapter_output": str(args.output.resolve()),
        "model": model_id,
        "quantization": quantization_description(args.device),
        "decoding": "greedy",
        "evaluation_max_new_tokens": EVAL_MAX_NEW_TOKENS,
    }
    data = {**settings, "before": None, "after": None}
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(previous, dict) and all(previous.get(k) == v for k, v in settings.items()):
                data = previous
            else:
                print("Existing accuracy report uses different settings; "
                      "starting a fresh comparison.")
        except (OSError, ValueError):
            print("Existing accuracy report could not be read; starting a new report.")
    # Same benchmark/model/settings/output path; refreshing the base score
    # need not erase an existing after score.
    data[stage] = score
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Accuracy results saved: {path}", flush=True)

    if data.get("before") is not None and data.get("after") is not None:
        before = data["before"]["accuracy_percent"]
        after = data["after"]["accuracy_percent"]
        print("\n=== ACCURACY COMPARISON ===")
        print(f"Before training: {before:.2f}%")
        print(f"After training:  {after:.2f}%")
        print(f"Change:          {after-before:+.2f} percentage points", flush=True)
    elif stage == "after":
        print("No comparable V3 baseline found. Run --base-chat --eval-only before training for the next comparison.")


def run_evaluation(args, model, tokenizer, model_id, stage):
    if not args.skip_eval:
        score = evaluate_accuracy(model, tokenizer, stage)
        save_accuracy(args, model_id, stage, score)


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pairs, page_count = extract_qa_pairs(args.pdf)
    pairs = make_training_pairs(pairs, args.verbatim_answers)
    examples = make_examples(pairs, tokenizer, args.max_length)
    iterations = len(examples) * args.epochs
    if args.smoke_test:
        iterations = 1
    print(f"PDF pages: {page_count}")
    print(f"Training Q&A pairs: {len(examples)}")
    print(f"Sequence lengths: {min(len(e['input_ids']) for e in examples)}-"
          f"{max(len(e['input_ids']) for e in examples)} tokens")
    print(f"Example 1: {examples[0]['prompt_length']} masked prompt tokens; "
          f"{sum(x != -100 for x in examples[0]['labels'])} assistant target tokens")
    print("Loss: assistant response only (system/user labels = -100).")
    print(f"LoRA rank: {args.rank}; alpha: {2 * args.rank}; "
          f"dropout: 0.05; learning rate: {args.learning_rate}")
    print(f"Epochs: {args.epochs}; batch size: 1; gradient accumulation: 1")
    print(f"Planned iterations / optimizer updates: {iterations}", flush=True)
    if args.count_only:
        return

    if not args.smoke_test:
        ensure_new_output(args.output)
    model = load_base(args.model, args.device)
    model.config.use_cache = False
    # Short sequences keep this experiment small; no gradient checkpointing overhead.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable adapters were attached.")
    # PEFT normally keeps these FP32; enforce it before constructing AdamW
    # so CUDA FP16 loss scaling never tries to unscale FP16 adapter gradients.
    for param in params:
        if param.dtype != torch.float32:
            param.data = param.data.float()
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    device = model.get_input_embeddings().weight.device
    if device.type != args.device or any(p.device != device for p in params):
        raise RuntimeError("Input embeddings and trainable adapter are not on the selected device.")
    # FP16 quantized matmuls on CUDA can underflow gradients. Scale the loss
    # and unscale before clipping; CPU uses the exact original update path.
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0) if device.type == "cuda" else None

    model.train()
    completed = 0
    start = time.monotonic()
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        losses = []
        for idx in order:
            sample = examples[idx]
            input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)
            # Retry a CUDA overflow without counting it as an optimizer update.
            for attempt in range(6):
                optimizer.zero_grad(set_to_none=True)
                # Transformers shifts labels internally; -100 ignores prompt tokens.
                loss = model(input_ids=input_ids, labels=labels,
                             attention_mask=torch.ones_like(input_ids),
                             use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss: {loss.item()}")
                if scaler is None:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    break
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                if not torch.isfinite(norm):
                    scaler.update(new_scale=scaler.get_scale() / 2)
                    print(f"CUDA gradient overflow; retrying with loss scale {scaler.get_scale():.3g}.", flush=True)
                    continue
                scaler.step(optimizer)
                scaler.update()
                break
            else:
                raise RuntimeError("CUDA gradients remained non-finite after retries; try a lower learning rate or CPU.")
            completed += 1
            losses.append(loss.item())
            print(f"Epoch {epoch+1}/{args.epochs} | "
                  f"Step {completed}/{iterations} | loss={loss.item():.4f} | "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
            if args.smoke_test:
                print(f"PASS: one {args.device.upper()} NF4 + SFT LoRA forward/backward/update completed. "
                      "No adapter saved; run without --smoke-test to train.")
                return
        print(f"Epoch mean loss: {sum(losses)/len(losses):.4f}", flush=True)

    # Create a new directory, never overwrite an existing adapter (CPT or SFT).
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(args.output), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output))
    (args.output / SFT_MARKER).write_text(json.dumps({
        "method": "assistant-only SFT + CPU/CUDA NF4 QLoRA",
        "base_model": args.model, "pdf": str(resolve_pdf(args.pdf)),
        "device": args.device, "quantization": quantization_description(args.device),
        "examples": len(examples), "epochs": args.epochs, "rank": args.rank,
        "alpha": 2 * args.rank, "learning_rate": args.learning_rate,
        "max_length": args.max_length, "optimizer_steps": completed,
        "verbatim_answers": args.verbatim_answers,
    }, indent=2), encoding="utf-8")
    print(f"Training done: {completed} optimizer steps.")
    print(f"Saved LoRA adapter to: {args.output}")
    print("Run with --chat to ask the trained model questions (no PDF context).")
    return model, tokenizer


def chat_loop(model, tokenizer):
    print("Type exit to finish.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            print("Qwen: ", end="", flush=True)
            answer(model, tokenizer, question)


def chat(args, base_only=False):
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer
    if base_only:
        model = load_base(args.model, args.device)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        print("Chat with ORIGINAL Qwen (no trained adapter, no PDF context).")
        model_id = args.model
        stage = "before"
    else:
        if not (args.output / SFT_MARKER).is_file():
            raise FileNotFoundError(f"No completed V3 SFT adapter at {args.output}. "
                                    "Run --train-only first or select its --output path.")
        cfg = PeftConfig.from_pretrained(str(args.output))
        model = load_base(cfg.base_model_name_or_path, args.device)
        model = PeftModel.from_pretrained(model, str(args.output))
        # Use the base tokenizer, just as in the baseline comparison.
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_name_or_path)
        print("Chat with SFT Qwen (new SFT adapter, no PDF context).")
        model_id = cfg.base_model_name_or_path
        stage = "after"
    run_evaluation(args, model, tokenizer, model_id, stage)
    if not args.eval_only:
        chat_loop(model, tokenizer)


def save_comparison(args, records, stage):
    """Save baseline immediately so it survives a later training failure."""
    args.results.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "model": args.model,
        "quantization": quantization_description(args.device),
        "stage": stage,
        "method": "assistant-only SFT + CPU/CUDA NF4 QLoRA",
        "epochs": args.epochs,
        "rank": args.rank,
        "questions": records,
    }
    args.results.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Comparison saved: {args.results}", flush=True)


def experiment(args):
    """Interactive baseline -> training -> same questions using tuned model."""
    from transformers import AutoTokenizer

    extract_qa_pairs(args.pdf)
    ensure_new_output(args.output)

    print("\n=== STAGE 1: ORIGINAL QWEN (BEFORE TRAINING) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_base(args.model, args.device)
    records = []
    run_evaluation(args, model, tokenizer, args.model, "before")
    print("Ask one or more questions. Type train to start training, "
          "or exit to cancel. No PDF context is used.", flush=True)
    while True:
        try:
            question = input("\nBefore > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExperiment cancelled before training.")
            return
        if question.lower() in {"exit", "quit"}:
            print("Experiment cancelled before training.")
            return
        if question.lower() == "train":
            if not records:
                print("Ask at least one question before training.")
                continue
            break
        if question:
            print("Original Qwen: ", end="", flush=True)
            response = answer(model, tokenizer, question)
            records.append({
                "question": question,
                "before": response,
                "after": None,
            })
            save_comparison(args, records, "baseline")

    # Release the baseline model and reload the same NF4 checkpoint for training.
    # This avoids loading two copies of the 3B model at once and keeps inference
    # state separate from the training state.
    del model, tokenizer
    gc.collect()

    print("\n=== STAGE 2: SUPERVISED FINE-TUNING (SFT) ===", flush=True)
    model, tokenizer = train(args)

    print("\n=== STAGE 3: FINE-TUNED QWEN (AFTER TRAINING) ===", flush=True)
    run_evaluation(args, model, tokenizer, args.model, "after")
    for record in records:
        print("\nQuestion:", record["question"])
        print("Before:  ", record["before"])
        print("After:    ", end="", flush=True)
        record["after"] = answer(model, tokenizer, record["question"])
        save_comparison(args, records, "retesting")
    save_comparison(args, records, "complete")

    print("\nAsk more questions of the fine-tuned model if you wish.")
    chat_loop(model, tokenizer)


def ensure_new_output(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Adapter output already exists: {output}. "
                              "Choose a new --output directory to preserve the existing adapter.")


def protect_legacy_paths(args, parser):
    # Also reject relative paths, symlinks, and common V2 output names.
    legacy_names = {"qwen-pdf-adapter", "qwen-cpt-adapter",
                    "sft_accuracy_results.json", "sft_before_after_results.json",
                    "accuracy_results.json", "before_after_results.json"}
    paths = (args.output, args.results, args.accuracy_results)
    resolved = [p.resolve() for p in paths]
    for p, real in zip(paths, resolved):
        if any(part.casefold() in legacy_names
               for part in (*p.parts, *real.parts)):
            parser.error(f"Protected V2/CPT path: {p}. Use a separate V3 SFT path.")
    if len(set(resolved)) != len(resolved):
        parser.error("Adapter and report paths must be distinct.")
    if any(resolved[0] in p.parents or p in resolved[0].parents for p in resolved[1:]):
        parser.error("Keep the reports separate from the adapter directory.")
    if any(resolve_pdf(args.pdf).resolve() == p for p in resolved):
        parser.error("Cannot use the input PDF as an output or report.")
    # Prevent replacing a V2 report that was renamed or hard-linked.
    for path in (args.results, args.accuracy_results):
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                parser.error(f"Refusing to overwrite unreadable report: {path}")
            if not isinstance(existing, dict) or (
                existing.get("experiment") != "v3-colab-sft"
                and existing.get("method") != "assistant-only SFT + CPU/CUDA NF4 QLoRA"
            ):
                parser.error(f"Refusing to overwrite non-V3 report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Auto-select CUDA if available; --device cuda fails if GPU is missing.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--accuracy-results", type=Path, default=DEFAULT_ACCURACY_RESULTS)
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip the six-question accuracy benchmark")
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate then exit (requires --base-chat or --chat)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--verbatim-answers", action="store_true",
                        help="Train all 48 original PDF Q&A pairs without short-answer format adaptation")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-data", action="store_true",
                      help="Extract and display all 48 Q&A pairs without loading a model")
    mode.add_argument("--count-only", action="store_true",
                      help="Tokenize and verify masking without loading model weights")
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--chat", action="store_true")
    mode.add_argument("--base-chat", action="store_true")
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--experiment", action="store_true",
                      help="Ask questions, train, and compare (default)")
    args = parser.parse_args()
    if args.eval_only and (args.skip_eval or not (args.base_chat or args.chat)):
        parser.error("--eval-only requires --base-chat or --chat, without --skip-eval.")
    if min(args.epochs, args.rank, args.threads) < 1 or args.max_length < 2:
        parser.error("epochs/rank/threads must be positive; max-length >= 2.")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        parser.error("learning rate must be positive and finite.")
    protect_legacy_paths(args, parser)
    if args.inspect_data:
        inspect_data(args)
        return
    if args.train_only:
        ensure_new_output(args.output)
    import torch
    args.device = select_device(args.device, torch)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    random.seed(42)
    if args.device == "cuda":
        print(f"CUDA execution | GPU: {torch.cuda.get_device_name(0)} | "
              f"Torch {torch.__version__}", flush=True)
    else:
        print(f"CPU execution | Torch {torch.__version__} | "
              f"threads={torch.get_num_threads()}", flush=True)
    if args.chat or args.base_chat:
        chat(args, base_only=args.base_chat)
    elif args.train_only or args.smoke_test or args.count_only:
        train(args)
    else:
        experiment(args)


if __name__ == "__main__":
    main()
