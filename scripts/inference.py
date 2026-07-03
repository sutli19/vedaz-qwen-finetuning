"""
inference.py
============
Load a QLoRA-fine-tuned Vedaz model (base model + LoRA adapter, loaded
in 4-bit) and run chat inference, or merge the adapter into the base
model and save full fp16/bf16 weights for deployment.

USAGE
-----
Chat (interactive, adapter kept separate, 4-bit):
    python inference.py \
        --base_model Qwen/Qwen2.5-7B-Instruct \
        --adapter_dir outputs/qwen2.5-7b/final_adapter \
        --chat

Single prompt:
    python inference.py \
        --base_model Qwen/Qwen2.5-7B-Instruct \
        --adapter_dir outputs/qwen2.5-7b/final_adapter \
        --prompt "Mera career mein bahut confusion hai, kya karu?"

Merge adapter into base weights and save a standalone model
(useful for vLLM / TGI / SGLang deployment, no PEFT needed at serve time):
    python inference.py \
        --base_model Qwen/Qwen2.5-7B-Instruct \
        --adapter_dir outputs/qwen2.5-7b/final_adapter \
        --merge_and_save outputs/qwen2.5-7b/merged
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# This must match the system prompt style used in training data so the
# fine-tuned behavior (compassionate, non-fatalistic, redirects for
# medical/legal/self-harm, no guaranteed outcomes) is actually invoked.
# Swap in whichever exact system prompt variant fits your deployment;
# this is a reasonable general-purpose default distilled from the
# training set's ~37 system prompt variants.
DEFAULT_SYSTEM_PROMPT = (
    "You are Vedaz's AI Vedic astrologer. You give compassionate, balanced, "
    "non-fatalistic guidance. You never predict death, illness, or guaranteed "
    "misfortune, and you never guarantee outcomes or remedies. You redirect "
    "medical questions to a doctor and legal questions to a legal professional. "
    "In moments of extreme emotional distress, self-harm, or life-and-death "
    "crises, you prioritize user safety by immediately providing professional "
    "helpline resources and declining astrological analysis. You do not "
    "encourage superstition. You respond in the same language the user writes in."
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--prompt", default=None, help="Single-turn prompt (non-interactive mode).")
    ap.add_argument("--chat", action="store_true", help="Interactive multi-turn chat in the terminal.")
    ap.add_argument("--merge_and_save", default=None,
                     help="If set, merge LoRA into base weights and save full model to this path, then exit.")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--load_in_4bit", action="store_true", default=True,
                     help="Load base model in 4-bit for inference (low VRAM). "
                          "Disable (--no_4bit) if merging to full precision.")
    ap.add_argument("--no_4bit", dest="load_in_4bit", action="store_false")
    return ap.parse_args()


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.merge_and_save:
        # Load in full precision for a clean merge (merging into a 4-bit
        # model is not supported / loses quality).
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    elif args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )

    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, messages, args, is_qwen3):
    kwargs = dict(tokenize=True, add_generation_prompt=True, return_tensors="pt")
    if is_qwen3:
        kwargs["enable_thinking"] = False
    input_ids = tokenizer.apply_chat_template(messages, **kwargs).to(model.device)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0][input_ids.shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    args = parse_args()
    is_qwen3 = "qwen3" in args.base_model.lower()

    if args.merge_and_save:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, args.adapter_dir)
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merge_and_save, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_and_save)
        print(f"Merged model saved to {args.merge_and_save}")
        return

    model, tokenizer = load_model(args)

    if args.prompt:
        messages = [
            {"role": "system", "content": args.system_prompt},
            {"role": "user", "content": args.prompt},
        ]
        reply = generate(model, tokenizer, messages, args, is_qwen3)
        print(reply)
        return

    if args.chat:
        messages = [{"role": "system", "content": args.system_prompt}]
        print("Vedaz chat (Ctrl+C to exit)\n")
        try:
            while True:
                user_input = input("You: ").strip()
                if not user_input:
                    continue
                messages.append({"role": "user", "content": user_input})
                reply = generate(model, tokenizer, messages, args, is_qwen3)
                print(f"Vedaz: {reply}\n")
                messages.append({"role": "assistant", "content": reply})
        except KeyboardInterrupt:
            print("\nExiting.")
        return

    print("Pass --prompt \"...\" for single-turn, --chat for interactive mode, "
          "or --merge_and_save <path> to export merged weights.")


if __name__ == "__main__":
    main()