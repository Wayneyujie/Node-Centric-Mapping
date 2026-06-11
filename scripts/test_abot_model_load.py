from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPLORE_AGENT_ROOT = PROJECT_ROOT / "explore_agent"
if str(EXPLORE_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPLORE_AGENT_ROOT))


DEFAULT_MODEL_PATH = PROJECT_ROOT / "ckpt" / "abot-explorer-3B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal smoke test for ABot-Explorer Qwen2.5-VL checkpoint loading.")
    parser.add_argument("--model_path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--with_dummy_image", action="store_true")
    return parser


def resolve_device(device_arg: str) -> str:
    import torch

    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def main() -> None:
    args = build_parser().parse_args()
    model_path = args.model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"model_path does not exist: {model_path}")

    import torch
    from qwen_vl_utils import process_vision_info
    from modules.model_qwen2_5 import QwenModel2_5

    device = resolve_device(args.device)
    print(f"model_path: {model_path}")
    print(f"device: {device}")

    model_wrapper = QwenModel2_5(str(model_path))
    processor = model_wrapper.processor
    model = model_wrapper.model

    if device == "cpu":
        model = model.to("cpu")

    print(f"processor_class: {processor.__class__.__name__}")
    print(f"model_class: {model.__class__.__name__}")
    print(f"model_device_map: {getattr(model, 'hf_device_map', None)}")

    text_only_messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Reply with exactly: ok"}],
        }
    ]
    text = processor.apply_chat_template(text_only_messages, tokenize=False, add_generation_prompt=True)
    text_inputs = processor(text=[text], padding=True, return_tensors="pt")
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    model.eval()
    text_generated = model.generate(**text_inputs, max_new_tokens=args.max_new_tokens)
    text_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(text_inputs["input_ids"], text_generated)]
    text_output = processor.batch_decode(text_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    print(f"text_generate_output: {text_output[0]!r}")

    if args.with_dummy_image:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            dummy_image_path = Path(handle.name)
        Image.new("RGB", (224, 224), color=(180, 180, 180)).save(dummy_image_path)

        placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
        prompt_text = f"{placeholder}What is the dominant color? Answer in a few words."
        vlm_inputs = processor(
            text=[prompt_text],
            images=[Image.open(dummy_image_path).convert("RGB")],
            padding=True,
            return_tensors="pt",
        )
        vlm_inputs = {k: v.to(device) for k, v in vlm_inputs.items()}
        image_generated = model.generate(**vlm_inputs, max_new_tokens=args.max_new_tokens)
        image_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(vlm_inputs["input_ids"], image_generated)]
        image_output = processor.batch_decode(image_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        print(f"dummy_image_generate_output: {image_output[0]!r}")

    print("smoke_test: success")


if __name__ == "__main__":
    main()
