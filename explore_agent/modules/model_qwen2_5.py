
import torch
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

class QwenModel2_5():
    def __init__(self, model_path, device=None):
        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto"
        )
        self.device = self._resolve_device(device)

    def _resolve_device(self, device):
        if device is not None:
            return device
        if hasattr(self.model, "hf_device_map"):
            mapped_devices = [
                mapped_device
                for mapped_device in self.model.hf_device_map.values()
                if isinstance(mapped_device, str)
            ]
            if any(str(mapped_device).startswith("cuda") for mapped_device in mapped_devices):
                return "cuda"
            if any(str(mapped_device) == "cpu" for mapped_device in mapped_devices):
                return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def qwen_data_pack(self, images, user_content):
        content = []
        resized_height = 400
        resized_width = 450
        for image in images:
            cur_json = {
                "type": "image",
                "image": image,
                "resized_height": resized_height,
                "resized_width": resized_width,
            }
            content.append(cur_json)
        content.append({
            "type": "text",
            "text": user_content,
        })
        messages = [
            {
                "role": "user",
                "content": content
            },
        ]
        return messages, resized_height, resized_width

    def qwen_infer(self, messages, max_new_tokens=12800):
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        placeholder = '<|vision_start|><|image_pad|><|vision_end|>'
        if '<image>' in text:
            text = text.replace(placeholder, '')
            text = text.replace('<image>', placeholder)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        inputs = inputs.to(self.device)
        self.model.eval()
        generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return output_text
