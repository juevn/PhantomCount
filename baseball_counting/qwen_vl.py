"""Thin wrapper around Qwen2.5-VL (transformers) for chat, grounding and yes/no scoring."""
import torch


class QwenVL:
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct", dtype="bfloat16", attn=None):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        kw = dict(torch_dtype=getattr(torch, dtype), device_map="auto")
        if attn:  # e.g. "flash_attention_2" if installed
            kw["attn_implementation"] = attn
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"  # needed for batched last-token logits
        self.name = model_name

    @staticmethod
    def _conv(image, prompt, max_pixels=None):
        img = {"type": "image", "image": image}
        if max_pixels:
            img["max_pixels"] = int(max_pixels)
        return [{"role": "user", "content": [img, {"type": "text", "text": prompt}]}]

    def _inputs(self, convs):
        from qwen_vl_utils import process_vision_info

        texts = [self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                 for c in convs]
        images, videos = process_vision_info(convs)
        return self.processor(text=texts, images=images, videos=videos,
                              padding=True, return_tensors="pt").to(self.model.device)

    @torch.no_grad()
    def chat(self, image, prompt, max_new_tokens=512, max_pixels=None, temperature=0.0):
        """Returns (text, (input_h, input_w)).

        Qwen2.5-VL outputs boxes in absolute pixels of the *resized* input image,
        so the resized size is returned to map boxes back.
        """
        inputs = self._inputs([self._conv(image, prompt, max_pixels)])
        gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0)
        if temperature > 0:
            gen_kw.update(temperature=temperature, top_p=0.95)
        out = self.model.generate(**inputs, **gen_kw)
        text = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)[0]
        _, gh, gw = inputs["image_grid_thw"][0].tolist()  # grid in 14px patches
        return text, (gh * 14, gw * 14)

    @torch.no_grad()
    def yes_prob(self, images, question, batch_size=16):
        """P(yes) / (P(yes)+P(no)) for the first answer token, one per image."""
        tok = self.processor.tokenizer
        yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")})
        no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")})
        q = question + " Answer with Yes or No."
        probs = []
        for i in range(0, len(images), batch_size):
            convs = [self._conv(im, q) for im in images[i:i + batch_size]]
            inputs = self._inputs(convs)
            logits = self.model(**inputs).logits[:, -1, :].float()
            p = torch.softmax(logits, dim=-1)
            py, pn = p[:, yes].sum(-1), p[:, no].sum(-1)
            probs += (py / (py + pn + 1e-9)).tolist()
        return probs
