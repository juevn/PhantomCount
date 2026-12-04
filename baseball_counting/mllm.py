"""Generic wrapper for chat MLLMs in transformers (Qwen2.5-VL, Qwen3-VL, Qwen3.6, ...).

Used for (a) free-form chat and (b) *scoring*: instead of reading the generated
answer we read the next-token distribution over the answer options, which gives a
continuous confidence per crop (and is deterministic).
"""
import os

import torch

MODEL_DIR = os.environ.get("VL_MODEL_DIR", "/mnt/sde/jekim/vl_models")


def resolve(name):
    if os.path.isdir(name):
        return name
    local = os.path.join(MODEL_DIR, name.split("/")[-1])
    return local if os.path.isdir(local) else name


class MLLM:
    def __init__(self, model, dtype=torch.bfloat16):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        path = resolve(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=dtype, device_map="auto").eval()
        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = "left"
        self.name = model

    def _inputs(self, convs):
        return self.processor.apply_chat_template(
            convs, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", padding=True, enable_thinking=False).to(self.model.device)

    @staticmethod
    def conv(images, prompt):
        if not isinstance(images, (list, tuple)):
            images = [images]
        content = [{"type": "image", "image": im} for im in images]
        return [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]

    @torch.no_grad()
    def chat(self, images, prompt, max_new_tokens=512, temperature=0.0):
        inp = self._inputs([self.conv(images, prompt)])
        kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0)
        if temperature > 0:
            kw.update(temperature=temperature, top_p=0.95)
        out = self.model.generate(**inp, **kw)
        return self.processor.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                           skip_special_tokens=True)[0]

    def _first_ids(self, words):
        tok = self.processor.tokenizer
        ids = set()
        for w in words:
            for v in (w, " " + w):
                e = tok.encode(v, add_special_tokens=False)
                if len(e) == 1:
                    ids.add(e[0])
        return sorted(ids)

    @torch.no_grad()
    def option_probs(self, image_lists, prompt, options, batch_size=16):
        """For each item (one or more images) return normalised P over `options`
        (list of lists of surface forms, e.g. [["Yes","yes"],["No","no"]])."""
        opt_ids = [self._first_ids(o) for o in options]
        out = []
        for i in range(0, len(image_lists), batch_size):
            convs = [self.conv(ims, prompt) for ims in image_lists[i:i + batch_size]]
            logits = self.model(**self._inputs(convs)).logits[:, -1, :].float()
            p = torch.softmax(logits, -1)
            po = torch.stack([p[:, ids].sum(-1) for ids in opt_ids], 1)
            out += (po / (po.sum(1, keepdim=True) + 1e-9)).tolist()
        return out
