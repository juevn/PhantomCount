"""JPEG copy of a synthetic scene: is a pasted scene "too clean"?

The assignment image went through one JPEG pass (4:2:0 chroma, quality about 95); pasted balls
are resized crops written to PNG and never saw one at their final size. This re-encodes a scene
with the assignment image's own quantisation tables and chroma subsampling and stores the decoded
result, so that the whole pipeline can be run on it like on any other scene (group "jpeg").

  python ph1e_jpeg_scene.py --src 24 --dst 45
"""
import argparse
import io
import shutil

from PIL import Image

from common import load_json, save_json

D = "outputs/phantom"


def jpeg_like(im, ref):
    r = Image.open(ref)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", qtables=r.quantization, subsampling=2)      # 4:2:0, as in the assignment image
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=int, required=True)
    ap.add_argument("--dst", type=int, required=True)
    ap.add_argument("--ref", default="baseball_image.jpeg")
    a = ap.parse_args()
    jpeg_like(Image.open(f"{D}/scene{a.src}.png").convert("RGB"), a.ref).save(f"{D}/scene{a.dst}.png")
    J = load_json(f"{D}/scene{a.src}.json")
    J["config"].update(group="jpeg", jpeg_of=a.src, source_group=J["config"].get("group") or "", tag=f"scene{a.dst}")
    save_json(J, f"{D}/scene{a.dst}.json")
    shutil.copy(f"{D}/scene{a.src}_boxes.json", f"{D}/scene{a.dst}_boxes.json")
    print(f"scene{a.dst} = JPEG copy of scene{a.src}")
