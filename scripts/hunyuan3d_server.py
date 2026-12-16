#!/usr/bin/env python3
"""Clean local FastAPI server for Hunyuan3D 2.0 on 4090-3 (disk2-isolated).

Supports:
  - GET  /health
  - POST /generate  (JSON: image base64 or text, texture bool, seed, octree_resolution, num_inference_steps, guidance_scale, face_count)
"""

from __future__ import annotations

import argparse
import base64
import os
import tempfile
import time
from io import BytesIO
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import (
    DegenerateFaceRemover,
    FaceReducer,
    FloaterRemover,
    Hunyuan3DDiTFlowMatchingPipeline,
)


def main():
    parser = argparse.ArgumentParser(description="Local Hunyuan3D 2.0 inference server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--subfolder", type=str, default="hunyuan3d-dit-v2-0-turbo")
    parser.add_argument("--tex-subfolder", type=str, default="hunyuan3d-paint-v2-0-turbo")
    parser.add_argument("--enable-tex", action="store_true")
    parser.add_argument("--enable-t2i", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    save_dir = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "hunyuan3d_outputs"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[hunyuan3d] Loading shape model {args.model_path} ({args.subfolder}) on {args.device} ...", flush=True)
    rembg = None

    def _maybe_remove_bg(img: Image.Image) -> Image.Image:
        nonlocal rembg
        if img.mode == "RGBA":
            alpha = img.getchannel("A")
            if alpha.getextrema()[0] < 255:
                return img
        try:
            if rembg is None:
                rembg = BackgroundRemover()
            return rembg(img.convert("RGB"))
        except Exception as exc:
            print(f"[hunyuan3d] Note: rembg skipped ({exc}); using input image directly.", flush=True)
            return img.convert("RGBA")

    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.model_path,
        subfolder=args.subfolder,
        use_safetensors=True,
        device=args.device,
    )
    if (Path(args.model_path) / "hunyuan3d-vae-v2-0-turbo").exists():
        try:
            shape_pipe.enable_flashvdm(mc_algo="mc")
        except Exception as exc:
            print(f"[hunyuan3d] Note: flashvdm unavailable ({exc}), using standard flow matching.", flush=True)
    else:
        print("[hunyuan3d] Using standard local hunyuan3d-vae-v2-0 (flashvdm skipped for offline boot).", flush=True)

    tex_pipe = None
    if args.enable_tex:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        print(f"[hunyuan3d] Loading paint model {args.model_path} ({args.tex_subfolder}) ...", flush=True)
        tex_pipe = Hunyuan3DPaintPipeline.from_pretrained(
            args.model_path, subfolder=args.tex_subfolder
        )

    t2i_pipe = None
    if args.enable_t2i:
        from hy3dgen.text2image import HunyuanDiTPipeline

        print("[hunyuan3d] Loading text-to-image pipeline ...", flush=True)
        t2i_pipe = HunyuanDiTPipeline(
            "Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled", device=args.device
        )

    app = FastAPI(title="Code-as-World Hunyuan3D 2.0 Server")

    @app.get("/health")
    def health():
        return JSONResponse(
            {
                "ok": True,
                "model_path": args.model_path,
                "subfolder": args.subfolder,
                "texture_enabled": tex_pipe is not None,
                "t2i_enabled": t2i_pipe is not None,
            }
        )

    @app.post("/generate")
    async def generate(request: Request):
        params = await request.json()
        if "image" in params and params["image"]:
            raw = base64.b64decode(params["image"])
            image = Image.open(BytesIO(raw)).convert("RGBA")
        elif "text" in params and params["text"]:
            if t2i_pipe is None:
                raise HTTPException(
                    status_code=400,
                    detail="Text-to-3D requires starting server with --enable-t2i, or supply base64 `image`.",
                )
            image = t2i_pipe(params["text"])
        else:
            raise HTTPException(status_code=400, detail="Provide `image` (base64) or `text`.")

        image = _maybe_remove_bg(image)

        seed = int(params.get("seed", 42))
        steps = int(params.get("num_inference_steps", 8 if "turbo" in args.subfolder else 30))
        guidance = float(params.get("guidance_scale", 5.0))
        octree = int(params.get("octree_resolution", 256))
        want_tex = bool(params.get("texture", tex_pipe is not None)) and (tex_pipe is not None)
        face_count = int(params.get("face_count", 20000))

        t0 = time.monotonic()
        with torch.inference_mode():
            mesh = shape_pipe(
                image=image,
                num_inference_steps=steps,
                guidance_scale=guidance,
                octree_resolution=octree,
                generator=torch.Generator(args.device).manual_seed(seed),
                mc_algo="mc",
            )[0]
            mesh = FloaterRemover()(mesh)
            mesh = DegenerateFaceRemover()(mesh)
            if want_tex:
                mesh = FaceReducer()(mesh, max_facenum=face_count)
                mesh = tex_pipe(mesh, image=image)
        elapsed = time.monotonic() - t0
        out_path = save_dir / f"hy3d_{int(time.time() * 1000)}_{seed}.glb"
        mesh.export(str(out_path))
        torch.cuda.empty_cache()
        print(f"[hunyuan3d] Generated {out_path.name} (tex={want_tex}) in {elapsed:.2f}s", flush=True)
        return FileResponse(str(out_path), media_type="model/gltf-binary", filename=out_path.name)

    print(f"[hunyuan3d] Ready at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
