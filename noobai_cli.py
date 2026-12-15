#!/usr/bin/env python3
"""Interactive Qwen + NoobAI-XL CLI. Designed to run inside a prepared Colab runtime."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(os.environ.get("NOOBAI_HOME", "/content/noobai"))
ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_FILE = ROOT / "config.json"

DEFAULTS: dict[str, Any] = {
    "diffusion_model": "Runware/NoobAI-XL-VPred-1.0",
    "ollama_model": "huihui_ai/qwen3.5-abliterated:4B",
    "ollama_url": "http://127.0.0.1:11434",
    "width": 832,
    "height": 1216,
    "steps": 30,
    "cfg": 5.0,
    "seed": 6767,
    "strength": 0.55,
    "positive": "masterpiece, best quality, amazing quality, very aesthetic, absurdres, highres, newest",
    "negative": "worst quality, low quality, lowres, blurry, bad anatomy, bad hands, extra fingers, missing fingers, watermark, signature, username",
    "source_image": "",
    "discord_upload": False,
    "system_prompt": (
        "You are the conversational assistant for an anime image-generation CLI. "
        "You have two modes: ordinary conversation and image generation. "
        "Only set generate=true when the user explicitly asks you to create, draw, "
        "render, or generate an image now. Merely discussing an image idea, asking "
        "for tags, or asking a question is not a generation request. "
        "The generate field MUST be the JSON boolean true or false, never a string, "
        "number, instruction, or explanation. For ordinary conversation, set "
        "generate=false and prompt to an empty string. For an image request, set "
        "generate=true and put ONLY concise comma-separated Danbooru-style tags "
        "in prompt. Preserve the user's subject, requested details, composition, "
        "and style. Do not put instructions or prose in prompt. Do not add quality "
        "tags; the image CLI adds those separately. Keep reply brief and natural. "
        "Example ordinary chat: {\"reply\":\"Sure.\",\"generate\":false,\"prompt\":\"\"}. "
        "Example image request: {\"reply\":\"Generating that now.\",\"generate\":true,\"prompt\":\"1girl, reading, cafe interior, warm lighting\"}."
    ),
}

def load_config() -> dict[str, Any]:
    if CONFIG_FILE.exists():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                merged = {**DEFAULTS, **saved}
                # Always adopt the current prompt contract when upgrading the CLI.
                merged["system_prompt"] = DEFAULTS["system_prompt"]
                return merged
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[config] Could not read config ({exc}); using defaults.")
    return DEFAULTS.copy()

settings = load_config()

def save_config() -> None:
    temporary = CONFIG_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    temporary.replace(CONFIG_FILE)

def ollama_endpoint(path: str) -> str:
    return settings["ollama_url"].rstrip("/") + path

def list_ollama_models() -> list[str]:
    try:
        response = requests.get(ollama_endpoint("/api/tags"), timeout=5)
        response.raise_for_status()
        return [item.get("name", "") for item in response.json().get("models", [])]
    except requests.RequestException:
        return []

def check_ollama() -> bool:
    try:
        response = requests.get(ollama_endpoint("/api/tags"), timeout=5)
        response.raise_for_status()
        models = list_ollama_models()
        if not models:
            print("[qwen] Ollama is reachable, but no models are installed.")
            print(f"       Run: ollama pull {settings['ollama_model']}")
            return False
        if settings["ollama_model"] not in models:
            print("[qwen] Configured model is not installed:", settings["ollama_model"])
            print("       Installed:", ", ".join(models))
            return False
        return True
    except requests.RequestException as exc:
        print("[qwen] Cannot reach Ollama:", exc)
        print("       Start it with: ollama serve")
        return False

def qwen_chat(message: str, history: list[dict[str, str]]) -> dict[str, Any] | None:
    messages = [{"role": "system", "content": settings["system_prompt"]}]
    messages.extend(history[-10:])
    messages.append({"role": "user", "content": message})
    try:
        response = requests.post(
            ollama_endpoint("/api/chat"),
            json={
                "model": settings["ollama_model"],
                "messages": messages,
                "stream": False,
                "format": {
                    "type": "object",
                    "properties": {
                        "reply": {"type": "string"},
                        "generate": {"type": "boolean"},
                        "prompt": {"type": "string"},
                    },
                    "required": ["reply", "generate", "prompt"],
                    "additionalProperties": False,
                },
                "options": {"temperature": 0.2},
            },
            timeout=(10, 240),
        )
        response.raise_for_status()
        raw = response.json()["message"]["content"]
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Qwen response was not a JSON object")
        if not isinstance(parsed.get("reply"), str):
            raise ValueError("Qwen returned an invalid reply field")
        if not isinstance(parsed.get("generate"), bool):
            raise ValueError("Qwen returned a non-boolean generate field")
        if not isinstance(parsed.get("prompt"), str):
            raise ValueError("Qwen returned an invalid prompt field")
        if parsed["generate"] and not parsed["prompt"].strip():
            raise ValueError("Qwen requested generation but returned an empty prompt")
        if not parsed["generate"]:
            parsed["prompt"] = ""
        history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": raw},
        ])
        return parsed
    except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError) as exc:
        print("[qwen] Request/response error:", exc)
        return None

class ImageEngine:
    def __init__(self) -> None:
        self.pipe = None
        self.img2img_pipe = None
        self.torch = None
        self.Image = None
        self.ImageOps = None

    def load(self) -> None:
        if self.pipe is not None:
            return
        try:
            import torch
            from PIL import Image, ImageOps
            from diffusers import DiffusionPipeline, AutoPipelineForImage2Image
        except ImportError as exc:
            raise RuntimeError(
                "Missing image dependencies. Install torch (Colab GPU build), "
                "diffusers, transformers, accelerate, safetensors and Pillow."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not detected. Select a Colab GPU runtime.")
        print(f"[noobai] Loading {settings['diffusion_model']} ...")
        self.torch, self.Image, self.ImageOps = torch, Image, ImageOps
        self.AutoPipelineForImage2Image = AutoPipelineForImage2Image
        self.pipe = DiffusionPipeline.from_pretrained(
            settings["diffusion_model"], torch_dtype=torch.float16
        )
        self.pipe.enable_model_cpu_offload()
        print("[noobai] Loaded on", torch.cuda.get_device_name(0))

    def _image_pipe(self):
        self.load()
        if self.img2img_pipe is None:
            print("[noobai] Initializing image-to-image pipeline ...")
            self.img2img_pipe = self.AutoPipelineForImage2Image.from_pipe(self.pipe)
        return self.img2img_pipe

    def generate(self, user_prompt: str, source_image: str = "") -> Path | None:
        self.load()
        width, height = int(settings["width"]), int(settings["height"])
        if width < 512 or height < 512 or width % 8 or height % 8:
            print("[noobai] Width/height must be >=512 and divisible by 8.")
            return None
        if not 1 <= int(settings["steps"]) <= 100:
            print("[noobai] Steps must be between 1 and 100.")
            return None
        if not 0.0 <= float(settings["strength"]) <= 1.0:
            print("[noobai] Strength must be between 0 and 1.")
            return None

        positive = ", ".join(
            part.strip() for part in (settings["positive"], user_prompt) if part.strip()
        )
        generator = self.torch.Generator(device="cpu").manual_seed(int(settings["seed"]))
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output = OUTPUT_DIR / f"noobai_{stamp}_{int(settings['seed'])}.png"
        kwargs = {
            "prompt": positive,
            "negative_prompt": settings["negative"],
            "num_inference_steps": int(settings["steps"]),
            "guidance_scale": float(settings["cfg"]),
            "generator": generator,
        }
        print(f"[noobai] Generating {width}x{height}, seed={settings['seed']} ...")
        started = time.time()
        try:
            if source_image:
                source = Path(source_image).expanduser()
                if not source.is_file():
                    print("[img2img] Source file not found:", source)
                    return None
                with self.Image.open(source) as opened:
                    image = self.ImageOps.fit(
                        opened.convert("RGB"), (width, height),
                        method=self.Image.Resampling.LANCZOS,
                    )
                result = self._image_pipe()(
                    image=image, strength=float(settings["strength"]), **kwargs
                )
            else:
                result = self.pipe(width=width, height=height, **kwargs)
            result.images[0].save(output)
            print(f"[noobai] Saved {output} ({time.time() - started:.1f}s)")
            settings["seed"] = int(settings["seed"]) + 1
            save_config()
            if settings["discord_upload"]:
                discord_upload(output, user_prompt)
            return output
        except Exception as exc:
            print("[noobai] Generation failed:", repr(exc))
            print("Check the model/pipeline compatibility or lower the resolution.")
            return None

def discord_upload(image_path: Path, prompt: str) -> None:
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook:
        print("[discord] Upload enabled, but DISCORD_WEBHOOK_URL is unset.")
        return
    try:
        with image_path.open("rb") as handle:
            response = requests.post(
                webhook,
                data={"content": prompt[:1900]},
                files={"file": (image_path.name, handle, "image/png")},
                timeout=120,
            )
        response.raise_for_status()
        print("[discord] Upload complete.")
    except requests.RequestException as exc:
        print("[discord] Upload failed:", exc)

def print_info() -> None:
    print("\n--- NOOBAI / QWEN SETTINGS ---")
    for key in (
        "width", "height", "steps", "cfg", "seed", "strength",
        "ollama_model", "source_image", "discord_upload",
    ):
        print(f"{key:16} {settings[key]}")
    print("positive        ", settings["positive"])
    print("negative        ", settings["negative"])
    print("config          ", CONFIG_FILE)
    print("outputs         ", OUTPUT_DIR)
    print("------------------------------\n")

def print_help() -> None:
    print("""
/help                       Show commands
/info                       Show settings
/res WIDTH HEIGHT           Set resolution
/steps N                    Set sampling steps
/cfg N                      Set guidance scale
/seed N                     Set seed
/positive TAGS              Set positive Danbooru-style prefix
/negative TAGS              Set negative prompt
/strength 0.0-1.0           Set image-to-image strength
/img PATH                   Set image-to-image source
/clearimg                   Clear image-to-image source
/model NAME                 Select an installed Ollama model
/models                     List installed Ollama models
/upload                     Toggle Discord webhook delivery
/raw PROMPT                 Generate directly, bypassing Qwen
/reset                      Restore default settings
/save                       Save config
/quit                       Exit

Normal messages go to Qwen. If the message requests an image,
Qwen returns Danbooru-style tags and NoobAI generates it.
""")

def parse_int(value: str, label: str, minimum: int, maximum: int | None = None) -> int:
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{label} must be >= {minimum}" + (f" and <= {maximum}" if maximum else ""))
    return number

def handle_command(line: str, engine: ImageEngine) -> bool:
    """Return False to exit; True to continue."""
    parts = line.split(maxsplit=1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""
    try:
        if command in ("/quit", "/exit"):
            return False
        if command == "/help":
            print_help()
        elif command == "/info":
            print_info()
        elif command == "/save":
            save_config()
            print("[config] Saved.")
        elif command == "/res":
            values = argument.split()
            if len(values) != 2:
                raise ValueError("Usage: /res WIDTH HEIGHT")
            settings["width"] = parse_int(values[0], "Width", 512)
            settings["height"] = parse_int(values[1], "Height", 512)
            if settings["width"] % 8 or settings["height"] % 8:
                raise ValueError("Dimensions must be divisible by 8.")
            save_config()
        elif command == "/steps":
            settings["steps"] = parse_int(argument, "Steps", 1, 100)
            save_config()
        elif command == "/cfg":
            settings["cfg"] = float(argument)
            if not 0 < settings["cfg"] <= 30:
                raise ValueError("CFG must be >0 and <=30.")
            save_config()
        elif command == "/seed":
            settings["seed"] = int(argument)
            save_config()
        elif command == "/strength":
            value = float(argument)
            if not 0 <= value <= 1:
                raise ValueError("Strength must be between 0 and 1.")
            settings["strength"] = value
            save_config()
        elif command == "/positive":
            settings["positive"] = argument
            save_config()
            print("[config] Positive prefix updated.")
        elif command == "/negative":
            settings["negative"] = argument
            save_config()
            print("[config] Negative prompt updated.")
        elif command == "/img":
            path = Path(argument).expanduser()
            if not path.is_file():
                raise ValueError(f"File not found: {path}")
            from PIL import Image
            with Image.open(path) as image:
                image.verify()
            settings["source_image"] = str(path.resolve())
            save_config()
            print("[img2img] Source:", settings["source_image"])
        elif command == "/clearimg":
            settings["source_image"] = ""
            save_config()
            print("[img2img] Source cleared.")
        elif command == "/model":
            available = list_ollama_models()
            if argument not in available:
                raise ValueError("Model not installed. Available: " + ", ".join(available))
            settings["ollama_model"] = argument
            save_config()
            print("[qwen] Model set to", argument)
        elif command == "/models":
            print("[qwen] Installed:", ", ".join(list_ollama_models()) or "(none / Ollama offline)")
        elif command == "/upload":
            settings["discord_upload"] = not settings["discord_upload"]
            save_config()
            print("[discord] Delivery:", "ON" if settings["discord_upload"] else "OFF")
        elif command == "/raw":
            if not argument:
                raise ValueError("Usage: /raw PROMPT")
            engine.generate(argument, settings["source_image"])
        elif command == "/reset":
            settings.clear()
            settings.update(DEFAULTS)
            save_config()
            print("[config] Defaults restored.")
        else:
            print("[command] Unknown command. Type /help.")
    except (ValueError, OSError, ImportError) as exc:
        print("[command]", exc)
    return True

def main() -> None:
    print("NoobAI-XL + Qwen interactive CLI")
    print("Config:", CONFIG_FILE)
    print("Outputs:", OUTPUT_DIR)
    print("Checking Ollama ...")
    qwen_ready = check_ollama()
    engine = ImageEngine()
    history: list[dict[str, str]] = []
    print("Type /help for commands. Normal messages are sent to Qwen.\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(line, engine):
                break
            if line not in ("/help", "/info", "/save", "/models", "/clearimg", "/reset") and not qwen_ready:
                qwen_ready = check_ollama()
            continue
        if not qwen_ready:
            print("[qwen] Ollama is unavailable. Use /raw PROMPT or start Ollama.")
            continue
        result = qwen_chat(line, history)
        if result is None:
            continue
        reply = str(result.get("reply", "")).strip()
        if reply:
            print("qwen>", reply)
        if result.get("generate") is True:
            prompt = str(result.get("prompt", "")).strip()
            if prompt:
                print("qwen tags>", prompt)
                engine.generate(prompt, settings["source_image"])
            else:
                print("[qwen] Asked to generate, but returned an empty prompt.")

    save_config()
    print("Configuration saved. CLI closed.")

if __name__ == "__main__":
    main()