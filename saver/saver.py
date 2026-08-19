from typing import Any
from PIL.PngImagePlugin import PngInfo
from PIL.Image import Image
import json
import piexif
import piexif.helper

def _extract_prompts_from_workflow(workflow: dict) -> dict[str, str]:
    """
    Извлекает positive и negative prompt из workflow.

    Если negative подключен к ConditioningZeroOut,
    то negative считается пустым.
    """

    result = {
        "positive": "",
        "negative": "",
    }

    if not isinstance(workflow, dict):
        return result

    def get_node(node_id):
        return workflow.get(str(node_id), workflow.get(node_id))

    for node in workflow.values():

        if not isinstance(node, dict):
            continue

        inputs = node.get("inputs", {})

        for key in ("positive", "negative"):

            if key not in inputs:
                continue

            ref = inputs[key]

            if not (isinstance(ref, list) and len(ref) >= 1):
                continue

            ref_node = get_node(ref[0])

            if not isinstance(ref_node, dict):
                continue

            node_type = ref_node.get("type")

            # negative -> ConditioningZeroOut
            if key == "negative" and node_type == "ConditioningZeroOut":
                result["negative"] = ""
                continue

            # positive/negative -> CLIP Text Encode
            if node_type == "CLIPTextEncode":

                widgets = ref_node.get("widgets_values", [])

                if widgets:
                    result[key] = str(widgets[0])

    return result

# ✅ Основная функция save_image()
def save_image(
    image: Image,
    filepath: str,
    extension: str,
    quality_jpeg_or_webp: int,
    lossless_webp: bool,
    optimize_png: bool,
    a111_params: str,
    prompt: dict[str, Any] | None,
    extra_pnginfo: dict[str, Any] | None,
    embed_workflow: bool,
) -> None:
    """Сохраняет изображение с метаданными."""

    # 1. Если prompt=None, извлекаем из extra_pnginfo
    # --------------------------------------------
    # Всегда восстанавливаем prompt из workflow
    # --------------------------------------------

    prompt = {
        "positive": "",
        "negative": "",
    }

    workflow = None

    if extra_pnginfo and isinstance(extra_pnginfo, dict):

        workflow = extra_pnginfo.get("workflow")

        if isinstance(workflow, str):
            try:
                workflow = json.loads(workflow)
            except Exception:
                workflow = None

        # Новый формат workflow (список)
        if isinstance(workflow, list):

            workflow = {
                str(node["id"]): node
                for node in workflow
                if isinstance(node, dict) and "id" in node
            }

        if isinstance(workflow, dict):
            prompt = _extract_prompts_from_workflow(workflow)

    # 2. Если prompt всё ещё None, сбрасываем
    if prompt is None:
        prompt = {"positive": "", "negative": ""}

    # 3. Проверяем, что prompt — словарь
    if not isinstance(prompt, dict):
        print("ComfyUI-Image-Saver: Warning: prompt is not a dict. Resetting.")
        prompt = {"positive": "", "negative": ""}

    # 4. Удаляем объекты узлов из prompt
    BAD_KEYS = ["class_type", "inputs", "widgets_values", "_meta"]
    prompt = {k: v for k, v in prompt.items() if not any(bad in str(k) for bad in BAD_KEYS)}

    # 5. Если positive == negative, сбрасываем negative
    if prompt.get("negative") == prompt.get("positive"):
        prompt["negative"] = ""

    # 6. Сохраняем PNG
    if extension == 'png':
        metadata = PngInfo()
        if a111_params:
            metadata.add_text("parameters", a111_params)

        # Сохраняем workflow (очищенный от узлов)
        if embed_workflow and extra_pnginfo and isinstance(extra_pnginfo, dict):
            cleaned_extra = {}
            for k, v in extra_pnginfo.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    cleaned_extra[k] = str(v)
                elif isinstance(v, dict):
                    cleaned_extra[k] = json.dumps(
                        {sub_k: sub_v for sub_k, sub_v in v.items() if not any(bad in str(sub_k) for bad in BAD_KEYS)},
                        separators=(',', ':')
                    )
            for k, v in cleaned_extra.items():
                try:
                    metadata.add_text(str(k), str(v))
                except Exception as e:
                    print(f"ComfyUI-Image-Saver: Warning: Could not add metadata key={k}: {e}")

        # Сохраняем prompt и negative_prompt как JSON
        if prompt.get("positive"):
            metadata.add_text("prompt", json.dumps({"positive": prompt["positive"]}, separators=(',', ':')))
        if a111_params:
            metadata.add_text("parameters", a111_params)

        image.save(filepath, pnginfo=metadata, optimize=optimize_png)

    # 8. Сохранение JPEG/WebP
    else:
        image.save(
            filepath,
            optimize=True,
            quality=quality_jpeg_or_webp,
            lossless=lossless_webp,
        )

    # 9. EXIF для JPEG
    if extension in ("jpg", "jpeg"):
        MAX_EXIF_SIZE = 65535
        exif_dict: dict[str, dict] = {}
        if embed_workflow and extra_pnginfo and isinstance(extra_pnginfo, dict):
            cleaned_workflow = {}
            for k, v in extra_pnginfo.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    cleaned_workflow[k] = str(v)
                elif isinstance(v, dict):
                    cleaned_workflow[k] = json.dumps(
                        {sub_k: sub_v for sub_k, sub_v in v.items() if not any(bad in str(sub_k) for bad in BAD_KEYS)},
                        separators=(',', ':')
                    )
            if cleaned_workflow:
                exif_dict["0th"] = {
                    piexif.ImageIFD.Make: json.dumps({"workflow": str(cleaned_workflow)[:MAX_EXIF_SIZE]}, separators=(',', ':'))
                }
        if prompt:
            exif_dict["0th"][piexif.ImageIFD.Model] = json.dumps(
                {"positive": prompt.get("positive", ""), "negative": prompt.get("negative", "")},
                separators=(',', ':')
            )
        if a111_params:
            exif_dict["Exif"] = {piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(a111_params, encoding="unicode")}

        exif_bytes = piexif.dump(exif_dict)
        if len(exif_bytes) > MAX_EXIF_SIZE:
            print("ComfyUI-Image-Saver: Warning: EXIF too large. Skipping EXIF insertion.")
            return
        if exif_bytes:
            piexif.insert(exif_bytes, filepath)
