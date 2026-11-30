import os

os.environ["ESPEAK_DATA_PATH"] = r"C:\Program Files (x86)\eSpeak NG"

os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = r"C:\Program Files (x86)\eSpeak NG\libespeak-ng.dll"

os.environ["PHONEMIZER_ESPEAK_PATH"] = r"C:\Program Files (x86)\eSpeak NG"


from PIL import Image,ImageDraw
import gradio as gr
from scipy.io.wavfile import write


from transformers import pipeline
model_path = "../models/models--facebook--detr-resnet-50/snapshots/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
#pipe = pipeline("object-detection", model="facebook/detr-resnet-50")
Object_detector = pipeline("object-detection", model=model_path)


#narrator = pipeline("text-to-speech", model="kakao-enterprise/vits-ljs")

model2_path = "../models/models--kakao-enterprise--vits-ljs/snapshots/3bcb8321394f671bd948ebf0d086d694dda95464"
narrator = pipeline("text-to-speech", model=model2_path)



import numpy as np

def text_to_speech(text):
    output = narrator(text)

    audio = output["audio"].squeeze()
    sample_rate = output["sampling_rate"]

    audio = (audio * 32767).astype(np.int16)

    write("output.wav", sample_rate, audio)

    return "output.wav"

def get_position(box, width, height):
    center_x = (box["xmin"] + box["xmax"]) / 2
    center_y = (box["ymin"] + box["ymax"]) / 2

    x = center_x / width
    y = center_y / height

    # Horizontal position
    if x < 0.33:
        horizontal = "left"
    elif x < 0.66:
        horizontal = "center"
    else:
        horizontal = "right"

    # Vertical position
    if y < 0.33:
        vertical = "upper"
    elif y < 0.66:
        vertical = "middle"
    else:
        vertical = "lower"

    if horizontal == "center" and vertical == "middle":
        return "in the center"

    if horizontal == "center":
        return f"in the {vertical} center"

    if vertical == "middle":
        return f"on the {horizontal}"

    return f"in the {vertical} {horizontal}"

def detections_to_text(detections, width, height):
    if not detections:
        return "No objects were detected in the image."

    objects = {}

    for obj in detections:
        label = obj["label"]
        position = get_position(obj["box"], width, height)

        key = (label, position)
        objects[key] = objects.get(key, 0) + 1

    descriptions = []

    for (label, position), count in objects.items():

        if count == 1:
            article = "an" if label[0].lower() in "aeiou" else "a"
            description = f"{article} {label} {position}"
        else:
            description = f"{count} {label}s {position}"

        descriptions.append(description)

    if len(descriptions) == 1:
        text = descriptions[0]
    elif len(descriptions) == 2:
        text = " and ".join(descriptions)
    else:
        text = ", ".join(descriptions[:-1]) + " and " + descriptions[-1]

    return "The image contains " + text + "."


def draw_boxes(image, detections):
    image = image.copy()
    draw = ImageDraw.Draw(image)

    for obj in detections:
        box = obj["box"]
        label = obj["label"]

        draw.rectangle(
            (box["xmin"], box["ymin"], box["xmax"], box["ymax"]),
            outline="red",
            width=5
        )
        draw.text(
            (box["xmin"], box["ymin"] - 25),
            label,
            fill="red"
        )

    return image

def detect_object(image):
    output = Object_detector(image)
    processed_image = draw_boxes(image,output)
    width, height = image.size
    natural_text = detections_to_text(output, width, height)
    processed_audio = text_to_speech(natural_text)
    return processed_image,natural_text, processed_audio

demo = gr.Interface(fn = detect_object , inputs = [gr.Image(label="Select Image",type="pil")],
                    outputs = [gr.Image(label="Processed Image",type="pil"),
                               gr.Textbox(label="Spatial Description"),
                               gr.Audio(label="Generated Audio")],
                    title="Object identification to speech",
                    description="This application can be used to identify objects from an image and gives audio description.")

demo.launch(share=True)