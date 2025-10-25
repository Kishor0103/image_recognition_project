import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import matplotlib.pyplot as plt

# --- Object Detection Model ---
obj_model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
obj_model.eval()

# COCO dataset labels (80 common classes)
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
    'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
    'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
    'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# --- Caption Generation Model ---
caption_model_name = "nlpconnect/vit-gpt2-image-captioning"
caption_model = VisionEncoderDecoderModel.from_pretrained(caption_model_name)
feature_extractor = ViTImageProcessor.from_pretrained(caption_model_name)
tokenizer = AutoTokenizer.from_pretrained(caption_model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
caption_model.to(device)

def detect_objects(image_path, threshold=0.7):
    image = Image.open(image_path)
    transform = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform(image)

    with torch.no_grad():
        preds = obj_model([img_tensor])

    boxes, labels, scores = preds[0]['boxes'], preds[0]['labels'], preds[0]['scores']

    detected_objects = []
    draw = ImageDraw.Draw(image)

    for box, label, score in zip(boxes, labels, scores):
        if score > threshold:
            label_name = COCO_INSTANCE_CATEGORY_NAMES[label]
            detected_objects.append(label_name)

            # Draw bounding boxes
            draw.rectangle(box.tolist(), outline="red", width=3)
            draw.text((box[0], box[1]), label_name, fill="yellow")

    return image, list(set(detected_objects))

def generate_caption(image_path):
    image = Image.open(image_path)
    pixel_values = feature_extractor(images=image, return_tensors="pt").pixel_values.to(device)

    output_ids = caption_model.generate(pixel_values, max_length=16, num_beams=4)
    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return caption.capitalize()


def main():
    image_path = "D:/project/image recognetion system/image_recognition_project/data/input_images/demo_test.jpg"  # change this to your image

    # Check if image exists
    try:
        with open(image_path, 'rb'):
            pass
    except FileNotFoundError:
        print(f"Error: Image file '{image_path}' not found. Please place a valid image file in the 'data/input_images/' directory and update the image_path variable.")
        return

    # Step 1: Object detection
    detected_image, objects = detect_objects(image_path)
    print("Detected objects:", objects)

    # Step 2: Generate caption
    caption = generate_caption(image_path)
    print("Generated Caption:", caption)

    # Step 3: Combine info
    description = f"{caption} Objects detected: {', '.join(objects)}."
    print("\nFinal Description:\n", description)

    # Step 4: Display image with boxes and caption
    plt.imshow(detected_image)
    plt.title(caption)
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
