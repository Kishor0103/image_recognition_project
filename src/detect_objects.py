import torch
from PIL import Image
from torchvision import models, transforms

model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

transform = transforms.Compose([
    transforms.ToTensor()
])

image = Image.open("data/input_images/sample.jpg")
img_tensor = transform(image)
with torch.no_grad():
    preds = model([img_tensor])

labels = preds[0]['labels']
scores = preds[0]['scores']

print(labels, scores)
