from torchvision.models import   resnet101 , ResNet101_Weights , ResNet
from PIL import Image
import torchvision.transforms.functional as TF
import torch


basemodle = resnet101(ResNet101_Weights.DEFAULT )

# It is the image 
image = Image.open("/home/icave/Documents/AI/ComputerVision/CNN/FoodClassifier/GeneralizationImages/chiya.jpeg")
tensor_image = TF.to_tensor(image).unsqueeze(0)



with torch.no_grad():
    logits  = basemodle(tensor_image)

    # for i in logits() 


probabilities = torch.softmax(logits, dim=1)



predicted_class = torch.argmax(probabilities, dim=1).item()
print(predicted_class)
