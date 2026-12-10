import torch
from torchvision.models import vgg16 , VGG16_Weights
from PIL import Image
import torchvision.transforms as transform
import torchvision.transforms.functional as TF
import torchvision
import torchinfo



class RPN(torch.nn.Module):
    def __init__(self , num_anchors=5 ):

        super().__init__()
        self.num_anchors = num_anchors

        #this is the layer for making the equal size 
        self.spatial_layer =torch.nn.ReLU(torch.nn.Conv2d(in_channels=32,out_channels=512, kernel_size=3))

        self.cls_layer =   torch.nn.Conv2d(in_channels=512, out_channels=num_anchors*2, kernel_size=1) 
        #above we are setting kernel size 1 , as it have to move checking one pexel 

        self.reg_layer= torch.nn.Conv2d(in_channels=512,out_channels=num_anchors*4, kernel_size=1)

    def forward(self, feature_map):

        out = self.spatial_layer(feature_map)

        cls_layer = self.cls_layer(out)

        reg_layer = self.reg_layer(out)

        return cls_layer, reg_layer 



class VGG16_CNN(torch.nn.Module) :
    def __init__(self):
        super().__init__() 
        # self.input = input
        # i am using 
        self.model = vgg16(VGG16_Weights.DEFAULT)
        self.features = torch.nn.Sequential(*list(self.model.features.children())[:-1])


    def forward(self, input):
        
        out= self.features(input)
        
        
        return out



class CustomFasterRCNN(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_model= VGG16_CNN()
        self.RPN = RPN()


    def forward(self, image):
        feature_map = self.base_model(image)
        rpn = self.RPN(feature_map)

        return rpn 

    

def train(model, train_loader, val_loader,lr):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.SGD(lr=lr,params=model.parameters())
    criterion = torch.nn.CrossEntropyLoss()



    model.train()
    for epoch in range(5):
        for image , target in train_loader:
            optimizer.zero_grad()
            image, target  = image.to(device), target.to(device)
            
            print("result", image.shape)
            result= model(image)
            loss = criterion(result, target)
            loss.backward()
            optimizer.step()


        model.eval()
        with torch.no_grad():
            optimizer.zero_grad()
            for image , target in val_loader:
                    image, target  = image.to(device), target.to(device)
                    result= model(image)
                    
                    loss = criterion(result, target)
            print("LOSSS", result)

    torch.save(model.state_dict())   #store the parameters 
                

def get_data_sets():
    format = transform.Compose(
        [   transform.Resize((224, 224)),
            transform.ToTensor(),
            transform.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) ,
            transform.RandomHorizontalFlip(0.5)
        ]
    )

    train_dataset = torchvision.datasets.CIFAR10(
        transform= format,
        train=True,
        download=True,
        root="./data"
        )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2

    )

    val_dataset = torchvision.datasets.CIFAR10(
            transform= format,
            train=False,
            download=True,
            root="./data",
            
    
    
        )
    val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=2

        )
    return train_loader , val_loader



if  __name__ == "__main__":    
    train_loader ,  val_loader = get_data_sets()

    base_model = CustomFasterRCNN()
    print("summary",torchinfo.summary(base_model))
    # train(base_model, train_loader=train_loader, val_loader=val_loader, lr =0.02)







# after the GPU detection is done  ? 


