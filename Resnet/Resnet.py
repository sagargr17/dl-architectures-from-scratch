# Paper from Deep Residual Learning for Image Recognition Kaiming He Xiangyu Zhang Shaoqing Ren Jian Sun , CVF
# Denmonstration of Resnet
# I am trying to create a net but with the 26 layers and the data set will be test of CIFAR10 dataset with 10 classification

import torch
import torchvision
from PIL import Image
import torchvision.transforms as transform
import torchinfo 
import torchmetrics
import plotly.express as px 

# from torch.utils.data import DataLoader, random_split, ConcatDataset 



# Residual Block
class ResidualBlock(torch.nn.Module):
    def __init__(self,in_channels, out_channels):
        super().__init__()
        self.in_chanel = in_channels
        self.out_channel  = out_channels 
        

        self.layer1 =torch.nn.Conv2d(in_channels=self.in_chanel, out_channels= self.out_channel, kernel_size=3, padding=1)
        self.layer2 = torch.nn.Conv2d(in_channels=self.out_channel, out_channels= self.out_channel, kernel_size=3, padding=1)
        self.relu = torch.nn.ReLU()

        self.shortcut = torch.nn.Sequential()
        if in_channels != out_channels: # projection shortcut in Eqn.(2)
            self.shortcut = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels, out_channels, kernel_size=1),
                torch.nn.BatchNorm2d(out_channels)
            )
            # print("done out channel", )
        self.bn1 = torch.nn.BatchNorm2d(self.out_channel)

        
    def forward(self,x):
        input= self.shortcut(x)  #preivious addup and channel verifier
        out = self.layer1(x)
        out  = self.bn1(out)
        out = self.relu(out)
        out  = self.bn1(out)
        out = self.layer2(out)
        out = input + out   # it is the skip connection of the residual block
        # print("skip connection", out.shape)
        out = self.relu(out)
        return out



class Resnet(torch.nn.Module):
    def __init__(self, classlen):
        super().__init__()
       
        self.initialLayer =torch.nn.Conv2d(in_channels=3, out_channels= 64, kernel_size=7, padding=1)
        self.firstblock_1 = ResidualBlock(in_channels=64, out_channels=64)
        self.firstblock_2 = ResidualBlock(in_channels=64, out_channels=64)
        self.firstblock_3 = ResidualBlock(in_channels=64, out_channels=64)

        self.secondblock_1 = ResidualBlock(in_channels=64, out_channels=128)  
        self.secondblock_2 = ResidualBlock(in_channels=128, out_channels=128)  
        self.secondblock_3 = ResidualBlock(in_channels=128, out_channels=128) 

        self.thirdblock_1 = ResidualBlock(in_channels=128, out_channels=256)  
        self.thirdblock_2 = ResidualBlock(in_channels=256, out_channels=256)  
        self.thirdblock_3 = ResidualBlock(in_channels=256, out_channels=256)  

        self.fourthblock_1 = ResidualBlock(in_channels=256, out_channels=512)  
        self.fourthblock_2 = ResidualBlock(in_channels=512, out_channels=512)  
        self.fourthblock_3 = ResidualBlock(in_channels=512, out_channels=512)  

        self.maxpooling = torch.nn.MaxPool2d(kernel_size=3, stride=1)
        self.global_pulling = torch.nn.AdaptiveAvgPool2d((3,3))
        self.dense_layer = torch.nn.Linear(in_features=512*3*3, out_features=classlen)

      
      
    def forward(self,x):
       out = self.initialLayer(x)
    #    print("out", out.shape)
       out = self.maxpooling(out)
       out = self.firstblock_1(out)
       out = self.firstblock_2(out)
       out = self.firstblock_3(out)
       print("shape", out.shape)


       out = self.maxpooling(out)



       out = self.secondblock_1(out)
       out = self.secondblock_2(out)
       out = self.secondblock_3(out)
       out = self.maxpooling(out)

       out = self.thirdblock_1(out)
       out = self.thirdblock_2(out)
       out = self.thirdblock_3(out)
       out = self.maxpooling(out)

       out = self.fourthblock_1(out)
       out = self.fourthblock_2(out)
       out = self.fourthblock_3(out)
       out = self.global_pulling(out)
       flattern_data = torch.flatten(out, start_dim=1)
       out = self.dense_layer(flattern_data)

       return out


def dataloader ():

    format = transform.Compose(
        [
          transform.ToTensor(),
          transform.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) ,
          transform.RandomHorizontalFlip(0.5)
        ]
    )

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=format,
        
    )

    train_loader = torch.utils.data.DataLoader(
    train_dataset, 
    batch_size=32, 
    shuffle=True, 
    num_workers=2
    )

    val_dataset = torchvision.datasets.CIFAR10(
            root="./data",
            train=False,
            download=True,
            transform=transform,
            
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=2
    )

    # combined_dataset = ConcatDataset([
    #     train_loader, val_loader
    # ])
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    return train_loader,val_loader,  classes


def train_model(model,epoch,   train_loader , val_loader ):
    optimizer = torch.optim.Adam(model.parameters(),lr = 1e-4 )
    criterion = torch.nn.CrossEntropyLoss()
    train_accuracy_metric= torchmetrics.Accuracy(task="multiclass",  num_classes=10).to("cuda")
    val_accuracy_metric =  torchmetrics.Accuracy(task="multiclass",  num_classes=10).to("cuda") 
    
    model.to("cuda")
    # This is the training process
    model.train()
    train_accuracy_metric.reset()
    for i in range(epoch):
        for image, labels  in train_loader : 
            print(">>>>",image.shape)
            optimizer.zero_grad()
            image, labels = image.to("cuda"), labels.to("cuda")
            result= model(image)
            loss = criterion(result,labels)

            loss.backward() 
            optimizer.step()
            print("loss item", loss.item())
            train_accuracy_metric.update(result, labels)
       
        print("Train Loss", loss.item())
        print("Train error rate", 1- train_accuracy_metric().item())

        model.eval()
        val_accuracy_metric.reset()
        with torch.no_grad(): #o gradient descent is applied 
            for image, label in val_loader:
                optimizer.zero_grad()
                image,label = image.to("cuda"), label.to("cuda")
                result = model(image)
                loss= criterion(result, label)
                val_accuracy_metric.update(result, labels)


        print("Val Loss", loss.item())
        print("Val error rate", 1- val_accuracy_metric().item())
        # print("Epoch Train Accuracy", )



        

    return model


def fine_tune(model, lr , epoch ,train_loader ,  val_loader):
    # after upgrading i will update the 
    pass 




if __name__ == "__main__":

    train_loader, val_loader , classes = dataloader()
    
    model = Resnet(classlen=len(classes))
    result = train_model(model=model, epoch=10, train_loader=train_loader, val_loader=val_loader)

    
    torch.save(model.state_dict(), "Resnet.pth")
    

    