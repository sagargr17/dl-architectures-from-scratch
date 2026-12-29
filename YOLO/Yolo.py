# we are gennerating the output tensor from convulation 7x7x30 because lack of hardware resources 
# this is the demonstration of the unified detection of yolo after the connvulation layer 

import torch
from torchvision.transforms import  transforms as transform
import torchvision
import torchinfo
from PIL import Image
import torch.nn.functional as F


# Dataset 
def get_data_sets():
    format = transform.Compose(
        [   
            transform.Resize((448, 448)), # resize the image
            transform.ToTensor(),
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


# backbone  of the yolo
def conv_creator(in_channels,out_channels, kernel_size,stride=1):
    padding = kernel_size // 2
    
    return  [torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels , 
                             stride=stride,kernel_size=kernel_size, padding=padding), torch.nn.LeakyReLU(0.1)]


def max_pool_creator(kernal_size=2, stride=2):
    return  torch.nn.MaxPool2d(kernel_size=kernal_size, stride=stride)




# Custom Custom YOLOV1 BackBone ...
class YOLOV1(torch.nn.Module):
    def __init__(self):
        super().__init__()

        block1 =[*conv_creator(in_channels=3, out_channels=64, stride=2, kernel_size=7), max_pool_creator()]
        block2 =[*conv_creator(in_channels=64, out_channels=192,  kernel_size=3) , max_pool_creator()]


        block3_0 = conv_creator(in_channels=192, out_channels=128, kernel_size=1) 
        block3_1 = conv_creator(in_channels=128, out_channels=256,  kernel_size=3) 
        block3_2 = conv_creator(in_channels=256, out_channels=256,  kernel_size=1) 
        block3_3 = conv_creator(in_channels=256, out_channels=512,  kernel_size=3) 
        
        block3 = [*block3_0, *block3_1, *block3_2, *block3_3, max_pool_creator()]

        # Block x4 
        block4=[]
        for i in range(4):
            block4+=(*conv_creator(in_channels=512, out_channels=256,  kernel_size=1) ,
                            *conv_creator(in_channels=256, out_channels=512,  kernel_size=3))
            
            

        # print("block 4 ",block4)
        block4 += ( *conv_creator(in_channels=512, out_channels=512,  kernel_size=1 ),
                    *conv_creator(in_channels=512, out_channels=1024,  kernel_size=3 ), 
                    max_pool_creator() )

        block5 =[]
        for j in range(2):
            block5+= (*conv_creator(in_channels=1024, out_channels=512, kernel_size=1) ,
                       *conv_creator(in_channels=512, out_channels=1024,  kernel_size=3))


        block5+=[*conv_creator(in_channels=1024, out_channels=1024,  kernel_size=3),
                  *conv_creator(in_channels=1024,  out_channels=1024,  kernel_size=3, stride=2)]

        block6 = []
        block6+=[*conv_creator(in_channels=1024, out_channels=1024,  kernel_size=3),
                  *conv_creator(in_channels=1024,  out_channels=1024,  kernel_size=3)]

        
        # tail
        # self.feature = torch.nn.Sequential(*block1,*block2,*block3, *block4, *block5, *block6)
        self.neck = torch.nn.Sequential(*block1,*block2,*block3, *block4, *block5, *block6 )
        
                
        self.head =torch.nn.Sequential(
            torch.nn.Flatten(),                       
            torch.nn.Linear(7*7*1024, 4096),      
            torch.nn.LeakyReLU(0.1),
            torch.nn.Dropout(0.5),                    
            torch.nn.Linear(4096, 7 * 7 * 30),        
        )

    #forward     
    def forward(self,x):
        out = self.neck(x)
        print(out, out.shape)
        out = self.head(out)
        out  = out.reshape(-1,30,7,7)

        
        
        return out


# it is                     
def cell_to_image(box):  
    S = 7 , # as in the paper ther there  is 7 
    idx = torch.arange(S, device=box.device, dtype=box.dtype)
    row, col = idx.view(S, 1, 1), idx.view(1, S, 1)
    cx = (col + box[..., 0]) / S
    cy = (row + box[..., 1]) / S
    return torch.stack([cx, cy, box[..., 2], box[..., 3]], dim=-1)




def iou_cxcywh(a, b):
    ax0, ax1 = a[..., 0] - a[..., 2] / 2,  a[..., 0] + a[..., 2] / 2
    ay0, ay1 = a[..., 1] - a[..., 3] / 2, a[..., 1] + a[..., 3] / 2
    bx0, bx1 = b[..., 0] -   b[..., 2] / 2, b[..., 0] + b[..., 2] / 2
    by0, by1 = b[..., 1] - b[..., 3] / 2, b[..., 1] + b[..., 3] / 2
    iw = (torch.min(ax1, bx1) - torch.max(ax0, bx0)).clamp(min=0)
    ih = (torch.min(ay1, by1) - torch.max(ay0, by0)).clamp(min=0)
    inter = iw * ih
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter
    return inter / union.clamp(min=1e-2)



# Yolo Loss for object detection for a single stage detector 
def yolo_loss(pred, target, l_coord=5.0, l_noobj=0.5):
    N = pred.shape[0]
    obj = target[..., 4].bool()                                 
    t_box = target[..., 0:4].unsqueeze(3)                        
    t_cls = target[..., 5:]  
    p_box = torch.stack([pred[..., 0:5], pred[..., 5:10]], dim=3) 
    p_cls = pred[..., 10:]
 
   
    ious = iou_cxcywh(cell_to_image(p_box[..., :4]), cell_to_image(t_box)).detach()
    resp = F.one_hot(ious.argmax(dim=3), 2).bool() & obj.unsqueeze(3)   
    noobj = ~resp                       
 
    pb, tb = p_box[..., :4], t_box.expand_as(p_box[..., :4])
    xy = ((pb[..., 0:2] - tb[..., 0:2]) ** 2).sum(-1)
    wh = ((pb[..., 2:4].clamp(min=1e-6).sqrt() - tb[..., 2:4].sqrt()) ** 2).sum(-1)
    coord_loss = l_coord * ((xy + wh) * resp).sum()
 
    conf = p_box[..., 4]
    obj_loss = (((conf - ious) ** 2) * resp).sum()
    noobj_loss = l_noobj * ((conf ** 2) * noobj).sum()
    cls_loss = (((p_cls - t_cls) ** 2).sum(-1) * obj).sum()
 
    return (coord_loss + obj_loss + noobj_loss + cls_loss) / N
 

    


def train(model,train_loader,val_loader, epoch = 10, lr = 0.01):
    model.to("cuda").train()
    optimizer = torch.optim.Adam(params=model.parameters(), lr = lr)
    
    optimizer.zero_grad()
    for i in range(epoch):
        for image , target in train_loader:
            image , target = image.to("cuda") , target.to("cuda")
            pred = model(image)
            loss = yolo_loss(model, target=target)
            loss.backward()
            optimizer.step()

        print(loss.item())


        for image , target in val_loader:
            for image , target in train_loader:
                        image , target = image.to("cuda") , target.to("cuda")
                        pred = model(image)
                        loss = yolo_loss(model, target=target)
                        loss.backward()
                        optimizer.step()

    return model


if __name__ == "__main__":
    model = YOLOV1()
    train_loader ,  val_loader= get_data_sets()


    model = train(model=model,train_loader=train_loader, val_loader=val_loader )
    torch.save(model.state_dict(), "YOLOV1.pth")
    print("complete")


    # Here below will be the generalization code 

    
    
