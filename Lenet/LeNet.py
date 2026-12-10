# Here we are following the LeNet ARchitecture for the devanagari texts to show how it performs 
# Lenet is a Lachun early architecture created for the hadnwritten text identification
# in around 1885

#PS : Under construction , will be updated later 



import torch 


class LeNetArch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        
    def forward(self, x):

        print(x)


model = LeNetArch()
model.forward("Asdasd")


