import torch
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import os 

def train_tokenizer():

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()


    trainer = BpeTrainer(
        vocab_size=5000, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
    )
    tokenizer.train(files=["/home/icave/Documents/AI/dl-architectures-from-scratch/AttentionMechanism/data/stories.txt"], trainer=trainer)

    tokenizer.save("bpe_tokenizer.json")
    return tokenizer

def get_tokenizer(save_path="bpe_tokenizer.json"):
    if os.path.exists(save_path):
        return Tokenizer.from_file(save_path)

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=5000, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
    )
    tokenizer.train(
        files=[
            "/home/icave/Documents/AI/dl-architectures-from-scratch/AttentionMechanism/data/stories.txt"
        ],
        trainer=trainer,
    )
    tokenizer.save(save_path)
    return tokenizer

    
class Embeder(torch.nn.Module):
    def __init__(self, prompt_idx):
            super().__init__() 
            self.prompt_idx = prompt_idx 
    
            self.embedding_vector = torch.nn.Embedding(num_embeddings=len(prompt_idx),embedding_dim=512) # dimensional values Vaswani et al., 2017
          
    
    
    def forward(self): 
            out = self.embedding_vector(self.prompt_idx)
            return out
            

class HeadPointer(torch.nn.Module):
    def __init__(self):
        super().__init__() 
        

        self.qi =  torch.nn.Linear(in_features=512, out_features=64) # dimensional values Vaswani et al., 2017
        self.kj =  torch.nn.Linear(in_features=512, out_features=64) # dimensional values Vaswani et al., 2017
        self.vj =  torch.nn.Linear(in_features=512, out_features=64) # dimensional values Vaswani et al., 2017

    def forward(self,xi, xj): 
        qi = self.qi(xi)
        kj = self.kj(xj)
        vj = self.vj(xj)

        # print(xi.shape)
        # print(qi.shape, kj.shape, vj.shape)

        score = qi@kj.T / 8      # value of 8 from the Vaswani et al., 2017  squareroot of the dk 
        # print("SCORE:: ",score)
        
        scalar_weight = torch.softmax(score, dim=0)
        return scalar_weight

        
class Head(torch.nn.Module):
    def __init__(self, embeded_vector):
        super().__init__() 
        self.wo = torch.nn.Linear(in_features=512,out_features=512)
        self.embeded_vector  = embeded_vector
        self.pointer = HeadPointer()
        
    def forward(self):
        heads = []
        for i in range(self.embeded_vector.shape[0]):
            xi = self.embeded_vector[i]                      # current token
            xj = self.embeded_vector[: i + 1]    
            heads.append(self.pointer(xi, xj))



        # head_sum = [i for i in embeded_vector]
        print(heads)


        # print("Head Sum:::",head_sum)
        # return head_sum

              
if __name__ == "__main__":
    #it gives me the token of the corpus the BPE is trained with tiny stories
    # prompt = input(str("Enter the Prompt ?"))
    tokenizer = get_tokenizer("bpe_tokenizer.json")
    encoded = tokenizer.encode("hi how are you i am fine what about you?")  
    input_ids_tensored = torch.tensor(encoded.ids, dtype=torch.long)
    
    embeded_vector = Embeder(input_ids_tensored)
    
    
    


    head = Head(embeded_vector=embeded_vector.embedding_vector.weight)
    heads = head()
    # print(heads)
    
    
    



    

    


