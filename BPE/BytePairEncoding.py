#BPE 
# it is the replication of the NLP for tokenization(words to number) of the words .
from collections import Counter
import random
from tokenizers import Tokenizer
import regex as re 


# this is the tokeizer for the code 
def pre_tokenizer(corpus):
    pat = re.compile( 
        r"'s|'t|'re|'ve|'m|'ll|'d|"
        r" ?\p{L}+|"
        r" ?\p{N}+|"
        r" ?[^\s\p{L}\p{N}]+|"
        r"\s+(?!\S)|\s+" #eleminnates for the white space  
    )

    r = pat.findall(corpus)
    return r


def merger(pair_counts,character_list): #this will creates pairs of character of the closest character 
    max_value_pair = max(pair_counts, key=pair_counts.get) 


    for _,i in enumerate(character_list):
        for __,j in enumerate(i):            
            if((len(i)-__)>1):
                if(i[__]+i[__+1] == max_value_pair[0]+max_value_pair[1]):
                        character_list[_][__] = max_value_pair[0]+max_value_pair[1]

                        character_list[_].remove(character_list[_][__+1])

    # print("max value pairs",max_value_pair, pair_counts[max_value_pair])
    # print("merged value",character_list)                            
    return  character_list  , pair_counts[max_value_pair]
  
            



def max_character_counter(character_list):
    pair_counts = Counter() # it is empty dictionery which also have the power of counting the repeated key values

    # def  characterfragm
    for word in character_list:
        for pair in zip(word, word[1:],):
            # print(pair)
            pair_counts[pair] += 1 #it increases the 

    return pair_counts 


def encoder (vocab):
    # here will be generalization code  for the unseed data
    pass

    # return token_to_id, id_to_token


def training_BPE(corpus):
    pre_tokenized_pairs = pre_tokenizer(corpus=corpus)
    # print(pre_tokenized_pairs)
    isRun = 0
    fragmented_corpus = [list(words) for words in pre_tokenized_pairs]
    while(isRun<1):
        # print("1",fragmented_corpus)
        print(fragmented_corpus[0])
        pair_counts = max_character_counter(fragmented_corpus)
        merged_result, max_pair_value = merger(pair_counts=pair_counts, character_list=fragmented_corpus)
        # print("$$$$$$$", max_pair_value)
        if(max_pair_value<2):
            print(max_pair_value)
            isRun+=1
        fragmented_corpus = merged_result
        # print("2",merged_result)

    token_to_id = [ {_ : val} for _,val  in enumerate(merged_result) for val in val]
    print("result>>>>>",token_to_id)
    
    # id_to_token = {idx: token for token, idx in token_to_id.items()}

    return merged_result   
    
if __name__ == "__main__":
    
    raw_corpus = "sagar gahatraj is my nanme" \
    "he is good boy" \
    "always love to play the games and dance every wehrre he'is"

    final_vocab = training_BPE(raw_corpus)

    

   
    



    

    

