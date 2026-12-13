# THis is n-gram used for predecting the words by finding the probability with respect to a specific words .

from collections import Counter,defaultdict

def training (corpus):

    c = Counter()
    splited_corpus = corpus.split()
    pairs = [(splited_corpus[i], splited_corpus[i+1]) for i in  range(len(splited_corpus)-1)]
    for i in pairs:
        c[i]+=1


    return c   


def encoder (enter_text,c, word_len):
  
    counter_value = 0
    respond = ""
    print(c)

    for iter in range(word_len):
        for i in c:
                if(i[0] == enter_text):
                    if(c[(i[0], i[1])]> counter_value):
                        counter_value = c[(i[0], i[1])]
                        if(len(respond.split()) > word_len ):
                             print(respond)
                             return  respond

                        
                        respond =respond + " "  + " " + i[1]
                        enter_text = i[1]
        counter_value = 0


    return   respond




if __name__ == "__main__":

    raw_corpus = "hey guys my name is sagar and i love to play the game hey guys hey sagar game and  game and "
    c =  training(raw_corpus)
    
    enter_text = input(str("Enter the text ?"))
    result = encoder(enter_text=enter_text,c=c,word_len=7)
    print("\n")

    print("GOVINDA: ",enter_text+result)




    
    




    
