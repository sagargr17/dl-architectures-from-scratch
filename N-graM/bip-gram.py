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
    # print(c)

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

    raw_corpus = """A cow is a domestic animal. Cows are one of the most innocent animals who are very harmless. People keep cows at their homes for various benefits. Cows are four-footed and have a large body. It has two horns, two eyes plus two ears and one nose and a mouth. Cows are herbivorous animals. They have a lot of uses to mankind. In fact, farmers and people keep cows at their homes for the same purposes.The most important thing is that cows give us milk. They are an essential source of milk for mankind. The milk given by cows helps us in staying healthy and strong. Milk has a lot of benefits which keeps various illnesses away. Moreover, it also enhances our immune system. The milk also produces a lot of products like butter, cream, curd, cheese and more.

Even the cow dung is used for many purposes. People use it as a really rich fertilizer. In addition, cow dung is also an efficient producer of fuel and biogas. Cow dung is also used as an insect repellent. Plus, people also use it as abuilding material and raw material for paper making.

Cows are considered to be a sacred animal in the Hindu religion. The ardent followers of religion worship this animal like a Goddess. A cow has been honored with the status of a mother in Hinduism. This is why people refer to it as ‘Gau Mata’ which translates to Mother Cow.

"""

    with open("/home/icave/Documents/AI/dl-architectures-from-scratch/AttentionMechanism/data/stories.txt", "r", encoding="utf-8") as f:
     corpus = f.read()

    c =  training(raw_corpus)
    
    enter_text = input(str("Enter the text ?"))
    result = encoder(enter_text=enter_text,c=c,word_len=20)
    print("\n")

    print("GOVINDA: ",enter_text+result)
