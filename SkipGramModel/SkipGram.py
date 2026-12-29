import torch
from torch.utils.data import DataLoader, Dataset

# corpus = """I am coming home tomorrow around 6 pm , my name is janak love football
#             I also loves to play futsal and i walk around everyday . i have friends and alwawys we play cra
#             jokes dance and do wahtever we love so we are excited . i also love to program and write codes
#             i love to understand how technology is working under the hood in low level . make me curiosu
# """.split()

with open("/home/icave/Documents/AI/dl-architectures-from-scratch/AttentionMechanism/data/stories.txt", "r", encoding="utf-8") as f:
     corpus = f.read()

def build_vocab(tokens):
    vocab = sorted(set(tokens))
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    idx_to_word = {i: word for i, word in enumerate(vocab)}
    return word_to_idx, idx_to_word


def make_pairs(tokens, word_to_idx, window_size=5):
    pairs = []
    for i, target_word in enumerate(tokens):
        target_idx = word_to_idx[target_word]
        start = max(0, i - window_size)
        end = min(len(tokens), i + window_size + 1)
        for j in range(start, end):
            if i != j:
                context_idx = word_to_idx[tokens[j]]
                pairs.append((target_idx, context_idx))
    return pairs


class SkipGramDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        target, context = self.pairs[idx]
        return torch.tensor(target, dtype=torch.long), torch.tensor(context, dtype=torch.long)


class SkipGramModel(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.in_embed = torch.nn.Embedding(vocab_size, embedding_dim)
        self.out_proj = torch.nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, target_word):
        hidden = self.in_embed(target_word)
        print("embeded data",hidden)
        logits = self.out_proj(hidden)
        return logits


def train_model(model, dataloader, lr=0.01, epochs=50):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for target, context in dataloader:
            optimizer.zero_grad()
            logits = model(target)
            print("result....")

            loss = criterion(logits, context)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {total_loss / len(dataloader):.4f}")
    return model


def evaluate_sample(model, dataloader, idx_to_word):
    model.eval()
    targets, _ = next(iter(dataloader))
    with torch.no_grad():
        logits = model(targets)
        print("LOGISTSSS", logits)
        preds = torch.argmax(logits, dim=1)
    for t, p in zip(targets, preds):
        print(f"Center: '{idx_to_word[t.item()]}' -> Top predicted context: '{idx_to_word[p.item()]}'")


if __name__ == "__main__":
    word_to_idx, idx_to_word = build_vocab(corpus)
    pairs = make_pairs(corpus, word_to_idx, window_size=5)
    loader = DataLoader(SkipGramDataset(pairs), batch_size=8, shuffle=True)

    mode = "T"
    if mode == "T":
        model = SkipGramModel(vocab_size=len(word_to_idx), embedding_dim=16)
        trained_model = train_model(model, loader, lr=0.01, epochs=50)
        torch.save({
            "model_state": trained_model.state_dict(),
            "word_to_idx": word_to_idx,
            "idx_to_word": idx_to_word,
        }, "skipGram.pth")
    elif mode == "G":
        checkpoint = torch.load("skipGram.pth", weights_only=True)
        saved_idx_to_word = checkpoint["idx_to_word"]
        model = SkipGramModel(vocab_size=len(saved_idx_to_word), embedding_dim=16)
        model.load_state_dict(checkpoint["model_state"])
        evaluate_sample(model, loader, saved_idx_to_word)