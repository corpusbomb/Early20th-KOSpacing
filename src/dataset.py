import torch
from torch.utils.data import Dataset
import pickle

class Vocabulary:
    def __init__(self):
        self.char2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2char = {0: '<PAD>', 1: '<UNK>'}
        self.idx = 2

    def add_char(self, char):
        if char not in self.char2idx:
            self.char2idx[char] = self.idx
            self.idx2char[self.idx] = char
            self.idx += 1

    def __len__(self):
        return len(self.char2idx)

    def encode(self, text):
        return [self.char2idx.get(c, self.char2idx['<UNK>']) for c in text]
    
    def decode(self, indices):
        return [self.idx2char.get(i, '<UNK>') for i in indices]

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)

class SpacingDataset(Dataset):
    def __init__(self, file_path, vocab=None, max_len=200):
        self.data = []
        self.max_len = max_len
        
        # Build or use existing vocab
        self.vocab = vocab if vocab else Vocabulary()
        self.is_train = vocab is None 
        
        print(f"Loading data from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split('\t')
                if len(parts) != 2: continue
                
                # We expect formatted as: "Source\tTarget"
                # But to be safe and consistent, we rely on Target ("아침 해가") to generate labels
                target_sent = parts[1]
                
                if self.is_train:
                    for char in target_sent:
                        if char != ' ':
                            self.vocab.add_char(char)
                
                self.data.append(target_sent)
        
        print(f"Loaded {len(self.data)} sentences.")
        if self.is_train:
            print(f"Vocabulary size: {len(self.vocab)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        target = self.data[idx]
        
        chars = []
        labels = []
        
        # Label generation logic: 
        # If a char is followed by space in target, label=1, else 0.
        
        for i, char in enumerate(target):
            if char == ' ':
                if labels:
                    labels[-1] = 1 # Mark previous char as 'space needed after'
                continue
            
            chars.append(char)
            # Default label is 0. Will be set to 1 if next char loop iteration sees a space.
            # But what if the sentence ends? logic holds (last char label 0).
            # What if sentence ends with space? Usually stripped, but if not, logic holds.
            labels.append(0)
            
        # Truncate
        if len(chars) > self.max_len:
            chars = chars[:self.max_len]
            labels = labels[:self.max_len]
            
        input_ids = self.vocab.encode(chars)
        
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.float)

def collate_fn(batch):
    # Sort by length for potentially better packing (optional), but here just padding
    # batch is list of tuples (input_ids, labels)
    
    inputs, labels = zip(*batch)
    
    lengths = torch.tensor([len(x) for x in inputs], dtype=torch.long)
    
    # Pad sequences
    inputs_padded = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=0) # 0 is <PAD>
    labels_padded = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=0) # 0 is non-space (and pad)
    
    return inputs_padded, labels_padded, lengths
