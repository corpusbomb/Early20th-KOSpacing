import torch
import os
import argparse
from dataset import Vocabulary
from model import SpacingModel

class SpacingCorrector:
    def __init__(self, model_path, vocab_path, embedding_dim=64, hidden_dim=128, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        print(f"Loading vocabulary from {vocab_path}...")
        self.vocab = Vocabulary.load(vocab_path)
        
        print(f"Loading model from {model_path}...")
        self.model = SpacingModel(len(self.vocab), embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        print("Model loaded successfully.")

    def correct(self, text):
        """
        Corrects spacing for a single string.
        Removes all existing spaces first, then applies model prediction.
        """
        if not text:
            return ""
            
        # 전처리: 공백 제거 (모델은 띄어쓰기가 없는 입력을 가정)
        clean_text = text.replace(" ", "").replace("\t", "").replace("\n", "")
        if not clean_text:
            return ""
            
        # 모델 입력 제한 길이 처리? (일단 길면 나눠서 처리하거나, RNN이라 길어도 되지만 메모리 이슈)
        # 여기서는 간단히 긴 텍스트는 100자씩 끊어서 처리 (안전하게)
        # 하지만 끊는 위치가 애매하면 문맥이 끊김. 
        # LSTM은 stateful하지 않게 여기선 구현했으므로(배치 단위), 너무 길면 잘라야 함.
        # 편의상 150자(학습시 MAX_LEN) 단위로 슬라이딩 윈도우나 단순 청크?
        # 실제 사용시 문장 단위로 들어오면 좋지만, 통으로 들어오면...
        
        # 단순 청킹 (Chunking) 전략 사용
        chunk_size = 150
        chunks = [clean_text[i:i+chunk_size] for i in range(0, len(clean_text), chunk_size)]
        
        corrected_chunks = []
        
        for chunk in chunks:
            input_ids = self.vocab.encode(chunk)
            inputs = torch.tensor([input_ids], dtype=torch.long).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(inputs) # (1, seq_len)
                preds = (outputs > 0.5).squeeze(0).cpu().tolist()
                
            result = []
            for i, char in enumerate(chunk):
                result.append(char)
                # 마지막 글자 뒤에 띄어쓰기 1이면? 다음 청크와 이어질 때 띄어씀.
                if i < len(preds) and preds[i] == 1:
                    result.append(" ")
            
            corrected_chunks.append("".join(result))
            
        return "".join(corrected_chunks).strip()

    def correct_file(self, input_file, output_file):
        """
        Reads input_file line by line, corrects spacing, and writes to output_file.
        """
        print(f"Processing {input_file} -> {output_file}...")
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8') as f_out:
            
            lines = f_in.readlines()
            for idx, line in enumerate(lines):
                line = line.strip()
                if not line:
                    f_out.write("\n")
                    continue
                
                corrected = self.correct(line)
                f_out.write(corrected + "\n")
                
                if (idx + 1) % 100 == 0:
                    print(f"Processed {idx + 1}/{len(lines)} lines...")
                    
        print("Done.")

def main():
    parser = argparse.ArgumentParser(description="Korean Spacing Correction Inference")
    parser.add_argument('--input', type=str, required=False, help="Input text file path")
    parser.add_argument('--output', type=str, required=False, help="Output text file path")
    parser.add_argument('--text', type=str, required=False, help="Single text string to correct")
    parser.add_argument('--model_dir', type=str, default=r"d:/00_학술연구교수/띄어쓰기모델구축/models", help="Directory containing model and vocab")
    
    args = parser.parse_args()
    
    model_path = os.path.join(args.model_dir, "best_model.pth")
    vocab_path = os.path.join(args.model_dir, "vocab.pkl")
    
    corrector = SpacingCorrector(model_path, vocab_path)
    
    if args.input and args.output:
        corrector.correct_file(args.input, args.output)
    elif args.text:
        result = corrector.correct(args.text)
        print("-" * 30)
        print(f"Input : {args.text}")
        print(f"Output: {result}")
        print("-" * 30)
    else:
        # Interactive mode
        print("Entering interactive mode. Type 'q' to quit.")
        while True:
            text = input("Enter text: ")
            if text.lower() == 'q':
                break
            result = corrector.correct(text)
            print(f"Corrected: {result}")

if __name__ == '__main__':
    main()
