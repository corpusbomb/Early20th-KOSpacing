import os
import glob
from tqdm import tqdm
from inference import SpacingCorrector

def run_batch_inference(input_root, output_root, model_dir=None):
    """
    Batch processes all text files in input_root and saves corrected versions to output_root.
    Maintains directory structure.
    
    Args:
        input_root (str): Root directory containing source text files.
        output_root (str): Root directory to save corrected files.
        model_dir (str, optional): Directory containing 'best_model.pth' and 'vocab.pkl'. 
                                   Defaults to standard path.
    """
    if model_dir is None:
        # Default path relative to this script or fixed path
        model_dir = r"d:/00_학술연구교수/띄어쓰기모델구축/models"
    
    model_path = os.path.join(model_dir, "best_model.pth")
    vocab_path = os.path.join(model_dir, "vocab.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        print(f"Error: Model or Vocab not found in {model_dir}")
        return

    print("Initializing Model...")
    corrector = SpacingCorrector(model_path, vocab_path)
    
    # Recursively find all txt files
    print(f"Scanning files in {input_root}...")
    files = glob.glob(os.path.join(input_root, "**/*.txt"), recursive=True)
    
    print(f"Found {len(files)} files to process.")
    
    if not files:
        print("No .txt files found.")
        return

    for file_path in tqdm(files, desc="Batch Processing"):
        # Calculate relative path to maintain structure
        rel_path = os.path.relpath(file_path, input_root)
        out_path = os.path.join(output_root, rel_path)
        
        # Create destination directory
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            with open(out_path, 'w', encoding='utf-8') as f:
                for line in lines:
                    line = line.strip()
                    if not line:
                        f.write("\n")
                        continue
                    
                    # Correct spacing
                    corrected = corrector.correct(line)
                    f.write(corrected + "\n")
                    
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    print("Batch processing complete.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Batch Korean Spacing Correction")
    parser.add_argument('--input_dir', type=str, required=True, help="Input directory path")
    parser.add_argument('--output_dir', type=str, required=True, help="Output directory path")
    parser.add_argument('--model_dir', type=str, required=False, help="Model directory path")
    
    args = parser.parse_args()
    
    run_batch_inference(args.input_dir, args.output_dir, args.model_dir)
