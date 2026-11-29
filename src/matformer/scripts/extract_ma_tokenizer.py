"""
One-time setup: extract MA's SMILES tokenizer from the Zenodo preprocessor pickle
and save it to disk so matformer can load it via AutoTokenizer.from_pretrained().

Usage (run on the pod):
    python -m matformer.scripts.extract_ma_tokenizer \
        --pkl  /app/results/checkpoints/alberts/preprocessor.pkl \
        --out  /app/data/smiles_ir/ma_tokenizer

After running, update config.yaml:
    smiles_vocab_size: <printed vocab_size>
    tokenizer:
      _target_: transformers.AutoTokenizer.from_pretrained
      pretrained_model_name_or_path: /app/data/smiles_ir/ma_tokenizer
"""

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", required=True, help="Path to preprocessor.pkl from Zenodo")
    parser.add_argument("--out", required=True, help="Directory to save the tokenizer")
    args = parser.parse_args()

    print(f"Loading preprocessor from: {args.pkl}")
    data_config, preprocessors = pd.read_pickle(args.pkl)

    if "Smiles" not in preprocessors:
        print(f"Available keys: {list(preprocessors.keys())}")
        raise KeyError("'Smiles' key not found in preprocessors dict")

    tokenizer = preprocessors["Smiles"]
    print(f"Tokenizer type: {type(tokenizer).__name__}")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"BOS id: {tokenizer.bos_token_id}, EOS id: {tokenizer.eos_token_id}, PAD id: {tokenizer.pad_token_id}")

    tokenizer.save_pretrained(args.out)
    print(f"\nTokenizer saved to: {args.out}")
    print(f"\nNext: update config.yaml →")
    print(f"  smiles_vocab_size: {tokenizer.vocab_size}")
    print(f"  tokenizer:")
    print(f"    _target_: transformers.AutoTokenizer.from_pretrained")
    print(f"    pretrained_model_name_or_path: {args.out}")


if __name__ == "__main__":
    main()
    
### OR, just directly in the pod

'''
python3 -c "                                               
import pickle

class AnyObject:
    def __init__(self, *args, **kwargs): pass
    def __getattr__(self, name): return AnyObject()
    def __call__(self, *args, **kwargs): return AnyObject()
class StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError, ModuleNotFoundError):
            return AnyObject

with open('/app/data/smiles_ir/preprocessor.pkl', 'rb') as f:
    data_config, preprocessors = StubUnpickler(f).load()

tok = preprocessors['Smiles']
print('type:', type(tok))
print('vocab_size:', tok.vocab_size)
tok.save_pretrained('/app/data/smiles_ir/ma_tokenizer')
print('saved')
"
'''
