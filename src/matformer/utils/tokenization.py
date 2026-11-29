import json
import collections
import warnings
import torch
from typing import List, Optional, Any

from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

class TokenizerWrapper:
    """
    Normalizes SmilesTokenizer, APETokenizer, and HuggingFace AutoTokenizer
    to a consistent interface.

    Guarantees that bos_token_id, eos_token_id, pad_token_id, and vocab_size
    are always valid integers (never None) regardless of the underlying tokenizer.

    Resolution order:
      bos_token_id : bos_token_id → cls_token_id → eos_token_id (GPT fallback)
      eos_token_id : eos_token_id → sep_token_id → convert_tokens_to_ids(eos_token)
                     → common EOS strings → 0 with warning (max_len is the backstop)
      pad_token_id : pad_token_id → eos_token_id  (standard GPT-style fallback)
    """

    def __init__(self, tokenizer: Any, vocab_path: Optional[str] = None):
        self._tok = tokenizer
        if vocab_path and hasattr(tokenizer, 'load_vocabulary'):
            tokenizer.load_vocabulary(vocab_path)
        self.bos_token_id: int = self._resolve_bos()
        self.eos_token_id: int = self._resolve_eos()
        self.pad_token_id: int = self._resolve_pad()

    def _resolve_bos(self) -> int:
        for attr in ('bos_token_id', 'cls_token_id'):
            v = getattr(self._tok, attr, None)
            if v is not None:
                return int(v)
        # GPT-style tokenizers have no explicit BOS; use EOS as the seed token
        return self._resolve_eos()

    def _resolve_eos(self) -> int:
        # 1. Standard attribute names
        for attr in ('eos_token_id', 'sep_token_id'):
            v = getattr(self._tok, attr, None)
            if v is not None:
                return int(v)
        # 2. PreTrainedTokenizerFast may expose eos_token (string) but not eos_token_id;
        #    resolve via convert_tokens_to_ids if available.
        eos_str = getattr(self._tok, 'eos_token', None)
        if eos_str is not None and hasattr(self._tok, 'convert_tokens_to_ids'):
            v = self._tok.convert_tokens_to_ids(eos_str)
            unk = getattr(self._tok, 'unk_token_id', None)
            if v is not None and v != unk:
                return int(v)
        # 3. Try common EOS token strings in the vocabulary
        _common_eos = ('</s>', '<eos>', '<EOS>', '[EOS]', '<|endoftext|>')
        if hasattr(self._tok, 'convert_tokens_to_ids'):
            unk = getattr(self._tok, 'unk_token_id', None)
            for tok_str in _common_eos:
                v = self._tok.convert_tokens_to_ids(tok_str)
                if v is not None and v != unk:
                    return int(v)
        # 4. Give up gracefully — generation will stop via max_len
        warnings.warn(
            f"Could not determine eos_token_id for {type(self._tok).__name__}. "
            "Falling back to 0. Generation will rely on max_len to terminate.",
            UserWarning,
        )
        return 0

    def _resolve_pad(self) -> int:
        v = getattr(self._tok, 'pad_token_id', None)
        return int(v) if v is not None else self.eos_token_id

    @property
    def vocab_size(self) -> int:
        return self._tok.vocab_size

    @property
    def vocab(self) -> dict:
        """Vocabulary dict. Used by compositional_loss.py.
        Checks .vocab then .vocabulary to cover SmilesTokenizer and APETokenizer."""
        for attr in ('vocab', 'vocabulary'):
            v = getattr(self._tok, attr, None)
            if isinstance(v, dict):
                return v
        return {}

    def encode(self, text: str) -> List[int]:
        return self._tok.encode(text)

    def _truncate_at_eos(self, ids) -> List[int]:
        """Drop everything from the first EOS after position 0 (BOS may equal EOS)."""
        ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
        eos = self.eos_token_id
        for i in range(1, len(ids)):
            if ids[i] == eos:
                return ids[:i]
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self._tok.decode(self._truncate_at_eos(ids), skip_special_tokens=skip_special_tokens)

    def batch_decode(self, sequences, skip_special_tokens: bool = True) -> List[str]:
        """Decode each sequence up to its first EOS: tokens after EOS are never text."""
        if torch.is_tensor(sequences):
            sequences = sequences.tolist()
        return self._tok.batch_decode([self._truncate_at_eos(s) for s in sequences],
                                      skip_special_tokens=skip_special_tokens)

    def load_vocabulary(self, path: str):
        if hasattr(self._tok, 'load_vocabulary'):
            self._tok.load_vocabulary(path)

# NOT USED

class CustomSmilesTokenizer:
    """Character-level tokenizer for SMILES strings"""
    def __init__(self, char_to_idx, idx_to_char):
        self.char_to_idx = char_to_idx
        self.idx_to_char = idx_to_char
        
        # special indices
        self.pad_token_id = char_to_idx['<PAD>']
        self.bos_token_id = char_to_idx['<SOS>']
        self.eos_token_id = char_to_idx['<EOS>']
        self.vocab_size = len(char_to_idx)
        
    @classmethod
    def load_from_file(cls, file_path: str):
        """Loads a tokenizer from a saved JSON vocabulary file."""
        with open(file_path, 'r') as f:
            vocab_data = json.load(f)
        
        char_to_idx = vocab_data['char_to_idx']
        idx_to_char = vocab_data['idx_to_char']
        
        print(f"Tokenizer vocabulary loaded from {file_path}")
        return cls(char_to_idx, idx_to_char)
        
    @classmethod 
    def from_smiles_list(cls, smiles_list):
        """Factory method to create a tokenizer from a list of SMILES strings."""
        char_set = set()
        for smiles in smiles_list:
            char_set.update(list(smiles))

        special_tokens = ['<PAD>', '<SOS>', '<EOS>']
        vocab = special_tokens + sorted(list(char_set))
        
        idx_to_char = {i: char for i, char in enumerate(vocab)}
        char_to_idx = {char: i for i, char in enumerate(vocab)}
        
        return cls(char_to_idx, idx_to_char)
    
    def save_vocabulary(self, file_path: str):
        """Saves the tokenizer's vocabulary to a JSON file."""
        vocab_data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': self.idx_to_char
        }
        with open(file_path, 'w') as f:
            json.dump(vocab_data, f, indent=4)
        print(f"Tokenizer vocabulary saved to {file_path}")
        
    def encode(self, smiles_string):
        """Converts SMILES string to a list of integer tokens"""
        tokens = [self.char_to_idx[char] for char in smiles_string]
        return [self.bos_token_id] + tokens + [self.eos_token_id]
        
    def decode(self, token_list, skip_special_tokens=True):
        """Converts list of integer tokens back to SMILES string"""
        token_list = token_list.flatten()
        chars = []
        for token_tensor in token_list:
            token = token_tensor.item()
            if token == self.eos_token_id and skip_special_tokens:
                break
            if skip_special_tokens and token in [self.pad_token_id, self.bos_token_id]:
                continue
            #print(f'the token in question: {token}')
            #print(f'the keys: {self.idx_to_char.keys()}')
            chars.append(self.idx_to_char[token])
        return "".join(chars)
    
def build_formula_tokenizer(formula_token_strings: List[str], dataset_name: str) -> PreTrainedTokenizerFast:
    """
    Build a whitespace-split WordLevel tokenizer from a list of pre-tokenized
    formula strings (output of tokenize_formulae), e.g. ["C6 H12 O6", "C10 H14 N2"].

    The vocabulary contains only the element-count tokens actually seen in the
    training set, plus four special tokens: <pad>, <unk>, <bos>, <eos>.
    """
    pre_tok = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            pattern=Regex(r"(\s)"),
            behavior="removed",
        )
    ])

    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tok

    special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
    trainer = trainers.WordLevelTrainer(
        vocab_size=10_000,           # ceiling; actual vocab will be ~200-400
        special_tokens=special_tokens,
    )
    tok.train_from_iterator(formula_token_strings, trainer=trainer)

    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    tok.post_processor = processors.TemplateProcessing(
        single="<bos>:0 $A:0 <eos>:0",
        special_tokens=[("<bos>", bos_id), ("<eos>", eos_id)],
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tokenizer.save_pretrained(f"/app/data/smiles_ir/form_tokenizer_{dataset_name}/")
    return tokenizer
    
    
def tokenize_smiles_list(smiles_list: List[str], tokenizer, max_smiles_len) -> List[torch.Tensor]:
    """
    Tokenize and pad a list of SMILES strings to a fixed length of max_smiles_len.
    Returns a list of equal-length 1-D tensors so that every training batch
    processes the same decoder sequence length regardless of batch composition.
    """
    result = []
    pad_id = tokenizer.pad_token_id
    for smiles in smiles_list:
        ids = tokenizer.encode(smiles)
        padding_needed = max_smiles_len - len(ids)
        padded = ids + [pad_id] * padding_needed
        result.append(torch.tensor(padded[:max_smiles_len], dtype=torch.long))
    return result

def tokenize_formula_list(formulae_str: List[str], tokenizer, max_formula_len: int) -> List[torch.Tensor]:
    result = []
    pad_id = tokenizer.pad_token_id
    for formula in formulae_str:
        ids = tokenizer.encode(formula)
        padding_needed = max_formula_len - len(ids)
        padded = ids + [pad_id] * padding_needed
        result.append(torch.tensor(padded[:max_formula_len], dtype=torch.long))
    return result

def process_formulae(formulae: List[str]) -> List[str]:
    form_reg = r"([A-Z]{1}[a-z]?[0-9]*)"
    processed_formulae = list()
    for formula in formulae:
        split_formula = re.split(form_reg, formula)
        split_formula = list(filter(None, split_formula))
        processed_formulae.append(" ".join(split_formula))

    return processed_formulae

def featurize_stoichiometry(formulas_list: List[str]) -> torch.Tensor:
    """
    Processes a list of formulas into a tensor of stoichiometric ratios.
    """
    target_indices = [0, 4, 5, 6, 7, 12, 13, 14, 31, 49] # ['H', 'C', 'O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']
    
    for i in range(len(formulas_list)): # hard fixing a specific typo for now
        formulas_list[i] = formulas_list[i].split(' -')[0] # also ignore hydrates
        if formulas_list[i] == 'C 4h 6 N 2 O':
            formulas_list[i] = 'C 4 H 6 N 2 O'
    from deepchem.feat import ElemNetFeaturizer  # optional dependency (formula_as_counts only)
    featurizer = ElemNetFeaturizer()
    features = featurizer.featurize(formulas_list)
    features_trimmed = features[:, target_indices]
    return torch.tensor(features_trimmed, dtype=torch.long)

### Obtained from [mikemayuare] apetokenizer (github) ###
### https://github.com/mikemayuare/apetokenizer ###
### I claim no ownership of the code below here ###

from collections import defaultdict
import re
import json
import os

######
import torch
######


class APETokenizer:
    def __init__(
        self,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        mask_token="<mask>",
    ):
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.mask_token = mask_token
        self.vocabulary_frequency = defaultdict(int)
        self.pair_counts = defaultdict(int)
        self.special_tokens = {
            self.pad_token: 0,
            self.bos_token: 1,
            self.eos_token: 2,
            self.unk_token: 3,
            self.mask_token: 4,
        }
        self.vocabulary = dict(self.special_tokens)
        self.update_reverse_vocabulary()

    @property
    def bos_token_id(self):
        return self.special_tokens[self.bos_token]

    @property
    def eos_token_id(self):
        return self.special_tokens[self.eos_token]

    @property
    def pad_token_id(self):
        return self.special_tokens[self.pad_token]

    @property
    def mask_token_id(self):
        return self.special_tokens[self.mask_token]
    
    @property
    def vocab_size(self): # no different than __len__ but compliant with SmilesTokenizer
        return len(self.vocabulary)

    def __call__(
        self,
        text,
        padding=False,
        max_length=None,
        add_special_tokens=False,
        return_tensors=None,
    ):
        """
        Tokenize and prepare the input text.

        :param text: str, the text to tokenize and encode.
        :param add_special_tokens: bool, whether to add special tokens (like <s> and </s>).
        :param max_length: int, the maximum length of the token sequence.
        :param return_tensors: str, the type of tensors to return ('pt' for PyTorch, 'tf' for TensorFlow).
        :return: A dictionary with tokenized and encoded information.
        """
        # Encode the text using the encode method
        encoded_inputs = self.encode(
            text,
            padding=padding,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
        )

        # Create a dictionary to hold the output
        outputs = {"input_ids": encoded_inputs}

        # Calculate the attention mask (1 for tokens, 0 for padding)
        attention_mask = [
            1 if token_id != self.vocabulary[self.pad_token] else 0
            for token_id in encoded_inputs
        ]
        outputs["attention_mask"] = attention_mask

        # Truncate the sequences to max_length if necessary
        if max_length is not None:
            outputs["input_ids"] = outputs["input_ids"][:max_length]
            outputs["attention_mask"] = outputs["attention_mask"][:max_length]

        # Convert outputs to tensors if return_tensors is specified
        if return_tensors == "pt":  # For PyTorch
            import torch

            outputs["input_ids"] = torch.tensor(outputs["input_ids"])
            outputs["attention_mask"] = torch.tensor(outputs["attention_mask"])
        elif return_tensors == "tf":  # For TensorFlow
            import tensorflow as tf

            outputs["input_ids"] = tf.convert_to_tensor(outputs["input_ids"])
            outputs["attention_mask"] = tf.convert_to_tensor(outputs["attention_mask"])

        return outputs

    def __len__(self):
        """
        Return the number of tokens in the tokenizer's vocabulary.
        """
        return len(self.vocabulary)

    def pre_tokenize(self, molecule):
        """Pretokenize SMILES or SELFIES

        Args:
            molecule (str): SMILES or SELFIES strings
            type (str): Type of inputs, "smiles" for SMILES or "selfies" for SELFIES. Defaults to "selfies".

        Returns:
            list: Tokenized molecules.
        """
        # words = re.findall(r"\[[^\]]*\]", molecule)

        pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
        words = re.findall(pattern, molecule)

        return words

    def train(
        self,
        corpus,
        type="selfies",
        max_vocab_size: int = 5000,
        min_freq_for_merge: int = 2000,
        save_checkpoint: bool = False,
        checkpoint_path: str = "checkpoint",
        checkpoint_interval=500,
    ):
        self.max_vocab_size = max_vocab_size
        self.min_freq_for_merge = min_freq_for_merge
        # self.max_token_length = max_token_length

        text_padding = " " * 80

        # Preprocessing: Tokenize and count word frequencies upfront
        print("Pretokenizing", end="\r")
        #words = [word for sentence in corpus for word in self.pre_tokenize(sentence)]
        words = []
        for sentence in corpus:
            words.extend(self.pre_tokenize(sentence))
            words.append(self.eos_token)
        vocabulary_frequency = defaultdict(int)
        for word in words:
            vocabulary_frequency[word] += 1
        print(
            f"Pretokenization complete, found {len(vocabulary_frequency)} tokens",
            end="\r",
        )

        # to add the pretokens to the vocabulary numbering
        pre_tokens_counts = len(vocabulary_frequency)

        # Function optimized to reduce dictionary lookups
        '''def get_most_common_pair(words):
            for i in range(len(words) - 1):
                pair = (words[i], words[i + 1])
                self.pair_counts[pair] += 1

            # Minimize lookups by using max function directly
            most_common_pair, freq = max(
                self.pair_counts.items(), key=lambda x: x[1], default=((None, None), 0)
            )
            return most_common_pair, freq'''
            
        def get_most_common_pair(words):
            self.pair_counts.clear()
            for i in range(len(words) - 1):
                if words[i] == self.eos_token or words[i+1] == self.eos_token:
                    continue
                pair = (words[i], words[i+1])
                self.pair_counts[pair] += 1
                
            if not self.pair_counts:
                return (None, None), 0
            
            most_common_pair, freq = max(
                    self.pair_counts.items(), key=lambda x: x[1]
            )
            return most_common_pair, freq

        merged_counter = len(vocabulary_frequency) + 1
        checkpoint_increment = checkpoint_interval
        batch = checkpoint_interval + pre_tokens_counts

        while True:
            if save_checkpoint:
                if len(vocabulary_frequency) == batch:
                    self.vocabulary_frequency = dict(vocabulary_frequency)
                    self.vocabulary = {
                        **self.special_tokens,
                        **{
                            word: idx
                            for idx, word in enumerate(
                                vocabulary_frequency.keys(),
                                start=len(self.special_tokens),
                            )
                        },
                    }

                    if not os.path.exists(checkpoint_path):
                        os.makedirs(checkpoint_path)

                    self.save_vocabulary(f"{checkpoint_path}/checkpoint_{batch}.json")
                    print(
                        f"Checkpoint saved at {checkpoint_path}/checkpoint_{batch}.json"
                    )
                    self.save_pretrained(f"{checkpoint_path}/checkpoint_{batch}")
                    batch += checkpoint_increment

            if len(vocabulary_frequency) > self.max_vocab_size:
                print("\rMax vocabulary achieved", text_padding)
                break

            most_common_pair, freq = get_most_common_pair(words)
            if freq < self.min_freq_for_merge:
                print("\rNot enough frequency found", text_padding)
                break

            merged_word = "".join(most_common_pair)
            if merged_word not in vocabulary_frequency.keys():
                print(
                    f"New merge found: {merged_word} {merged_counter}/{max_vocab_size} {round(merged_counter / max_vocab_size * 100, 2)}%"
                )
                merged_counter += 1
            merged_word_freq = vocabulary_frequency.get(merged_word, 0)
            vocabulary_frequency[merged_word] = merged_word_freq + freq

            # Minimize dictionary lookups inside the loop
            new_words = []
            skip_next = False
            for i in range(len(words)):
                if skip_next:
                    skip_next = False
                    continue

                # Look ahead to minimize lookups
                if (
                    i < len(words) - 1
                    and words[i] == most_common_pair[0]
                    and words[i + 1] == most_common_pair[1]
                ):
                    new_words.append(merged_word)
                    skip_next = True
                else:
                    new_words.append(words[i])

            words = new_words

        # Convert vocabulary_frequency to a regular dictionary for final output
        self.vocabulary_frequency = dict(vocabulary_frequency)
        
        final_vocab = dict(self.special_tokens)

        # add everything else, starting the count at ID 5
        current_id = 5
        for word in vocabulary_frequency.keys():
            # Only add if it's NOT one of the special tokens we already have
            if word not in final_vocab:
                final_vocab[word] = current_id
                current_id += 1

        self.vocabulary = final_vocab
        self.update_reverse_vocabulary()
        
        '''self.vocabulary = {
            **self.special_tokens,
            **{
                word: idx
                for idx, word in enumerate(vocabulary_frequency.keys(), start=5)
            },
        }'''
        print("\nTraining complete.")

        return None

    def pad(
        self,
        batch,
        padding=False,
        return_tensors=None,
        pad_to_multiple_of=None,
        **kwargs,
    ):
        # Determine the maximum length in this batch for padding
        max_length = max(len(seq["input_ids"]) for seq in batch)

        if pad_to_multiple_of:
            # Ensure max_length is a multiple of pad_to_multiple_of
            max_length = (
                (max_length - 1) // pad_to_multiple_of + 1
            ) * pad_to_multiple_of

        padded_sequences = []
        attention_masks = []
        labels = []  # Prepare to collect labels
        for seq in batch:
            # Extract the input_ids from the current sequence (assuming it's a dictionary)
            input_ids = seq["input_ids"]
            padding_length = max_length - len(input_ids)

            # Create the padded sequence and attention mask
            padded_seq = input_ids + [self.pad_token_id] * padding_length
            attention_mask = [1] * len(input_ids) + [0] * padding_length

            padded_sequences.append(padded_seq)
            attention_masks.append(attention_mask)

            # Handle labels if they are present in the batch
            if "labels" in seq:
                labels.append(seq["labels"])

        # Convert to tensors or the appropriate format
        if return_tensors == "pt":
            import torch

            padded_sequences = torch.tensor(padded_sequences)
            attention_masks = torch.tensor(attention_masks)
            output = {"input_ids": padded_sequences, "attention_mask": attention_masks}
            if labels:
                output["labels"] = torch.tensor(labels)
            return output
        elif return_tensors == "tf":  # For TensorFlow
            import tensorflow as tf

            padded_sequences = tf.convert_to_tensor(padded_sequences)
            attention_masks = tf.convert_to_tensor(attention_masks)
            output = {"input_ids": padded_sequences, "attention_mask": attention_masks}
            if labels:
                output["labels"] = tf.convert_to_tensor(labels)
            return output
        else:
            # Return as lists if tensors are not requested
            output = {"input_ids": padded_sequences, "attention_mask": attention_masks}
            if labels:
                output["labels"] = labels
            return output

    def get_special_tokens_mask(self, token_ids, already_has_special_tokens=False):
        """
        Retrieves a mask array indicating which tokens are special tokens.

        :param token_ids: List[int], the tokenized code of the text.
        :param already_has_special_tokens: bool, whether the token_ids already contain special tokens.
        :return: List[int], a list of the same length as token_ids, where 1 indicates a special token.
        """
        if already_has_special_tokens:
            return [
                1 if token in self.special_tokens.values() else 0 for token in token_ids
            ]

        # If the sequence doesn't have special tokens, we need to add them.
        # This example assumes that the beginning and end of the sequence are special.
        return [1] + ([0] * (len(token_ids) - 2)) + [1]

    def train_from_iterator(self, iterator):
        pass

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):  # Single token
            return self.vocabulary.get(tokens, self.vocabulary[self.unk_token])
        else:  # List of tokens
            return [
                self.vocabulary.get(token, self.vocabulary[self.unk_token])
                for token in tokens
            ]
            
    def update_reverse_vocabulary(self):
        """Updates the reverse vocabulary based on the current state of the vocabulary."""
        # Create a reverse mapping from IDs to tokens
        self.reverse_vocabulary = {v: k for k, v in self.vocabulary.items()}

    def convert_ids_to_tokens(self, token_ids):
        """
        Converts a sequence of token IDs back to a list of string tokens.

        :param token_ids: List[int], a list of token IDs.
        :return: List[str], a list of string tokens corresponding to the token IDs.
        """
        # Map each token ID to its corresponding string token
        return [self.reverse_vocabulary.get(token_id, self.unk_token) for token_id in token_ids]

    def encode(self, text, padding=False, max_length=None, add_special_tokens=False):
        """
        Encodes a given text into a sequence of vocabulary indices.

        :param text: String, the text to encode.
        :param add_special_tokens: Boolean, whether to add bos and eos tokens.
        :param max_length: Int, the maximum length of the sequence with padding.
        :param padding: Boolean or String, False for no padding, True for default padding, or "max_length" for max_length padding.
        :return: List of integers, the encoded text.
        """
        # Initialize the list of encoded tokens
        encoded_tokens = []

        # Add the Beginning of String token
        if add_special_tokens:
            encoded_tokens.append(self.vocabulary[self.bos_token])

        # Scan and tokenize the text based on the vocabulary
        i = 0
        while i < len(text):
            match = None
            # Check for the longest sequence in the vocabulary that matches the text
            for j in range(len(text), i, -1):
                possible_match = text[i:j]
                if possible_match in self.vocabulary:
                    match = possible_match
                    break
            if match:
                # Add the token's index to the encoded tokens
                encoded_tokens.append(self.vocabulary[match])
                i += len(match)  # Move past the matched text
            else:
                # If no match is found, use the unknown token and move one character forward
                encoded_tokens.append(self.vocabulary[self.unk_token])
                i += 1

        if add_special_tokens:
            encoded_tokens.append(self.vocabulary[self.eos_token])

        # Handle padding if required
        if padding:
            pad_token = self.vocabulary[
                self.pad_token
            ]  # Assuming you have a PAD token in your vocabulary
            if max_length is None:
                raise ValueError(
                    "max_length must be specified if padding is True or 'max_length'"
                )

            # Add padding tokens until the sequence is of max_length
            while len(encoded_tokens) < max_length:
                encoded_tokens.append(pad_token)

        return encoded_tokens
    
    #################################
    
    def decode(self, text, skip_special_tokens=True):
        # Ensure text is a list of Python ints
        if torch.is_tensor(text):
            text = text.tolist()

        if skip_special_tokens:
            # Now x is a native int, so this comparison works perfectly
            core_ids = [x for x in text if x not in (0, 1, 2, 3, 4)]
        else:
            core_ids = text
        
        # Check if core_ids is empty here for debugging
        # print(f"Processing IDs: {core_ids}") 

        decoded = ''.join(self.convert_ids_to_tokens(core_ids))
        return decoded
    
    def batch_decode(self, sequences, skip_special_tokens=True):
        # move to CPU and convert to a nested Python list immediately
        if torch.is_tensor(sequences):
            sequences = sequences.tolist() 
        
        # now 'seq' is a standard list of Python ints
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]
    
    #####################################

    def save_vocabulary(self, file_path):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(
                self.vocabulary,
                f,
                ensure_ascii=False,
                indent=4,
            )
        with open(f"{file_path.rstrip('.json')}_freq.json", "w", encoding="utf-8") as f:
            json.dump(
                self.vocabulary_frequency,
                f,
                ensure_ascii=False,
                indent=4,
            )

    def load_vocabulary(self, file_path):
        with open(file_path, "r", encoding="utf_8") as f:
            self.vocabulary = json.load(f)

        # Re-sync special_tokens from the loaded file so that pad_token_id,
        # bos_token_id, etc. match the IDs actually stored in the vocabulary.
        # Without this, a vocab trained with a different special-token ordering
        # (e.g. the notebook's ape_tokenizer.py) will produce wrong IDs.
        _special_names = {self.pad_token, self.bos_token, self.eos_token,
                          self.unk_token, self.mask_token}
        for token_str, token_id in self.vocabulary.items():
            if token_str in _special_names:
                self.special_tokens[token_str] = token_id

        self.update_reverse_vocabulary()
        # with open(f"{file_path.rstrip('.json')}_freq.json", "r", encoding="utf_8") as f:
        #     self.vocabulary_frequency = json.load(f)

    def save_pretrained(self, save_directory):
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)

        # Save vocabulary
        vocab_file = os.path.join(save_directory, "vocab.json")
        with open(vocab_file, "w", encoding="utf-8") as f:
            json.dump(self.vocabulary, f, ensure_ascii=False, indent=4)

        # Save special tokens
        special_tokens_file = os.path.join(save_directory, "special_tokens.json")
        with open(special_tokens_file, "w", encoding="utf-8") as f:
            json.dump(self.special_tokens, f, ensure_ascii=False, indent=4)

        # Save training state
        # Prepare the data to be JSON serializable
        vocabulary_frequency_serializable = {str(k): v for k, v in self.vocabulary_frequency.items()}
        pair_counts_serializable = {str(k): v for k, v in self.pair_counts.items()}
        
        training_state = {
            "vocabulary_frequency": vocabulary_frequency_serializable,
            "pair_counts": pair_counts_serializable,
        }

        training_state_file = os.path.join(save_directory, "training_state.json")
        with open(training_state_file, "w", encoding="utf-8") as f:
            json.dump(training_state, f, ensure_ascii=False, indent=4)
        
        print(f"Tokenizer and training state saved in {save_directory}")

    @classmethod
    def from_pretrained(cls, pretrained_directory):
        vocab_file = os.path.join(pretrained_directory, "vocab.json")
        special_tokens_file = os.path.join(pretrained_directory, "special_tokens.json")
        training_state_file = os.path.join(pretrained_directory, "training_state.json")

        # Load vocabulary
        if os.path.isfile(vocab_file):
            with open(vocab_file, "r", encoding="utf-8") as f:
                vocabulary = json.load(f)
        else:
            raise FileNotFoundError(f"Vocabulary file {vocab_file} not found.")

        # Load special tokens
        if os.path.isfile(special_tokens_file):
            with open(special_tokens_file, "r", encoding="utf-8") as f:
                special_tokens = json.load(f)
        else:
            raise FileNotFoundError(
                f"Special tokens file {special_tokens_file} not found."
            )

        # Initialize the tokenizer
        tokenizer = cls()
        tokenizer.vocabulary = vocabulary
        tokenizer.special_tokens = special_tokens

        # Load training state if it exists
        if os.path.isfile(training_state_file):
            with open(training_state_file, "r", encoding="utf-8") as f:
                training_state = json.load(f)
            tokenizer.vocabulary_frequency = defaultdict(
                int, training_state["vocabulary_frequency"]
            )
            tokenizer.pair_counts = defaultdict(int, training_state["pair_counts"])

        return tokenizer