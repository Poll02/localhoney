"""Fast tests on CPU with a tiny random character-level model (no download).

  python -m pytest -q
"""
import os
import random
import string
import tempfile

import pytest
import torch

from localhoney import crypto
from localhoney.generators import tweak_decoys
from localhoney.honeychecker import Honeychecker
from localhoney.login_server import LoginServer


# --------------------------------------------------------------------------- tiny model
@pytest.fixture(scope="session")
def tiny_model():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, Regex
    from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
    out = tempfile.mkdtemp(prefix="lh_tiny_")
    specials = ["<s>", "<pad>", "</s>", "<unk>"]
    chars = list(string.ascii_letters + string.digits + string.punctuation)
    vocab = {t: i for i, t in enumerate(specials + chars)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tk.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>",
                                  pad_token="<pad>", unk_token="<unk>")
    tok.save_pretrained(out)
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=32, n_embd=32,
                                       n_layer=1, n_head=2, bos_token_id=0, eos_token_id=2))
    # make </s> likely so that random sampling terminates quickly
    with torch.no_grad():
        model.lm_head.weight[2] += 0.5
    model.save_pretrained(out)
    from localhoney.model import load_model
    return load_model(out, torch.device("cpu"))


def test_char_level_and_nll(tiny_model):
    from localhoney.model import encode, nll_bits_all, SoftPrompt
    tok, model = tiny_model
    ids, mask = encode(tok, ["abc", "Qx!9"], 10)
    assert [int(m.sum()) for m in mask] == [5, 6]          # <s> + chars + </s>
    u = nll_bits_all(model, ids, mask, None, 8, torch.device("cpu"))
    psi0 = SoftPrompt(model, tok, "bos", 1)
    p = nll_bits_all(model, ids, mask, psi0, 8, torch.device("cpu"))
    assert torch.allclose(torch.tensor(u), torch.tensor(p), atol=1e-4)   # psi_0 == universal


def test_sampling_returns_valid_passwords(tiny_model):
    from localhoney.model import sample_passwords
    from localhoney.data import valid
    tok, model = tiny_model
    try:
        out = sample_passwords(model, tok, None, 20, 10, 256, torch.device("cpu"))
    except RuntimeError:
        pytest.skip("random tiny model produced too few valid strings")
    assert len(out) == 20 and all(valid(w, 10) for w in out)


def test_tweak_decoys_distinct():
    d = tweak_decoys("password12", 9, random.Random(0), 10)
    assert len(set(d)) == 9 and "password12" not in d


# --------------------------------------------------------------------------- crypto + system
def test_signed_messages_and_replay():
    key = crypto.new_key()
    seen = set()
    m = crypto.sign(key, {"op": "check", "user": "u", "index": 3})
    assert crypto.verify(key, m, seen)["index"] == 3
    with pytest.raises(crypto.ReplayError):
        crypto.verify(key, m, seen)
    bad = dict(crypto.sign(key, {"op": "check", "user": "u", "index": 3}), index=4)
    with pytest.raises(ValueError):
        crypto.verify(key, bad, set())


def test_encryption_roundtrip():
    key = crypto.new_key()
    blob = crypto.encrypt(key, b"7", aad=b"alice")
    assert crypto.decrypt(key, blob, aad=b"alice") == b"7"


def test_login_flow_and_alarm():
    class Gen:
        def decoys(self, real, n):
            return tweak_decoys(real, n, random.Random(1), 10)

    work = tempfile.mkdtemp()
    mac, enc = crypto.new_key(), crypto.new_key()
    hc = Honeychecker(os.path.join(work, "hc.db"), mac, enc)
    srv = LoginServer(os.path.join(work, "login.db"), hc, mac, Gen(), k=10,
                      argon2_params=dict(time_cost=1, memory_cost=1024))
    sw = srv.register("alice", "sunshine1", _simulation_return=True)
    assert srv.login("alice", "sunshine1") == "ok"
    assert srv.login("alice", "nope") == "wrong-password"
    decoy = next(w for w in sw if w != "sunshine1")
    assert srv.login("alice", decoy) == "ALARM"
    assert len(hc.alarms) == 1
    srv.close()
    hc.close()
