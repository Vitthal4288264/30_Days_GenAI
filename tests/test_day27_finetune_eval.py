import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from genai30.lora import QLoRAConfig, bits_per_token, compare_logprobs, cross_entropy, log_softmax, logprob_of, perplexity, score
from genai30.lora import evaluate as ev

SRC = str(Path(__file__).resolve().parents[1] / "src")
REAL_NEEDS = ev.needs
Z95_SE_FLOOR = 1.96  # a mean difference smaller than this many standard errors is inside the 95% interval
# The tiny tokenizer and model are built in memory or read from a temporary folder: keep the Hugging Face libraries from looking anything up.
for _name in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.setdefault(_name, "1")


def lp(loss, tokens=1):
    """The log-probabilities of ``tokens`` tokens that each cost ``loss`` nats."""
    return [-loss] * tokens


# ---------- cross-entropy and perplexity ----------

def test_log_softmax_is_a_distribution_in_log_form():
    out = log_softmax([1.0, 2.0, 3.0])
    assert sum(math.exp(x) for x in out) == pytest.approx(1.0)
    assert out[2] - out[1] == pytest.approx(1.0)  # one point more in the score is one nat more in ln p


def test_log_softmax_survives_huge_scores():
    assert log_softmax([1000.0, 1000.0]) == pytest.approx([-math.log(2)] * 2)
    assert log_softmax([-1000.0, 0.0])[1] == pytest.approx(0.0, abs=1e-12)


def test_logprob_of_picks_the_target_and_checks_its_range():
    assert logprob_of([0.0] * 4, 2) == pytest.approx(-math.log(4))
    for bad in (-1, 4):
        with pytest.raises(ValueError, match="outside the 4 tokens"):
            logprob_of([0.0] * 4, bad)


def test_cross_entropy_is_the_mean_negative_log_probability():
    assert cross_entropy([math.log(0.5), math.log(0.25)]) == pytest.approx(1.5 * math.log(2))


def test_a_model_that_is_always_right_has_loss_0_and_perplexity_1():
    assert cross_entropy([0.0, 0.0]) == 0.0
    assert perplexity(0.0) == 1.0


def test_a_model_that_knows_nothing_has_perplexity_equal_to_the_vocabulary():
    vocab = 295
    loss = cross_entropy([log_softmax([0.0] * vocab)[7]] * 10)
    assert loss == pytest.approx(math.log(vocab))
    assert perplexity(loss) == pytest.approx(vocab)


@pytest.mark.parametrize("bad", [[], [math.nan], [math.inf], [-math.inf], [0.5], [-1.0, 0.1]])
def test_things_that_are_not_log_probabilities_are_refused(bad):
    with pytest.raises(ValueError):
        cross_entropy(bad)


def test_float_rounding_just_above_zero_is_allowed():
    assert abs(cross_entropy([1e-9])) < 1e-8


def test_the_perplexity_of_a_hopeless_loss_is_infinity_not_an_error():
    assert perplexity(1000.0) == math.inf
    assert math.isfinite(perplexity(700.0))


def test_bits_per_token_is_the_loss_in_base_2():
    assert bits_per_token(math.log(2)) == pytest.approx(1.0)
    assert bits_per_token(math.log(8)) == pytest.approx(3.0)


def test_a_score_pools_the_tokens_and_does_not_average_the_examples():
    short, long = [math.log(0.5)], [math.log(0.125)] * 3  # perplexity 2 over 1 token, perplexity 8 over 3
    pooled = score([short, long])
    assert (pooled.examples, pooled.tokens) == (2, 4)
    assert pooled.loss == pytest.approx((math.log(2) + 3 * math.log(8)) / 4)
    assert pooled.perplexity == pytest.approx(2 ** 2.5)  # not (2 + 8) / 2
    assert pooled.bits == pytest.approx(2.5)


def test_a_score_needs_examples_and_each_needs_tokens():
    with pytest.raises(ValueError, match="no examples"):
        score([])
    with pytest.raises(ValueError, match="no tokens"):
        score([[-1.0], []])


# ---------- comparing a base and a tuned model ----------

def test_the_differences_are_tuned_minus_base_per_example():
    c = compare_logprobs([lp(1.0), lp(2.0)], [lp(0.8), lp(1.5)])
    assert c.deltas == pytest.approx((-0.2, -0.5))
    assert (c.wins, c.losses, c.ties) == (2, 0, 0)
    assert c.mean_delta == pytest.approx(-0.35)
    assert c.stderr == pytest.approx(0.15)
    assert c.verdict == "tuned is better"


def test_the_standard_error_of_paired_differences():
    c = compare_logprobs([lp(1.0), lp(1.0)], [lp(0.8), lp(0.6)])  # differences -0.2 and -0.4: mean -0.3, spread 0.1414
    assert c.stderr == pytest.approx(0.1)


def test_a_consistently_higher_loss_is_worse():
    c = compare_logprobs([lp(1.0)] * 3, [lp(1.2), lp(1.3), lp(1.25)])
    assert (c.wins, c.losses) == (0, 3)
    assert c.verdict == "tuned is worse"


def test_a_noisy_difference_is_no_clear_difference():
    c = compare_logprobs([lp(1.0), lp(1.0)], [lp(0.5), lp(1.5)])
    assert (c.wins, c.losses) == (1, 1)
    assert c.mean_delta == pytest.approx(0.0)
    assert c.verdict == "no clear difference"


@pytest.mark.parametrize("tuned", [[0.5, 1.2, 1.1], [1.5, 0.8, 0.9]])
def test_an_average_gain_or_loss_inside_the_noise_is_no_clear_difference(tuned):
    c = compare_logprobs([lp(1.0)] * 3, [lp(x) for x in tuned])  # mean difference -0.067 or +0.067, standard error 0.22
    assert abs(c.mean_delta) > 0.05 and abs(c.mean_delta) < Z95_SE_FLOOR * c.stderr
    assert c.verdict == "no clear difference"


def test_identical_models_tie_everywhere():
    c = compare_logprobs([lp(1.0, 3), lp(2.0, 2)], [lp(1.0, 3), lp(2.0, 2)])
    assert (c.wins, c.losses, c.ties) == (0, 0, 2)
    assert c.verdict == "no clear difference"


def test_a_change_below_float_noise_is_a_tie():
    assert compare_logprobs([lp(1.0)], [lp(1.0 - 1e-9)]).ties == 1


def test_one_example_cannot_show_a_difference():
    c = compare_logprobs([lp(1.0)], [lp(0.1)])
    assert math.isnan(c.stderr)
    assert "one example is not enough" in c.verdict
    assert "+/-" not in c.format()


def test_the_pooled_loss_weighs_tokens_and_the_differences_weigh_examples():
    c = compare_logprobs([lp(1.0), lp(3.0, 3)], [lp(0.5), lp(1.0, 3)])
    assert (c.base.loss, c.tuned.loss) == pytest.approx((2.5, 0.875))  # (1 + 9) / 4 and (0.5 + 3) / 4
    assert c.deltas == pytest.approx((-0.5, -2.0))


def test_the_two_models_must_have_scored_the_same_examples_and_tokens():
    with pytest.raises(ValueError, match="scored 2 examples and the tuned model 1"):
        compare_logprobs([lp(1.0), lp(1.0)], [lp(1.0)])
    with pytest.raises(ValueError, match=r"example 2: 3 tokens under the base model, 2 under the tuned one"):
        compare_logprobs([lp(1.0), lp(1.0, 3)], [lp(1.0), lp(1.0, 2)])


def test_the_report_lines():
    lines = compare_logprobs([lp(5.0, 3)] * 2, [lp(1.0, 3)] * 2).format().splitlines()
    assert lines[0] == "scored 6 tokens in 2 examples"
    assert lines[1].split() == ["base", "tuned", "change"]
    assert lines[2].split() == ["loss", "(nats)", "5.0000", "1.0000", "-4.0000"]
    assert lines[3].split() == ["perplexity", "148.41", "2.72", "0.018x"]
    assert lines[4].split() == ["bits", "per", "token", "7.213", "1.443", "-5.771"]
    assert lines[5] == "tuned is better on 2 of 2 examples, worse on 0, level on 0"
    assert lines[6].startswith("mean change per example -4.0000 +/- 0.0000 nats: tuned is better")


def test_the_numbers_are_strict_json_even_when_a_perplexity_overflows():
    c = compare_logprobs([lp(1000.0)], [lp(2.0)])
    assert c.base.perplexity == math.inf
    data = json.loads(json.dumps(c.to_dict(), allow_nan=False))
    assert data["base"]["perplexity"] is None and data["stderr"] is None
    assert data["tuned"]["loss"] == pytest.approx(2.0)
    assert "inf" in c.format()


# ---------- the held-out data ----------

def conversation(i, reply=None):
    return [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": f"What is {i}+{i}?"},
            {"role": "assistant", "content": reply or str(i + i)}]


def write_data(path, numbers=range(6), rows=None):
    rows = rows if rows is not None else [{"messages": conversation(i)} for i in numbers]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def test_reply_rows_gives_the_conversations():
    rows = [{"messages": conversation(1)}, {"messages": conversation(2)}]
    assert ev.reply_rows(rows) == [conversation(1), conversation(2)]


@pytest.mark.parametrize("messages", [conversation(1)[:2], [{"role": "assistant", "content": "alone"}]])
def test_a_row_must_end_with_a_reply_that_has_a_prompt(messages):
    with pytest.raises(ValueError, match="example 2 must end with an assistant reply"):
        ev.reply_rows([{"messages": conversation(1)}, {"messages": messages}])


def test_leaked_counts_word_for_word_repeats():
    train = [{"messages": conversation(i)} for i in range(5)]
    held = [{"messages": conversation(4)}, {"messages": conversation(9)}, {"messages": conversation(0)}, {"messages": conversation(7, "x")}]
    assert ev.leaked(held, train) == 2
    assert ev.leaked(held, []) == 0


def test_scoring_runs_both_scorers_over_the_same_conversations_and_obeys_the_limit():
    seen = []
    base = lambda c: seen.append(("base", c)) or lp(2.0, 2)  # noqa: E731
    tuned = lambda c: seen.append(("tuned", c)) or lp(1.0, 2)  # noqa: E731
    conversations = [conversation(i) for i in range(4)]
    result = ev.compare_models(conversations, base, tuned, limit=3)
    assert result.base.examples == 3 and [name for name, _ in seen] == ["base", "base", "base", "tuned", "tuned", "tuned"]
    assert seen[0][1] == conversations[0]
    assert ev.compare_models(conversations, base, tuned).base.examples == 4
    for bad in (0, -1):
        with pytest.raises(ValueError, match="at least 1"):
            ev.compare_models(conversations, base, tuned, limit=bad)


# ---------- what scoring needs on this machine ----------

def have(monkeypatch, *missing):
    monkeypatch.setattr(ev.importlib.util, "find_spec", lambda name, *a: None if name in missing else object())


def test_missing_libraries_are_named(monkeypatch):
    have(monkeypatch, "torch", "peft")
    (issue,) = REAL_NEEDS(QLoRAConfig().updated({"quant": {"bits": 16}}))
    assert issue.level == "error" and "not installed: torch, peft" in issue.message
    have(monkeypatch, "bitsandbytes")
    monkeypatch.setattr(ev, "detect_gpu", lambda: "t4")
    assert REAL_NEEDS(QLoRAConfig().updated({"quant": {"bits": 16}})) == []  # unquantized loading needs no bitsandbytes
    assert "not installed: bitsandbytes" in REAL_NEEDS(QLoRAConfig())[0].message


def test_quantized_loading_needs_a_gpu_and_plain_loading_does_not(monkeypatch):
    have(monkeypatch)
    monkeypatch.setattr(ev, "detect_gpu", lambda: None)
    (issue,) = REAL_NEEDS(QLoRAConfig())
    assert issue.where == "gpu" and "--set quant.bits=16" in issue.message
    assert REAL_NEEDS(QLoRAConfig().updated({"quant": {"bits": 16}})) == []


# ---------- the command line, with stand-in scorers ----------

@pytest.fixture
def cli(monkeypatch, capsys, tmp_path):
    """Run ``evaluate.main`` with the model scorers replaced. Returns ``(exit code, stdout, stderr)``; ``run.calls`` records the loads."""
    monkeypatch.setattr(ev, "detect_gpu", lambda: None)
    monkeypatch.setattr(ev, "needs", lambda config: [])
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}), encoding="utf-8")
    calls = []

    def fake_scorers(config, path, **options):
        calls.append({"config": config, "adapter": path, "scored": []})
        return (lambda c: calls[-1]["scored"].append("base") or lp(3.0, 2)), (lambda c: calls[-1]["scored"].append("tuned") or lp(1.0, 2))

    monkeypatch.setattr(ev, "hf_scorers", fake_scorers)
    held = write_data(tmp_path / "held.jsonl")

    def run(*argv, data=held, adapter_path=str(adapter)):
        code = ev.main(["--data", data, "--adapter", adapter_path, *argv])
        out, err = capsys.readouterr()
        return code, out, err

    run.calls, run.tmp = calls, tmp_path
    return run


def test_the_command_line_prints_the_report(cli):
    code, out, err = cli("--set", "quant.bits=16")
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert lines[0] == "scored 12 tokens in 6 examples" and "tuned is better" in lines[-1]
    (call,) = cli.calls
    assert call["adapter"].endswith("adapter") and call["config"].model == "org/base"  # the model the adapter was trained on
    assert call["config"].quant.bits == 16  # --set reaches the config


def test_json_output_is_one_object(cli):
    code, out, _ = cli("--json")
    data = json.loads(out)
    assert code == 0 and len(out.strip().splitlines()) == 1
    assert (data["examples"], data["tokens"], data["wins"]) == (6, 12, 6)
    assert data["base"]["loss"] == pytest.approx(3.0) and data["tuned"]["perplexity"] == pytest.approx(math.e)


def test_limit_scores_the_first_rows_only(cli):
    code, out, _ = cli("--limit", "2")
    assert code == 0 and out.splitlines()[0] == "scored 4 tokens in 2 examples"
    assert cli.calls[0]["scored"] == ["base", "base", "tuned", "tuned"]


def test_a_limit_below_one_fails_before_anything_is_loaded(cli):
    code, _, err = cli("--limit", "0")
    assert code == 1 and "--limit must be at least 1" in err and cli.calls == []


def test_the_model_comes_from_the_flag_then_the_config_then_the_adapter(cli, monkeypatch):
    cli("--model", "org/flag")
    config_file = cli.tmp / "qlora.json"
    QLoRAConfig(model="org/from-config").save(config_file)
    cli("--config", str(config_file))
    cli("--config", str(config_file), "--model", "org/flag")
    assert [call["config"].model for call in cli.calls] == ["org/flag", "org/from-config", "org/flag"]


def test_the_config_decides_how_the_base_is_loaded(cli):
    config_file = cli.tmp / "qlora.json"
    QLoRAConfig(model="m").updated({"quant": {"bits": 8}}).save(config_file)
    cli("--config", str(config_file))
    assert cli.calls[0]["config"].quant.bits == 8


def test_no_model_anywhere_is_an_error(cli):
    (cli.tmp / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    code, _, err = cli()
    assert code == 1 and "needs a base model" in err and cli.calls == []


def test_a_missing_adapter_is_a_failure_not_a_traceback(cli):
    code, _, err = cli(adapter_path=str(cli.tmp / "nowhere"))
    assert code == 1 and err.startswith("failed:") and "Traceback" not in err


def test_data_errors_stop_the_run_before_any_model_is_loaded(cli):
    bad = write_data(cli.tmp / "bad.jsonl", rows=[{"messages": []}])
    code, _, err = cli(data=bad)
    assert code == 1 and "data line 1" in err and cli.calls == []


def test_a_row_that_does_not_end_with_a_reply_is_refused(cli):
    bad = write_data(cli.tmp / "bad.jsonl", rows=[{"messages": conversation(1)},
                                                    {"messages": conversation(2) + [{"role": "user", "content": "And 3+3?"}]}])
    code, _, err = cli(data=bad)
    assert code == 1 and "example 2 must end with an assistant reply" in err and cli.calls == []


def test_held_out_rows_that_were_trained_on_are_a_warning(cli):
    train = write_data(cli.tmp / "train.jsonl", numbers=range(3, 10))  # rows 3, 4 and 5 of the held-out file are in it
    code, out, err = cli("--train-data", train)
    assert code == 0 and "3 held-out row(s) also appear in the training data" in err
    assert out.startswith("scored")
    code, _, err = cli("--train-data", write_data(cli.tmp / "other.jsonl", numbers=range(50, 55)))
    assert code == 0 and err == ""


def test_a_scoring_failure_is_reported_plainly(cli, monkeypatch):
    def boom(config, path, **options):
        raise RuntimeError("boom")

    monkeypatch.setattr(ev, "hf_scorers", boom)
    code, out, err = cli()
    assert code == 1 and out == "" and "failed: RuntimeError: boom" in err


def test_problems_with_the_machine_stop_the_run(cli, monkeypatch):
    monkeypatch.setattr(ev, "needs", REAL_NEEDS)
    have(monkeypatch, "peft")
    code, _, err = cli("--set", "quant.bits=16")
    assert code == 1 and "not installed: peft" in err and cli.calls == []
    have(monkeypatch)
    code, _, err = cli()  # no --set: the default is 4-bit, and there is no GPU
    assert code == 1 and "gpu" in err and "--set quant.bits=16" in err and cli.calls == []


def test_runs_as_a_module(tmp_path):
    env = {**os.environ, "PYTHONPATH": SRC}
    helped = subprocess.run([sys.executable, "-m", "genai30.lora.evaluate", "--help"], env=env, capture_output=True, text=True, timeout=60)
    assert helped.returncode == 0 and "--adapter" in helped.stdout
    failed = subprocess.run([sys.executable, "-m", "genai30.lora.evaluate", "--data", write_data(tmp_path / "h.jsonl"), "--adapter",
                             str(tmp_path / "nowhere")], env=env, capture_output=True, text=True, timeout=60)
    assert failed.returncode == 1 and failed.stderr.startswith("failed:")


def test_importing_the_evaluation_code_does_not_import_the_model_libraries():
    code = ("import sys, genai30.lora, genai30.lora.evaluate, genai30.lora.loss; "
            "print(sorted(m for m in ('torch', 'transformers', 'peft', 'trl', 'datasets', 'bitsandbytes') if m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SRC}, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


# ---------- the real libraries, on a tiny model on the CPU (skipped when they are not installed) ----------

TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")


@pytest.fixture(scope="module")
def tiny():
    """A tokenizer trained on one sentence and a function that makes the same random 2-layer Llama of 37k weights each time."""
    for name in ("torch", "transformers", "peft", "tokenizers"):
        pytest.importorskip(name)
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    core = Tokenizer(models.BPE(unk_token="<unk>"))
    core.pre_tokenizer, core.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    specials = ["<unk>", "<pad>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"]
    core.train_from_iterator(["what is the sum of two numbers answer briefly"] * 5, trainers.BpeTrainer(
        vocab_size=300, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", pad_token="<pad>", eos_token="<|end|>")
    tokenizer.chat_template = TEMPLATE

    def model():
        torch.manual_seed(0)
        return LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)).eval()

    return tokenizer, model


def cpu_config(output_dir, **train):
    """Unquantized LoRA on the CPU with the plain AdamW. ``alpha`` 64 over rank 8 makes the adapter's effect large enough to see."""
    base = {"output_dir": str(output_dir), "batch_size": 4, "grad_accum": 1, "max_length": 64, "logging_steps": 1000, "save_steps": 1000,
            "gradient_checkpointing": False, "optimizer": "adamw_torch", "learning_rate": 3e-3, "epochs": 6, "warmup_steps": 0,
            "lr_scheduler": "constant", "max_grad_norm": 1.0}
    return QLoRAConfig().updated({"quant": {"bits": 16, "compute_dtype": "float32"}, "lora": {"rank": 8, "alpha": 64, "dropout": 0.0},
                                  "train": {**base, **train}})


@pytest.fixture(scope="module")
def trained(tiny, tmp_path_factory):
    """An adapter trained on 45 of the numbers 0 to 59, the other 15 held out. ``(config, adapter folder, train rows, held-out conversations)``."""
    for name in ("trl", "datasets"):
        pytest.importorskip(name)
    from genai30.lora import run_sft

    tokenizer, model = tiny
    config = cpu_config(tmp_path_factory.mktemp("sft") / "out")
    train_rows = [{"messages": conversation(i)} for i in range(60) if i % 4 != 3]
    held = [conversation(i) for i in range(60) if i % 4 == 3]
    result = run_sft(config, train_rows, model=model(), tokenizer=tokenizer, overrides={"bf16": False, "fp16": False, "use_cpu": True})
    return config, result["adapter"], train_rows, held


def test_reply_logprobs_match_a_hand_computed_cross_entropy(tiny):
    import torch

    tokenizer, model = tiny
    base, chat = model(), conversation(31)
    prompt = tokenizer.apply_chat_template(chat[:-1], tokenize=False, add_generation_prompt=True)
    ids = tokenizer(tokenizer.apply_chat_template(chat, tokenize=False), add_special_tokens=False, return_tensors="pt")["input_ids"]
    start = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    with torch.no_grad():
        expected = torch.nn.functional.cross_entropy(base(input_ids=ids).logits[0, start - 1:-1], ids[0, start:]).item()
    assert cross_entropy(ev.reply_logprobs(base, tokenizer, chat)) == pytest.approx(expected, abs=1e-5)


def test_only_the_reply_is_scored(tiny):
    tokenizer, model = tiny
    base = model()
    assert tokenizer.convert_ids_to_tokens(tokenizer("60<|end|>", add_special_tokens=False)["input_ids"]) == ["6", "0", "<|end|>"]
    assert len(ev.reply_logprobs(base, tokenizer, conversation(30))) == 3  # the reply and the end-of-turn token, not the prompt
    longer = conversation(1) + [{"role": "user", "content": "And 30+30?"}, {"role": "assistant", "content": "60"}]
    assert len(ev.reply_logprobs(base, tokenizer, longer)) == 3  # an earlier assistant turn is only context


def test_a_model_that_knows_nothing_scores_about_the_vocabulary(tiny):
    tokenizer, model = tiny
    base = model()
    result = score([ev.reply_logprobs(base, tokenizer, conversation(i)) for i in range(30, 40)])
    assert result.loss == pytest.approx(math.log(len(tokenizer)), abs=0.15)  # a random model is close to uniform: ln 295 = 5.69
    assert 0.8 * len(tokenizer) < result.perplexity < 1.1 * len(tokenizer)


def test_a_template_that_does_not_start_the_chat_with_the_prompt_is_refused(tiny):
    pytest.importorskip("torch")
    odd = types.SimpleNamespace(apply_chat_template=lambda messages, tokenize, add_generation_prompt=False: "AAA" if add_generation_prompt else "BBB")
    with pytest.raises(ValueError, match="cannot be found"):
        ev.reply_logprobs(types.SimpleNamespace(device="cpu"), odd, conversation(1))


@pytest.mark.parametrize("whole_ids, message", [([[9, 2, 3]], "do not tokenize alike"), ([[1, 2]], "reply has no tokens")])
def test_a_boundary_that_tokenizes_differently_or_a_reply_without_tokens_is_refused(tiny, whole_ids, message):
    import torch

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
            return "prompt" if add_generation_prompt else "prompt reply"

        def __call__(self, text, add_special_tokens, return_tensors=None):
            return {"input_ids": [1, 2] if return_tensors is None else torch.tensor(whole_ids)}

    with pytest.raises(ValueError, match=message):
        ev.reply_logprobs(types.SimpleNamespace(device="cpu"), Tokenizer(), conversation(1))


def test_with_the_adapter_switched_off_the_model_is_the_base_model(tiny, trained):
    tokenizer, model = tiny
    config, adapter, _, held = trained
    base, tuned = ev.hf_scorers(config, adapter, model=model(), tokenizer=tokenizer)
    fresh = model()
    for chat in held:
        assert base(chat) == pytest.approx(ev.reply_logprobs(fresh, tokenizer, chat), abs=1e-6)
    assert any(abs(a - b) > 1e-3 for chat in held for a, b in zip(base(chat), tuned(chat)))  # and the adapter does change the scores


def test_an_adapter_that_was_never_trained_changes_nothing(tiny, tmp_path):
    from peft import LoraConfig, get_peft_model

    tokenizer, model = tiny
    get_peft_model(model(), LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM")).save_pretrained(tmp_path / "fresh")
    base, tuned = ev.hf_scorers(cpu_config(tmp_path), str(tmp_path / "fresh"), model=model(), tokenizer=tokenizer)  # LoRA's B starts at zero
    result = ev.compare_models([conversation(i) for i in range(5)], base, tuned)
    assert result.ties == 5 and result.verdict == "no clear difference"


def test_scores_do_not_change_between_calls_even_with_a_dropout_adapter_on_a_base_left_in_train_mode(tiny, tmp_path):
    from peft import LoraConfig, get_peft_model

    tokenizer, model = tiny
    peft_model = get_peft_model(model(), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.5, target_modules="all-linear", task_type="CAUSAL_LM"))
    for parameter in peft_model.parameters():  # make the adapter do something, so dropout inside it would show
        if parameter.requires_grad:
            parameter.data.add_(0.05)
    peft_model.save_pretrained(tmp_path / "noisy")
    _, tuned = ev.hf_scorers(cpu_config(tmp_path), str(tmp_path / "noisy"), model=model().train(), tokenizer=tokenizer)
    assert tuned(conversation(5)) == tuned(conversation(5))


def test_training_lowers_the_loss_on_held_out_rows(tiny, trained):
    tokenizer, model = tiny
    config, adapter, train_rows, held = trained
    assert ev.leaked([{"messages": chat} for chat in held], train_rows) == 0
    result = ev.compare_models(held, *ev.hf_scorers(config, adapter, model=model(), tokenizer=tokenizer))
    assert result.tuned.loss < result.base.loss and result.tuned.perplexity < result.base.perplexity
    assert result.wins >= 13 and result.verdict == "tuned is better"
    assert result.base.tokens == 47  # the same 47 reply tokens under both models


def test_the_trainers_own_eval_loss_agrees_with_these_numbers(tiny, trained, tmp_path):
    """TRL's ``eval_loss`` on prompt-completion rows covers the completion only. It averages per batch: with batches of
    one it is the mean of the examples' losses, and with the whole set in one batch it is the token-pooled loss."""
    for name in ("trl", "datasets"):
        pytest.importorskip(name)
    from datasets import Dataset
    from peft import PeftModel
    from trl import SFTConfig, SFTTrainer

    tokenizer, model = tiny
    config, adapter, _, held = trained
    base_scorer, tuned_scorer = ev.hf_scorers(config, adapter, model=model(), tokenizer=tokenizer)
    rows = Dataset.from_list([{"prompt": chat[:-1], "completion": [chat[-1]]} for chat in held])

    def eval_loss(candidate, batch):
        args = SFTConfig(output_dir=str(tmp_path / f"eval{batch}"), per_device_eval_batch_size=batch, use_cpu=True, bf16=False, fp16=False,
                         report_to="none", max_length=64)
        return SFTTrainer(model=candidate, args=args, train_dataset=rows, eval_dataset=rows, processing_class=tokenizer).evaluate()["eval_loss"]

    scored = ev.compare_models(held, base_scorer, tuned_scorer)
    assert eval_loss(model(), 1) == pytest.approx(sum(cross_entropy(base_scorer(chat)) for chat in held) / len(held), abs=1e-4)
    assert eval_loss(model(), len(held)) == pytest.approx(scored.base.loss, abs=1e-4)
    assert eval_loss(PeftModel.from_pretrained(model(), adapter).eval(), len(held)) == pytest.approx(scored.tuned.loss, abs=1e-4)


def test_the_command_line_scores_a_saved_model_and_adapter(tiny, trained, tmp_path, capsys):
    """End to end on real files: a base model and tokenizer saved to a folder, an adapter trained from them, and a JSONL file."""
    from transformers import AutoModelForCausalLM

    from genai30.lora import run_sft

    tokenizer, model = tiny
    model().save_pretrained(tmp_path / "base")
    tokenizer.save_pretrained(tmp_path / "base")
    _, _, train_rows, held = trained
    config = cpu_config(tmp_path / "out", epochs=2).updated({"model": str(tmp_path / "base")})
    adapter = run_sft(config, train_rows, model=AutoModelForCausalLM.from_pretrained(tmp_path / "base"), tokenizer=tokenizer,
                      overrides={"bf16": False, "fp16": False, "use_cpu": True})["adapter"]
    heldout = write_data(tmp_path / "held.jsonl", rows=[{"messages": chat} for chat in held])
    capsys.readouterr()  # the Trainer's progress output
    code = ev.main(["--data", heldout, "--adapter", adapter, "--set", "quant.bits=16", "--set", "quant.compute_dtype=float32", "--json"])
    out, err = capsys.readouterr()  # no --model: the base model's folder comes from the adapter's own adapter_config.json
    data = json.loads(out)
    assert code == 0, err
    assert (data["examples"], data["tokens"]) == (15, 47) and data["tuned"]["loss"] < data["base"]["loss"]
