import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from genai30.lora import (ADAPTER_BYTES, ALL_LINEAR, ATTENTION, BITS, GPUS, MLP, OPTIMIZER_BYTES, PRESETS, Estimate,
                          ModelSpec, activation_bytes, compare, estimate, format_table, full_finetune, resolve_targets,
                          weight_bits)
from genai30.lora.__main__ import main

GIB = 1024 ** 3

# Small enough to count by hand. head dim 4, so q and o are 8x8, k and v are 8x4.
#   one layer: attention 64+32+32+64 = 192, MLP 3 x 128 = 384, so 576; two layers = 1152
#   embeddings 2 x 10 x 8 = 160, norms (2 x 2 + 1) x 8 = 40; total 1352
TINY = ModelSpec(hidden=8, layers=2, heads=2, kv_heads=1, intermediate=16, vocab=10)


# ---------- counting weights ----------

@pytest.mark.parametrize("name, total", [
    ("1b", 1_235_814_400), ("3b", 3_212_749_824), ("7b", 6_738_415_616),
    ("8b", 8_030_261_248), ("13b", 13_015_864_320), ("70b", 70_553_706_496),
])
def test_presets_match_the_published_parameter_counts(name, total):
    assert PRESETS[name].total_params == total


def test_tiny_model_counts_by_hand():
    assert TINY.dim == 4
    assert TINY.linear_shapes() == {"q_proj": (8, 8), "k_proj": (8, 4), "v_proj": (8, 4), "o_proj": (8, 8),
                                    "gate_proj": (8, 16), "up_proj": (8, 16), "down_proj": (16, 8)}
    assert TINY.linear_params == 1152
    assert TINY.total_params == 1152 + 160 + 40


def test_tied_embeddings_count_the_table_once():
    tied = ModelSpec(hidden=8, layers=2, heads=2, kv_heads=1, intermediate=16, vocab=10, tied_embeddings=True)
    assert TINY.total_params - tied.total_params == 10 * 8


def test_ungated_mlp_has_two_matrices_and_no_gate():
    plain = ModelSpec(hidden=8, layers=2, heads=2, kv_heads=1, intermediate=16, vocab=10, gated_mlp=False)
    assert "gate_proj" not in plain.linear_shapes()
    assert TINY.linear_params - plain.linear_params == 2 * 8 * 16
    with pytest.raises(ValueError, match="no gate_proj"):
        plain.lora_params(4, ["gate_proj"])
    assert plain.lora_params(4, ["up_proj", "down_proj"]) == 2 * 4 * (24 + 24)


def test_head_dim_can_differ_from_hidden_over_heads():
    wide = ModelSpec(hidden=2560, layers=1, heads=32, kv_heads=8, intermediate=100, vocab=10, head_dim=128)
    shapes = wide.linear_shapes()
    assert shapes["q_proj"] == (2560, 4096)
    assert shapes["k_proj"] == (2560, 1024)
    assert shapes["o_proj"] == (4096, 2560)


@pytest.mark.parametrize("field", ["hidden", "layers", "heads", "kv_heads", "intermediate", "vocab"])
def test_a_shape_must_be_positive(field):
    values = dict(hidden=8, layers=2, heads=2, kv_heads=1, intermediate=16, vocab=10)
    values[field] = 0
    with pytest.raises(ValueError, match=field):
        ModelSpec(**values)


def test_heads_must_be_a_multiple_of_kv_heads():
    with pytest.raises(ValueError, match="multiple of kv_heads"):
        ModelSpec(hidden=12, layers=1, heads=6, kv_heads=4, intermediate=8, vocab=5)
    with pytest.raises(ValueError, match="head_dim"):
        ModelSpec(hidden=8, layers=1, heads=2, kv_heads=1, intermediate=8, vocab=5, head_dim=0)


# ---------- counting LoRA weights ----------

def test_lora_params_by_hand():
    # per matrix r x (d_in + d_out); two layers
    assert TINY.lora_params(2) == 2 * (2 * 16 + 2 * 12 + 2 * 12 + 2 * 16) == 224
    assert TINY.lora_params(1, ["q_proj", "v_proj"]) == 2 * (16 + 12) == 56
    assert TINY.lora_params(1, "all-linear") == 2 * (56 + 3 * 24) == 256


def test_lora_params_known_figures():
    assert PRESETS["7b"].lora_params(8, "q_proj,v_proj") == 4_194_304  # the figure PEFT prints for this setup
    assert PRESETS["8b"].lora_params(16, "all-linear") == 41_943_040
    assert PRESETS["8b"].lora_params(8) == 6_815_744


def test_lora_params_grow_in_step_with_rank_and_targets():
    spec = PRESETS["8b"]
    assert spec.lora_params(32) == 4 * spec.lora_params(8)
    assert spec.lora_params(8, ALL_LINEAR) > spec.lora_params(8, ATTENTION) > spec.lora_params(8, ["q_proj"])
    assert spec.lora_params(8, ALL_LINEAR) == spec.lora_params(8, ATTENTION) + spec.lora_params(8, MLP)


def test_lora_params_equals_the_sum_over_every_matrix():
    for spec in PRESETS.values():
        for rank in (1, 4, 64):
            brute = sum(rank * (d_in + d_out) for _ in range(spec.layers) for d_in, d_out in spec.linear_shapes().values())
            assert spec.lora_params(rank, ALL_LINEAR) == brute


def test_lora_needs_a_positive_rank():
    for rank in (0, -4):
        with pytest.raises(ValueError, match="rank"):
            TINY.lora_params(rank)


@pytest.mark.parametrize("given, expected", [
    ("attention", ATTENTION),
    (" Attention ", ATTENTION),
    ("all-linear", ALL_LINEAR),
    ("all_linear", ALL_LINEAR),
    ("q_proj,v_proj", ("q_proj", "v_proj")),
    ("q_proj, v_proj ,", ("q_proj", "v_proj")),
    (["v_proj", "q_proj", "v_proj"], ("v_proj", "q_proj")),
    (("o_proj",), ("o_proj",)),
])
def test_resolve_targets(given, expected):
    assert resolve_targets(given) == expected


@pytest.mark.parametrize("bad", ["", " , ", [], "q_proj,wq", ["lm_head"]])
def test_resolve_targets_rejects_nothing_and_unknown_names(bad):
    with pytest.raises(ValueError):
        resolve_targets(bad)
    with pytest.raises(ValueError, match="choose from"):
        resolve_targets("bogus")


# ---------- reading a config.json ----------

LLAMA_8B_CONFIG = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
                   "intermediate_size": 14336, "vocab_size": 128256, "tie_word_embeddings": False,
                   "model_type": "llama", "rope_theta": 500000.0}


def test_from_config_reads_llama_style_fields():
    assert ModelSpec.from_config(LLAMA_8B_CONFIG) == PRESETS["8b"]


def test_from_config_defaults_and_options():
    config = {key: value for key, value in LLAMA_8B_CONFIG.items() if key not in ("num_key_value_heads", "tie_word_embeddings")}
    spec = ModelSpec.from_config(config)
    assert spec.kv_heads == 32 and spec.tied_embeddings is False
    assert ModelSpec.from_config({**config, "num_key_value_heads": None}).kv_heads == 32
    assert ModelSpec.from_config({**config, "tie_word_embeddings": True}).tied_embeddings is True
    assert ModelSpec.from_config({**config, "head_dim": 64}).dim == 64
    assert ModelSpec.from_config(config, gated_mlp=False).gated_mlp is False


def test_from_config_names_the_missing_field_and_refuses_experts():
    with pytest.raises(ValueError, match="'num_hidden_layers'"):
        ModelSpec.from_config({key: value for key, value in LLAMA_8B_CONFIG.items() if key != "num_hidden_layers"})
    with pytest.raises(ValueError, match="mixture-of-experts"):
        ModelSpec.from_config({**LLAMA_8B_CONFIG, "num_local_experts": 8})


# ---------- bits per weight ----------

def test_weight_bits():
    assert weight_bits("fp32") == 32
    assert weight_bits("bf16") == weight_bits("fp16") == 16
    assert weight_bits("int8") == 8
    assert weight_bits("nf4") == pytest.approx(4.127, abs=0.0005)  # the QLoRA paper's 0.127 bit of overhead
    assert weight_bits("nf4") == 4 + 0.125 + 32 / (64 * 256)
    assert weight_bits("fp4", double_quant=False) == 4.5
    assert weight_bits("nf4", double_quant=False, block=128) == 4.25


def test_weight_bits_rejects_unknown_precision():
    with pytest.raises(ValueError, match="unknown precision 'int3'"):
        weight_bits("int3")


# ---------- activations and logits ----------

def test_activation_bytes_by_hand():
    # batch 2, seq 4, hidden 8: 64 token-vectors. One layer without attention scores: 64 x 34 = 2176.
    assert activation_bytes(TINY, 2, 4, checkpointing=False, flash=True) == 2 * 2176
    assert activation_bytes(TINY, 2, 4, checkpointing=False, flash=False) == 2 * 64 * (34 + 5 * 2 * 4 / 8) == 4992
    assert activation_bytes(TINY, 2, 4, checkpointing=True, flash=True) == 2 * 2 * 64 + 2176 == 2432


def test_checkpointing_and_flash_both_save_memory():
    spec = PRESETS["8b"]
    plain = activation_bytes(spec, 1, 2048, checkpointing=False, flash=False)
    assert plain > activation_bytes(spec, 1, 2048, checkpointing=False, flash=True)
    assert activation_bytes(spec, 1, 2048, checkpointing=False, flash=True) > activation_bytes(spec, 1, 2048)


def test_activations_scale_with_batch_and_with_seq_squared_only_without_flash():
    spec = PRESETS["1b"]
    assert activation_bytes(spec, 4, 512) == 4 * activation_bytes(spec, 1, 512)
    assert activation_bytes(spec, 1, 1024) == 2 * activation_bytes(spec, 1, 512)
    slow = lambda seq: activation_bytes(spec, 1, seq, checkpointing=False, flash=False)  # noqa: E731
    assert slow(8192) / slow(4096) > 2.0
    assert slow(8192) / slow(4096) < 4.0


# ---------- estimates ----------

def test_estimate_parts_for_the_tiny_model_by_hand():
    e = estimate(TINY, rank=2, precision="nf4", batch=2, seq=4)
    assert e.trainable == 224
    assert e.weights == pytest.approx(1152 * (4 + 0.125 + 32 / 16384) / 8 + 200 * 2)  # linear at 4-bit, the rest 16-bit
    assert e.adapters == e.gradients == 224 * 4
    assert e.optimizer == 224 * 2  # the default optimizer keeps one byte per state
    assert e.activations == 2432
    assert e.logits == 2 * 4 * 10 * 8
    assert e.total_gib * GIB == pytest.approx(e.weights + e.adapters + e.gradients + e.optimizer + 2432 + 640)
    assert e.total_params == 1352 and e.trainable_percent == pytest.approx(100 * 224 / 1352)


def test_unquantized_weights_cost_the_plain_number_of_bytes():
    spec = PRESETS["1b"]
    assert estimate(spec, precision="bf16").weights == spec.total_params * 2
    assert estimate(spec, precision="fp16").weights == spec.total_params * 2
    assert estimate(spec, precision="fp32").weights == spec.total_params * 4


def test_int8_and_4bit_weights_by_formula():
    spec = PRESETS["8b"]
    other = (spec.total_params - spec.linear_params) * 2  # embeddings, output layer and norms stay 16-bit
    assert estimate(spec, precision="int8").weights == spec.linear_params + other
    assert estimate(spec, precision="nf4").weights == pytest.approx(spec.linear_params * weight_bits("nf4") / 8 + other)
    assert estimate(spec, precision="nf4").weights / GIB == pytest.approx(5.31, abs=0.01)


def test_double_quantization_saves_a_little():
    spec = PRESETS["8b"]
    saved = estimate(spec, double_quant=False).weights - estimate(spec).weights
    assert saved == pytest.approx(spec.linear_params * (0.5 - 0.126953125) / 8)
    assert 0.3 * GIB < saved < 0.4 * GIB


def test_lower_precision_always_uses_less_memory():
    spec = PRESETS["8b"]
    totals = [estimate(spec, precision=p).total_gib for p in ("fp32", "bf16", "int8", "nf4")]
    assert totals == sorted(totals, reverse=True) and len(set(totals)) == 4


def test_adapter_dtype_changes_adapters_and_gradients_only():
    wide, narrow = estimate(TINY, rank=4), estimate(TINY, rank=4, adapter_dtype="bf16")
    assert narrow.adapters == wide.adapters / 2 and narrow.gradients == wide.gradients / 2
    assert narrow.weights == wide.weights and narrow.optimizer == wide.optimizer
    assert estimate(TINY, rank=4, adapter_dtype="fp16").adapters == narrow.adapters


def test_optimizer_state_follows_the_table():
    for name, per_weight in OPTIMIZER_BYTES.items():
        assert estimate(TINY, optimizer=name).optimizer == per_weight * estimate(TINY).trainable
    assert OPTIMIZER_BYTES["adamw_torch"] == 4 * OPTIMIZER_BYTES["adamw_bnb_8bit"]


def test_rank_and_targets_move_only_the_training_parts():
    spec = PRESETS["8b"]
    small, big = estimate(spec, rank=8), estimate(spec, rank=64, targets=ALL_LINEAR)
    assert big.weights == small.weights and big.activations == small.activations
    assert big.trainable > 10 * small.trainable and big.adapters > small.adapters and big.optimizer > small.optimizer


def test_labels_name_the_method():
    assert estimate(TINY, precision="nf4", rank=16).label == "QLoRA nf4 r=16"
    assert estimate(TINY, precision="fp4").label.startswith("QLoRA")
    assert estimate(TINY, precision="bf16").label == "LoRA bf16 r=8"
    assert full_finetune(TINY).label == "full fine-tune fp32"


@pytest.mark.parametrize("kwargs, message", [
    ({"rank": 0}, "rank"),
    ({"precision": "int3"}, "unknown precision"),
    ({"optimizer": "lion"}, "unknown optimizer"),
    ({"adapter_dtype": "int8"}, "adapter_dtype"),
    ({"batch": 0}, "batch and seq"),
    ({"seq": 0}, "batch and seq"),
    ({"targets": "bogus"}, "choose from"),
])
def test_estimate_rejects_bad_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        estimate(TINY, **kwargs)


# ---------- full fine-tune and the comparison ----------

def test_full_finetune_costs_sixteen_bytes_a_weight_before_activations():
    spec = PRESETS["8b"]
    e = full_finetune(spec)
    assert e.trainable == e.total_params == spec.total_params and e.adapters == 0
    assert e.weights + e.gradients + e.optimizer == 16 * spec.total_params
    assert (e.weights + e.gradients + e.optimizer) / GIB == pytest.approx(119.66, abs=0.01)
    pure = full_finetune(spec, precision="bf16")
    assert pure.weights + pure.gradients + pure.optimizer == 12 * spec.total_params
    eight_bit = full_finetune(spec, precision="bf16", optimizer="adamw_bnb_8bit")
    assert eight_bit.weights + eight_bit.gradients + eight_bit.optimizer == 6 * spec.total_params


def test_full_finetune_rejects_quantized_weights_and_bad_settings():
    with pytest.raises(ValueError, match="fp32, bf16 or fp16"):
        full_finetune(TINY, precision="nf4")
    with pytest.raises(ValueError, match="unknown optimizer"):
        full_finetune(TINY, optimizer="lion")
    with pytest.raises(ValueError, match="batch and seq"):
        full_finetune(TINY, batch=0)


def test_compare_runs_from_full_down_to_qlora():
    rows = compare(PRESETS["8b"], rank=16, batch=2, seq=512)
    assert [row.label for row in rows] == ["full fine-tune fp32", "LoRA bf16 r=16", "LoRA int8 r=16", "QLoRA nf4 r=16"]
    totals = [row.total_gib for row in rows]
    assert totals == sorted(totals, reverse=True)
    assert totals[0] > 100 and totals[-1] < 10
    assert len({row.activations for row in rows}) == 1  # same batch and length for every row
    assert rows[1].trainable == rows[2].trainable == rows[3].trainable < rows[0].trainable


def test_compare_passes_the_optimizer_to_the_lora_rows_only():
    rows = compare(TINY, optimizer="adamw_torch")
    assert rows[0].optimizer == rows[0].trainable * 8
    assert rows[3].optimizer == rows[3].trainable * 8
    assert compare(TINY)[3].optimizer == compare(TINY)[3].trainable * 2


def test_the_8b_story_in_numbers():
    # The point of the day: the same model on a 16 GiB GPU.
    full, bf16, int8, nf4 = compare(PRESETS["8b"], rank=16)
    assert not full.fits(GPUS["t4"]) and not bf16.fits(GPUS["t4"])  # 16 GiB of 16-bit weights alone is too much
    assert int8.fits(GPUS["t4"]) and nf4.fits(GPUS["t4"])
    assert bf16.fits(GPUS["l4"]) and not full.fits(GPUS["a100-80"])


# ---------- fits and printing ----------

def test_fits_keeps_a_reserve():
    e = Estimate("x", 100, 10, GIB, 0, 0, 0, 0, 0)
    assert e.total_gib == 1.0
    assert e.fits(2.0) and not e.fits(1.99)
    assert e.fits(1.5, reserve_gib=0.5) and not e.fits(1.5, reserve_gib=0.6)


def test_format_lists_every_part_and_the_verdict():
    text = estimate(PRESETS["8b"], rank=16).format(16)
    for part in Estimate.PARTS:
        assert part in text
    assert "QLoRA nf4 r=16: 8.03B weights, 13,631,488 trained (0.17%)" in text
    assert "total" in text and "fits in 16 GiB" in text and "does not fit" not in text
    assert "does not fit in 16 GiB" in full_finetune(PRESETS["8b"]).format(16)
    assert "GiB" in estimate(TINY).format() and "fits" not in estimate(TINY).format()


def test_format_table_shape():
    rows = compare(PRESETS["8b"])
    plain = format_table(rows).splitlines()
    assert len(plain) == 1 + 4 + 1 and "fits" not in plain[0]
    with_gpu = format_table(rows, 24).splitlines()
    assert with_gpu[0].endswith("fits")
    assert [line.split()[-1] for line in with_gpu[1:5]] == ["no", "yes", "yes", "yes"]
    assert [line.split()[-1] for line in format_table(rows, 16).splitlines()[1:5]] == ["no", "no", "yes", "yes"]
    assert "13,631,488" not in "\n".join(plain) and f"{rows[1].trainable:,}" in "\n".join(plain)


def test_the_lookup_tables_have_the_names_the_docs_use():
    assert set(ADAPTER_BYTES) == {"fp32", "bf16", "fp16"}
    assert set(BITS) == {"fp32", "bf16", "fp16", "int8", "nf4", "fp4"}
    assert GPUS["t4"] == 16 and GPUS["a100-80"] == 80


# ---------- the command line ----------

def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_prints_an_estimate(capsys):
    code, out, err = run(capsys)
    assert code == 0 and err == ""
    assert "QLoRA nf4 r=8: 8.03B weights, 6,815,744 trained" in out
    assert "fits in" not in out


def test_cli_known_adapter_size(capsys):
    code, out, _ = run(capsys, "--model", "7b", "--targets", "q_proj,v_proj", "--rank", "8")
    assert code == 0 and "4,194,304 trained" in out


def test_cli_compare_table(capsys):
    code, out, _ = run(capsys, "--model", "1b", "--rank", "16", "--compare")
    assert code == 0
    assert out.count("full fine-tune") == 1 and "LoRA bf16 r=16" in out and "QLoRA nf4 r=16" in out


def test_cli_gpu_verdict_sets_the_exit_code(capsys):
    code, out, _ = run(capsys, "--model", "70b", "--gpu", "t4")
    assert code == 1 and "does not fit in 16 GiB" in out
    code, out, _ = run(capsys, "--model", "70b", "--gpu", "a100-80")
    assert code == 0 and "fits in 80 GiB" in out
    code, out, _ = run(capsys, "--model", "1b", "--gpu", "12.5")
    assert code == 0 and "fits in 12.5 GiB" in out


def test_cli_compare_with_gpu_adds_the_fits_column(capsys):
    code, out, _ = run(capsys, "--model", "8b", "--gpu", "t4", "--compare")
    assert code == 0 and out.count("  yes") == 2 and out.count("  no") == 2


def test_cli_settings_change_the_numbers(capsys):
    def total(*extra):
        _, out, _ = run(capsys, "--model", "1b", *extra)
        return float([line for line in out.splitlines() if line.strip().startswith("total")][0].split()[1])
    base = total()
    assert total("--no-checkpointing") > base
    assert total("--batch", "8") > base
    assert total("--seq", "4096") > base
    assert total("--precision", "bf16") > base
    assert total("--no-double-quant") > base
    assert total("--rank", "128", "--targets", "all-linear") > base
    assert total("--adapter-dtype", "bf16") <= base
    assert total("--optimizer", "adamw_torch") >= base


def test_cli_reads_a_config_file(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(LLAMA_8B_CONFIG), encoding="utf-8")
    code, out, _ = run(capsys, "--config", str(path))
    assert code == 0 and "8.03B weights, 6,815,744 trained" in out


@pytest.mark.parametrize("content, message", [
    (None, "failed"),  # no such file
    ("{not json", "failed"),
    (json.dumps({"hidden_size": 8}), "num_attention_heads"),
    (json.dumps({**LLAMA_8B_CONFIG, "num_experts": 8}), "mixture-of-experts"),
])
def test_cli_reports_a_bad_config(tmp_path, capsys, content, message):
    path = tmp_path / "config.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    code, out, err = run(capsys, "--config", str(path))
    assert code == 1 and out == "" and message in err


@pytest.mark.parametrize("argv, message", [
    (["--gpu", "nonsense"], "unknown GPU"),
    (["--gpu=-5"], "positive"),
    (["--targets", "bogus"], "choose from"),
    (["--rank", "0"], "rank"),
    (["--batch", "0"], "batch and seq"),
])
def test_cli_reports_bad_values_without_a_traceback(capsys, argv, message):
    code, out, err = run(capsys, *argv)
    assert code == 1 and out == "" and message in err and err.startswith("failed:")


def test_cli_rejects_a_preset_together_with_a_config(tmp_path):
    with pytest.raises(SystemExit) as stop:
        main(["--model", "1b", "--config", str(tmp_path / "x.json")])
    assert stop.value.code == 2


def test_cli_runs_as_a_module():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    done = subprocess.run([sys.executable, "-m", "genai30.lora", "--model", "1b", "--gpu", "t4"], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "QLoRA nf4 r=8" in done.stdout and "fits in 16 GiB" in done.stdout
