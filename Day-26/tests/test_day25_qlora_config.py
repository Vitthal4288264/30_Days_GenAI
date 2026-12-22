import json
import os
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from genai30.lora import (ALL_LINEAR, ATTENTION, GPUS, PRESETS, Lora, ModelSpec, QLoRAConfig, Quantization, Training,
                          check, errors, estimate, recommend, resolve_gpu, summarize)
from genai30.lora.config_cli import main, parse_changes

DEFAULT = QLoRAConfig()


def found(issues, where):
    return [item for item in issues if item.where == where]


def tweak(**sections):
    """The default config with ``{"lora": {"rank": 8}}``-style changes, which are not validated until ``check``."""
    return DEFAULT.updated(sections)


# ---------- defaults and the real-library keyword arguments ----------

def test_defaults_are_the_papers_choices():
    assert DEFAULT.quant == Quantization(bits=4, quant_type="nf4", double_quant=True, compute_dtype="bfloat16")
    assert (DEFAULT.lora.rank, DEFAULT.lora.alpha, DEFAULT.lora.targets) == (64, 16, ALL_LINEAR)
    train = DEFAULT.train
    assert (train.learning_rate, train.max_grad_norm, train.effective_batch) == (2e-4, 0.3, 16)
    assert (train.optimizer, train.gradient_checkpointing, train.precision) == ("paged_adamw_32bit", True, "bf16")
    assert DEFAULT.model == "" and train.report_to == "none"


def test_default_config_has_no_issues():
    assert check(DEFAULT) == []


def test_bnb_kwargs_for_4bit():
    assert DEFAULT.quant.bnb_kwargs() == {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                          "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16"}


def test_bnb_kwargs_follow_the_settings():
    kwargs = Quantization(quant_type="fp4", double_quant=False, compute_dtype="float16").bnb_kwargs()
    assert (kwargs["bnb_4bit_quant_type"], kwargs["bnb_4bit_use_double_quant"], kwargs["bnb_4bit_compute_dtype"]) == (
        "fp4", False, "float16")


def test_bnb_kwargs_for_8bit_and_unquantized():
    assert Quantization(bits=8).bnb_kwargs() == {"load_in_8bit": True}
    assert Quantization(bits=16).bnb_kwargs() == {}


def test_bnb_kwargs_refuse_other_bit_widths():
    with pytest.raises(ValueError, match="4, 8 or 16"):
        Quantization(bits=3).bnb_kwargs()


@pytest.mark.parametrize("bits, quant_type, dtype, expected", [
    (4, "nf4", "bfloat16", "nf4"), (4, "fp4", "float16", "fp4"), (8, "nf4", "bfloat16", "int8"),
    (16, "nf4", "bfloat16", "bf16"), (16, "nf4", "float16", "fp16"), (16, "nf4", "float32", "fp32"),
])
def test_precision_is_the_name_the_memory_estimate_uses(bits, quant_type, dtype, expected):
    assert Quantization(bits=bits, quant_type=quant_type, compute_dtype=dtype).precision == expected


def test_peft_kwargs():
    assert DEFAULT.lora.peft_kwargs() == {
        "r": 64, "lora_alpha": 16, "lora_dropout": 0.1, "target_modules": list(ALL_LINEAR), "bias": "none",
        "task_type": "CAUSAL_LM"}


def test_lora_scale_is_alpha_over_rank():
    assert Lora(rank=64, alpha=16).scale == 0.25
    assert Lora(rank=8, alpha=16).scale == 2
    assert Lora(rank=0).scale == 0.0


def test_sft_kwargs_exact():
    assert DEFAULT.train.sft_kwargs() == {
        "output_dir": "outputs/qlora", "num_train_epochs": 1.0, "max_steps": -1, "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16, "learning_rate": 2e-4, "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 10, "weight_decay": 0.0, "max_grad_norm": 0.3, "optim": "paged_adamw_32bit",
        "max_length": 1024, "packing": False, "gradient_checkpointing": True, "bf16": True, "fp16": False, "seed": 42,
        "logging_steps": 10, "save_steps": 200, "report_to": "none",
        "gradient_checkpointing_kwargs": {"use_reentrant": False}}


def test_sft_kwargs_fp16_and_no_checkpointing():
    kwargs = Training(precision="fp16", gradient_checkpointing=False).sft_kwargs()
    assert (kwargs["fp16"], kwargs["bf16"]) == (True, False)
    assert kwargs["gradient_checkpointing"] is False and "gradient_checkpointing_kwargs" not in kwargs


def test_effective_batch():
    assert Training(batch_size=4, grad_accum=8).effective_batch == 32


# ---------- JSON and strict loading ----------

def test_dict_round_trip():
    config = tweak(lora={"rank": 8, "targets": ["q_proj", "v_proj"]}, train={"learning_rate": 1e-4}, quant={"bits": 8})
    assert QLoRAConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["lora"]["targets"] == ["q_proj", "v_proj"]


def test_file_round_trip(tmp_path):
    config = recommend("t4", PRESETS["8b"], model="./base-model")
    path = tmp_path / "qlora.json"
    config.save(path)
    assert QLoRAConfig.load(path) == config
    assert path.read_text(encoding="utf-8").endswith("}\n")
    assert json.loads(path.read_text(encoding="utf-8"))["model"] == "./base-model"


def test_missing_sections_and_keys_take_the_defaults():
    assert QLoRAConfig.from_dict({}) == DEFAULT
    partial = QLoRAConfig.from_dict({"lora": {"rank": 8}})
    assert (partial.lora.rank, partial.lora.alpha, partial.train) == (8, 16, DEFAULT.train)


@pytest.mark.parametrize("data, message", [
    ({"quantisation": {}}, "unknown setting"),
    ({"quant": {"bit": 4}}, "unknown quant setting"),
    ({"lora": {"rnak": 8}}, "unknown lora setting"),
    ({"train": {"lr": 1e-4}}, "unknown train setting"),
    ({"lora": 8}, "lora must be an object"),
    ({"train": None}, "train must be an object"),
    ({"lora": {"targets": ["q_proj", "bogus"]}}, "unknown target module"),
    ({"lora": {"targets": 7}}, "string or a list"),
    ({"lora": {"targets": ["q_proj", 7]}}, "string or a list"),
    ({"lora": {"targets": []}}, "no target modules"),
])
def test_from_dict_is_strict(data, message):
    with pytest.raises(ValueError, match=message):
        QLoRAConfig.from_dict(data)


def test_from_dict_needs_an_object():
    with pytest.raises(ValueError, match="JSON object"):
        QLoRAConfig.from_dict([1, 2])


@pytest.mark.parametrize("targets, expected", [("attention", ATTENTION), ("all-linear", ALL_LINEAR),
                                               ("q_proj,v_proj", ("q_proj", "v_proj")), (["o_proj"], ("o_proj",))])
def test_targets_can_be_named_several_ways(targets, expected):
    assert QLoRAConfig.from_dict({"lora": {"targets": targets}}).lora.targets == expected


def test_load_reports_bad_files(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        QLoRAConfig.load(bad)
    with pytest.raises(OSError):
        QLoRAConfig.load(tmp_path / "missing.json")


def test_updated_merges_sections_and_leaves_the_original():
    changed = DEFAULT.updated({"lora": {"rank": 32}, "model": "m"})
    assert (changed.lora.rank, changed.lora.alpha, changed.model) == (32, 16, "m")
    assert DEFAULT.lora.rank == 64 and DEFAULT.model == ""


def test_updated_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown"):
        DEFAULT.updated({"lora": {"rnak": 1}})
    with pytest.raises(ValueError, match="unknown setting"):
        DEFAULT.updated({"nothing": 1})


# ---------- recommend ----------

def test_recommend_without_a_gpu_uses_bf16():
    config = recommend()
    assert (config.quant.compute_dtype, config.train.precision) == ("bfloat16", "bf16")


def test_recommend_uses_fp16_on_a_t4():
    config = recommend("T4")
    assert (config.quant.compute_dtype, config.train.precision) == ("float16", "fp16")


@pytest.mark.parametrize("gpu", [name for name in GPUS if name != "t4"] + [24, "40"])
def test_recommend_uses_bf16_elsewhere(gpu):
    assert recommend(gpu).train.precision == "bf16"


@pytest.mark.parametrize("shape, rate, dropout", [("1b", 2e-4, 0.1), ("8b", 2e-4, 0.1), ("13b", 2e-4, 0.1),
                                                  ("70b", 1e-4, 0.05)])
def test_recommend_follows_the_papers_size_split(shape, rate, dropout):
    config = recommend(spec=PRESETS[shape])
    assert (config.train.learning_rate, config.lora.dropout) == (rate, dropout)


def test_recommend_takes_a_model_and_changes():
    config = recommend("t4", model="./base", lora={"rank": 8}, train={"batch_size": 2})
    assert (config.model, config.lora.rank, config.train.batch_size, config.train.precision) == ("./base", 8, 2, "fp16")


@pytest.mark.parametrize("gpu", ["h200", 0, -4, "sixteen"])
def test_recommend_refuses_an_unknown_gpu(gpu):
    with pytest.raises(ValueError, match="GPU"):
        recommend(gpu)


def test_resolve_gpu():
    assert resolve_gpu("A100-80") == ("a100-80", 80.0)
    assert resolve_gpu(12) == (None, 12.0)
    assert resolve_gpu("12.5") == (None, 12.5)


@pytest.mark.parametrize("gpu", GPUS)
def test_every_recommendation_checks_clean_for_an_8b_model(gpu):
    assert check(recommend(gpu, PRESETS["8b"]), PRESETS["8b"], gpu) == []


# ---------- errors ----------

ERRORS = [
    ({"quant": {"bits": 3}}, "quant.bits"),
    ({"quant": {"quant_type": "int4"}}, "quant.quant_type"),
    ({"quant": {"compute_dtype": "bf16"}}, "quant.compute_dtype"),
    ({"lora": {"rank": 0}}, "lora.rank"),
    ({"lora": {"alpha": 0}}, "lora.alpha"),
    ({"lora": {"dropout": 1.0}}, "lora.dropout"),
    ({"lora": {"dropout": -0.1}}, "lora.dropout"),
    ({"lora": {"bias": "some"}}, "lora.bias"),
    ({"train": {"batch_size": 0}}, "train.batch_size"),
    ({"train": {"grad_accum": 0}}, "train.grad_accum"),
    ({"train": {"max_length": 0}}, "train.max_length"),
    ({"train": {"logging_steps": 0}}, "train.logging_steps"),
    ({"train": {"save_steps": 0}}, "train.save_steps"),
    ({"train": {"warmup_steps": -1}}, "train.warmup_steps"),
    ({"train": {"weight_decay": -0.1}}, "train.weight_decay"),
    ({"train": {"learning_rate": 0}}, "train.learning_rate"),
    ({"train": {"max_grad_norm": 0}}, "train.max_grad_norm"),
    ({"train": {"lr_scheduler": "bogus"}}, "train.lr_scheduler"),
    ({"train": {"precision": "fp32"}}, "train.precision"),
    ({"train": {"report_to": "mlflow"}}, "train.report_to"),
    ({"train": {"optimizer": "sgd"}}, "train.optimizer"),
    ({"train": {"output_dir": "  "}}, "train.output_dir"),
    ({"train": {"max_steps": 0}}, "train.max_steps"),
    ({"train": {"max_steps": -5}}, "train.max_steps"),
    ({"train": {"epochs": 0}}, "train.epochs"),
]


@pytest.mark.parametrize("changes, where", ERRORS)
def test_each_mistake_is_an_error(changes, where):
    issues = check(tweak(**changes))
    assert [item.level for item in found(issues, where)] == ["error"]


def test_zero_epochs_are_not_an_error_when_max_steps_decides():
    issues = check(tweak(train={"epochs": 0, "max_steps": 100}))
    assert errors(issues) == [] and [item.where for item in issues] == ["train.epochs"]


def test_targets_errors():
    wrong = replace(DEFAULT, lora=replace(DEFAULT.lora, targets=("q_proj", "bogus")))
    assert "bogus" in found(check(wrong), "lora.targets")[0].message
    for bad in ((), ("q_proj", 3)):
        broken = replace(DEFAULT, lora=replace(DEFAULT.lora, targets=bad))
        assert found(check(broken), "lora.targets")[0].level == "error"


def test_every_problem_is_reported_at_once():
    issues = check(tweak(lora={"rank": 0}, train={"batch_size": 0, "optimizer": "sgd"}, quant={"bits": 2}))
    assert sorted(item.where for item in issues) == ["lora.rank", "quant.bits", "train.batch_size", "train.optimizer"]
    assert len(errors(issues)) == 4


@pytest.mark.parametrize("changes, where", [
    ({"lora": {"rank": "8"}}, "lora.rank"), ({"lora": {"rank": True}}, "lora.rank"), ({"lora": {"rank": 8.5}}, "lora.rank"),
    ({"train": {"learning_rate": "2e-4"}}, "train.learning_rate"), ({"train": {"learning_rate": True}}, "train.learning_rate"),
    ({"train": {"packing": 1}}, "train.packing"), ({"train": {"output_dir": 5}}, "train.output_dir"),
    ({"quant": {"double_quant": "yes"}}, "quant.double_quant"), ({"model": 5}, "model"),
    ({"train": {"learning_rate": float("nan")}}, "train.learning_rate"),
    ({"train": {"max_grad_norm": float("inf")}}, "train.max_grad_norm"),
])
def test_wrong_types_are_errors_and_stop_the_other_checks(changes, where):
    issues = check(tweak(**changes), PRESETS["8b"], "t4")
    assert [(item.level, item.where) for item in issues] == [("error", where)]


def test_a_whole_number_is_fine_where_a_float_goes():
    assert check(tweak(train={"epochs": 2, "weight_decay": 0})) == []


# ---------- warnings ----------

def test_constant_scheduler_ignores_warmup():
    issues = check(tweak(train={"lr_scheduler": "constant"}))
    assert [(item.level, item.where) for item in issues] == [("warning", "train.lr_scheduler")]
    assert check(tweak(train={"lr_scheduler": "constant", "warmup_steps": 0})) == []


def test_training_precision_should_match_the_compute_dtype():
    assert found(check(tweak(train={"precision": "fp16"})), "train.precision")[0].level == "warning"
    assert check(tweak(train={"precision": "fp16"}, quant={"compute_dtype": "float16"})) == []


def test_float32_compute_warns_only_when_4bit():
    assert found(check(tweak(quant={"compute_dtype": "float32"})), "quant.compute_dtype")[0].level == "warning"
    assert not found(check(tweak(quant={"bits": 8, "compute_dtype": "float32"})), "quant.compute_dtype")


def test_a_t4_has_no_bf16():
    issues = check(DEFAULT, gpu="t4")
    assert {(item.level, item.where) for item in issues} == {("warning", "train.precision"), ("warning", "quant.compute_dtype")}
    assert check(recommend("t4"), gpu="t4") == []
    assert check(DEFAULT, gpu="a100-40") == [] and check(DEFAULT, gpu=16) == []


@pytest.mark.parametrize("rate, warned", [(1e-6, True), (9e-6, True), (1e-5, False), (2e-4, False), (1e-3, False),
                                          (2e-3, True), (0.1, True)])
def test_unusual_learning_rates_warn(rate, warned):
    assert bool(found(check(tweak(train={"learning_rate": rate})), "train.learning_rate")) is warned


def test_epochs_are_ignored_when_max_steps_is_set():
    assert found(check(tweak(train={"max_steps": 500, "epochs": 3})), "train.epochs")[0].level == "warning"
    assert check(tweak(train={"max_steps": 500})) == []
    assert check(tweak(train={"epochs": 3})) == []


def test_warnings_are_not_errors():
    issues = check(tweak(train={"lr_scheduler": "constant", "learning_rate": 1e-6}))
    assert len(issues) == 2 and errors(issues) == []


def test_issue_text():
    assert str(check(tweak(lora={"rank": 0}))[0]) == "error: lora.rank: must be at least 1"


# ---------- the model's shape and the GPU ----------

def test_a_model_without_gate_proj_cannot_take_it_as_a_target():
    plain = ModelSpec(hidden=64, layers=2, heads=4, kv_heads=4, intermediate=128, vocab=100, gated_mlp=False)
    issues = check(DEFAULT, plain)
    assert "gate_proj" in found(issues, "lora.targets")[0].message
    assert check(tweak(lora={"targets": "attention"}), plain) == []


def test_70b_does_not_fit_a_16_gib_gpu_but_does_fit_80():
    spec = PRESETS["70b"]
    issues = check(recommend("a100-80", spec), spec, "t4")
    assert [(item.level, item.where) for item in errors(issues)] == [("error", "memory")]
    assert check(recommend("a100-80", spec), spec, "a100-80") == []


def test_the_memory_message_uses_day_24s_estimate():
    spec = PRESETS["8b"]
    needed = estimate(spec, rank=64, targets=ALL_LINEAR, precision="nf4", optimizer="paged_adamw_32bit").total_gib
    message = found(check(DEFAULT, spec, needed - 5), "memory")[0].message
    assert f"{needed:.1f} GiB" in message


def test_reserve_decides_the_edge():
    spec = PRESETS["8b"]
    needed = estimate(spec, rank=64, targets=ALL_LINEAR, precision="nf4", optimizer="paged_adamw_32bit").total_gib
    assert found(check(DEFAULT, spec, needed + 0.5), "memory")
    assert not found(check(DEFAULT, spec, needed + 0.5, reserve_gib=0), "memory")


def test_unquantized_8b_does_not_fit_a_t4():
    assert found(check(recommend("t4", quant={"bits": 16}), PRESETS["8b"], "t4"), "memory")


def test_batch_and_length_change_the_memory_verdict():
    spec = PRESETS["8b"]
    assert check(tweak(train={"batch_size": 1}), spec, 24) == []
    assert found(check(tweak(train={"batch_size": 16, "max_length": 4096}), spec, 24), "memory")


def test_no_memory_check_without_a_gpu_or_after_another_error():
    assert check(DEFAULT, PRESETS["70b"]) == []
    assert [item.where for item in check(tweak(lora={"rank": 0}), PRESETS["70b"], 8)] == ["lora.rank"]


def test_an_unknown_gpu_is_a_usage_error():
    with pytest.raises(ValueError, match="unknown GPU"):
        check(DEFAULT, gpu="h200")


# ---------- the summary ----------

def test_summary_without_a_model_shape():
    text = summarize(DEFAULT)
    assert "model:     (not set)" in text
    assert "4-bit nf4 with double quantization, compute in bfloat16" in text
    assert "rank 64, alpha 16 (scale 0.25), dropout 0.1" in text
    assert "1 x 16 accumulation = 16 sequences per step, up to 16,384 tokens" in text
    assert "trained" not in text


def test_summary_names_the_other_storage_formats():
    assert "8-bit int8" in summarize(tweak(quant={"bits": 8}))
    assert "not quantized" in summarize(tweak(quant={"bits": 16}))
    assert "4-bit fp4," in summarize(tweak(quant={"quant_type": "fp4", "double_quant": False}))
    assert "model:     ./base" in summarize(replace(DEFAULT, model="./base"))


def test_summary_with_a_shape_and_a_gpu():
    spec = PRESETS["8b"]
    text = summarize(DEFAULT, spec, "l4")
    assert "trained:   167,772,160 weights, 2.09% of 8,030,261,248" in text
    assert "fits in 24 GiB" in text
    assert "does not fit in 16 GiB" in summarize(recommend("a100-80"), PRESETS["70b"], "t4")
    assert "memory:    about" in summarize(DEFAULT, spec) and "fit" not in summarize(DEFAULT, spec).split("memory:")[1]


# ---------- the command line ----------

def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_parse_changes():
    assert parse_changes(["lora.rank=32", "train.learning_rate=1e-4", "train.optimizer=paged_adamw_8bit",
                          "lora.targets=[\"q_proj\",\"v_proj\"]", "train.packing=true", "model=./base"]) == {
        "lora": {"rank": 32, "targets": ["q_proj", "v_proj"]},
        "train": {"learning_rate": 1e-4, "optimizer": "paged_adamw_8bit", "packing": True}, "model": "./base"}


@pytest.mark.parametrize("item", ["lora.rank", "a.b.c=1", ".rank=1", "lora.=1", "=1"])
def test_parse_changes_refuses_bad_items(item):
    with pytest.raises(ValueError, match="--set expects"):
        parse_changes([item])


def test_parse_changes_refuses_a_name_used_two_ways():
    with pytest.raises(ValueError, match="both as a whole and as a section"):
        parse_changes(["model=x", "model.y=1"])


def test_new_prints_json(capsys):
    code, out, err = run(capsys, "new", "--gpu", "t4", "--shape", "8b", "--set", "lora.rank=16", "--model", "./base")
    config = QLoRAConfig.from_dict(json.loads(out))
    assert code == 0
    assert (config.lora.rank, config.train.precision, config.model) == (16, "fp16", "./base")
    assert "trained:   41,943,040 weights" in err and "fits in 16 GiB" in err


def test_new_writes_a_file(capsys, tmp_path):
    path = tmp_path / "qlora.json"
    code, out, err = run(capsys, "new", "--out", str(path), "--set", "model=./other")
    assert (code, out) == (0, "")
    assert QLoRAConfig.load(path).model == "./other" and f"wrote {path}" in err


def test_new_refuses_to_write_a_config_with_errors(capsys, tmp_path):
    path = tmp_path / "qlora.json"
    code, out, err = run(capsys, "new", "--out", str(path), "--set", "lora.rank=0")
    assert code == 1 and out == "" and not path.exists()
    assert "error: lora.rank" in err


def test_new_reports_a_mistyped_setting(capsys):
    code, out, err = run(capsys, "new", "--set", "lora.rnak=1")
    assert (code, out) == (1, "") and "unknown lora setting" in err


def test_new_stops_when_the_job_does_not_fit(capsys):
    code, out, err = run(capsys, "new", "--shape", "70b", "--gpu", "t4")
    assert (code, out) == (1, "") and "error: memory" in err


def test_new_reads_a_hugging_face_config(capsys, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hidden_size": 1024, "num_hidden_layers": 12, "num_attention_heads": 16,
                                "num_key_value_heads": 4, "intermediate_size": 4096, "vocab_size": 32000}), encoding="utf-8")
    code, out, err = run(capsys, "new", "--hf-config", str(path), "--gpu", "t4")
    assert code == 0 and "trained:" in err


def test_check_accepts_a_good_file_and_shows_warnings(capsys, tmp_path):
    path = tmp_path / "qlora.json"
    DEFAULT.save(path)
    code, out, err = run(capsys, "check", str(path), "--shape", "8b", "--gpu", "t4")
    assert (code, out) == (0, "")
    assert "warning: train.precision" in err and "fits in 16 GiB" in err


def test_check_fails_on_an_error(capsys, tmp_path):
    path = tmp_path / "qlora.json"
    path.write_text(json.dumps({"lora": {"rank": 0}, "train": {"optimizer": "sgd"}}), encoding="utf-8")
    code, out, err = run(capsys, "check", str(path))
    assert code == 1 and "error: lora.rank" in err and "error: train.optimizer" in err and "base:" not in err


@pytest.mark.parametrize("content, message", [("{not json", "failed"), ('{"lora": {"nope": 1}}', "unknown lora setting"),
                                              ("[1]", "JSON object")])
def test_check_fails_on_an_unreadable_file(capsys, tmp_path, content, message):
    path = tmp_path / "qlora.json"
    path.write_text(content, encoding="utf-8")
    code, out, err = run(capsys, "check", str(path))
    assert code == 1 and message in err


def test_check_fails_on_a_missing_file_or_unknown_gpu(capsys, tmp_path):
    assert run(capsys, "check", str(tmp_path / "none.json"))[0] == 1
    path = tmp_path / "qlora.json"
    DEFAULT.save(path)
    code, out, err = run(capsys, "check", str(path), "--gpu", "h200")
    assert code == 1 and "unknown GPU" in err


def test_usage_errors_exit_2(capsys, tmp_path):
    with pytest.raises(SystemExit) as none:
        main([])
    with pytest.raises(SystemExit) as both:
        main(["new", "--shape", "8b", "--hf-config", str(tmp_path / "x.json")])
    assert none.value.code == both.value.code == 2


def test_runs_as_a_module():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    done = subprocess.run([sys.executable, "-m", "genai30.lora.config_cli", "new", "--gpu", "t4"], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0
    assert json.loads(done.stdout)["train"]["precision"] == "fp16"


def test_importing_the_package_does_not_import_the_training_libraries():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    code = ("import sys, genai30.lora; "
            "print(sorted(m for m in ('torch', 'transformers', 'peft', 'trl') if m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]"


def test_build_objects_hands_the_kwargs_to_the_three_classes(monkeypatch):
    """The glue only: stand-in modules record what they are given, so this needs none of the real libraries."""
    for module, name in (("peft", "LoraConfig"), ("trl", "SFTConfig"), ("transformers", "BitsAndBytesConfig")):
        stand_in = types.ModuleType(module)
        setattr(stand_in, name, lambda tag=name, **kwargs: (tag, kwargs))
        monkeypatch.setitem(sys.modules, module, stand_in)
    assert DEFAULT.build_objects() == {"lora": ("LoraConfig", DEFAULT.lora.peft_kwargs()),
                                       "sft": ("SFTConfig", DEFAULT.train.sft_kwargs()),
                                       "quantization": ("BitsAndBytesConfig", DEFAULT.quant.bnb_kwargs())}
    assert "quantization" not in tweak(quant={"bits": 16}).build_objects()


# ---------- the real libraries (the first three skip unless torch, transformers, peft and trl are installed) ----------

def test_the_kwargs_build_a_real_bitsandbytes_config():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.BitsAndBytesConfig(**DEFAULT.quant.bnb_kwargs())
    assert config.load_in_4bit and config.bnb_4bit_quant_type == "nf4" and config.bnb_4bit_use_double_quant


def test_the_kwargs_build_a_real_lora_config():
    pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    config = peft.LoraConfig(**DEFAULT.lora.peft_kwargs())
    assert (config.r, config.lora_alpha, config.lora_dropout) == (64, 16, 0.1)
    assert set(config.target_modules) == set(ALL_LINEAR)


def test_the_kwargs_build_a_real_sft_config(tmp_path):
    pytest.importorskip("torch")
    trl = pytest.importorskip("trl")
    kwargs = {**DEFAULT.train.sft_kwargs(), "output_dir": str(tmp_path), "bf16": False, "fp16": False}  # no GPU needed
    config = trl.SFTConfig(**kwargs)
    assert (config.max_length, config.learning_rate, config.optim.value) == (1024, 2e-4, "paged_adamw_32bit")
    assert config.gradient_accumulation_steps == 16 and config.warmup_steps == 10


def test_build_objects_returns_all_three():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    if not __import__("torch").cuda.is_available():
        pytest.skip("SFTConfig refuses bf16 and fp16 without a GPU")
    assert set(DEFAULT.build_objects()) == {"quantization", "lora", "sft"}
    assert set(tweak(quant={"bits": 16}).build_objects()) == {"lora", "sft"}
