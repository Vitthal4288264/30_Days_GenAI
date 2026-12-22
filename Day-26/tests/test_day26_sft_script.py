import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from genai30.lora import QLoRAConfig, make_plan, read_rows, wandb_env, wandb_login_issue, wandb_run
from genai30.lora import sft, train, wandb_hooks
from genai30.lora.check import Issue

SRC = str(Path(__file__).resolve().parents[1] / "src")
# The tiny tokenizer and model are built in memory or read from a temporary folder: keep the Hugging Face libraries from looking anything up.
for _name in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.setdefault(_name, "1")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No W&B variables, and a home directory with no saved login, so no test depends on the machine it runs on."""
    for key in [key for key in os.environ if key.startswith("WANDB_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)  # wandb_run and the script set WANDB_* variables; do not leak them into the next test


def chat(i, *, weight=None):
    reply = {"role": "assistant", "content": f"{i + i}"} | ({"weight": weight} if weight is not None else {})
    return {"messages": [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": f"What is {i}+{i}?"}, reply]}


def write_data(path, count=24, **options):
    path.write_text("".join(json.dumps(chat(i, **options)) + "\n" for i in range(count)), encoding="utf-8")
    return str(path)


# ---------- the plan ----------

@pytest.mark.parametrize("examples, batch, accum, epochs, per_epoch, total", [
    (24, 1, 16, 1.0, 2, 2),   # 24 batches of 1, 16 per step: one full step and a short one
    (32, 1, 16, 1.0, 2, 2),
    (33, 1, 16, 1.0, 3, 3),
    (10, 2, 2, 1.0, 3, 3),    # 5 batches, 2 per step: 2 full steps and a remainder step
    (7, 1, 3, 2.0, 3, 6),
    (5, 2, 1, 1.5, 3, 5),     # a fraction of an epoch rounds the step count up
    (4, 1, 16, 1.0, 1, 1),    # fewer batches than one step still takes a step
    (1, 4, 4, 3.0, 1, 3),
])
def test_plan_counts_optimizer_steps(examples, batch, accum, epochs, per_epoch, total):
    config = QLoRAConfig().updated({"train": {"batch_size": batch, "grad_accum": accum, "epochs": epochs}})
    plan = make_plan(config, examples)
    assert (plan.steps_per_epoch, plan.total_steps) == (per_epoch, total)


def test_max_steps_wins_over_epochs():
    plan = make_plan(QLoRAConfig().updated({"train": {"max_steps": 7, "epochs": 3.0}}), 1000)
    assert plan.total_steps == 7


def test_plan_tokens_per_step_is_the_most_a_step_can_hold():
    config = QLoRAConfig().updated({"train": {"batch_size": 2, "grad_accum": 8, "max_length": 512}})
    assert make_plan(config, 100).tokens_per_step == 16 * 512


def test_plan_prints_one_line():
    line = make_plan(QLoRAConfig(), 24).format()
    assert "24 examples" in line and "2 steps per epoch" in line and "2 steps in all" in line and "\n" not in line


# ---------- reading the data ----------

def test_rows_keep_only_role_and_content(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "hi", "name": "bo"},
                                             {"role": "assistant", "content": "yo", "weight": 1}]}) + "\n", encoding="utf-8")
    rows, report, zero = read_rows(path)
    assert rows == [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}]
    assert report.ok and zero == 0


def test_zero_weight_messages_are_counted(tmp_path):
    rows, report, zero = read_rows(write_data(tmp_path / "d.jsonl", count=5, weight=0))
    assert (len(rows), zero, report.ok) == (5, 5, True)
    assert all("weight" not in message for row in rows for message in row["messages"])


def test_a_file_with_errors_gives_no_rows(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(chat(1)) + "\nnot json\n", encoding="utf-8")
    rows, report, zero = read_rows(path)
    assert rows == [] and not report.ok and zero == 0


def test_blank_lines_and_a_byte_order_mark_are_fine(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text("\ufeff" + json.dumps(chat(1)) + "\n\n" + json.dumps(chat(2)) + "\n\n", encoding="utf-8")
    assert len(read_rows(path)[0]) == 2


def test_an_empty_file_is_an_error(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text("", encoding="utf-8")
    rows, report, _ = read_rows(path)
    assert rows == [] and not report.ok


# ---------- Weights & Biases settings ----------

def test_wandb_env_defaults():
    assert wandb_env("proj") == {"WANDB_PROJECT": "proj", "WANDB_MODE": "online", "WANDB_LOG_MODEL": "false", "WANDB_WATCH": "false"}


def test_wandb_env_with_entity_mode_and_model_logging():
    env = wandb_env("proj", entity="team", mode="offline", log_model="end")
    assert (env["WANDB_ENTITY"], env["WANDB_MODE"], env["WANDB_LOG_MODEL"]) == ("team", "offline", "end")


@pytest.mark.parametrize("options", [{"project": " "}, {"project": ""}, {"project": "p", "mode": "on"},
                                     {"project": "p", "log_model": "true"}])
def test_wandb_env_refuses_bad_settings(options):
    project = options.pop("project")
    with pytest.raises(ValueError):
        wandb_env(project, **options)


def test_online_without_a_key_is_an_issue():
    issue = wandb_login_issue(wandb_env("p"), has_key=False)
    assert issue.level == "error" and "WANDB_API_KEY" in issue.message and "offline" in issue.message


@pytest.mark.parametrize("mode, has_key", [("online", True), ("offline", False), ("disabled", False)])
def test_no_issue_when_a_key_is_not_needed_or_is_there(mode, has_key):
    assert wandb_login_issue(wandb_env("p", mode=mode), has_key) is None


def test_secret_reads_the_environment(monkeypatch):
    monkeypatch.setenv("SOME_SECRET", "abc")
    assert wandb_hooks.secret("SOME_SECRET") == "abc"
    assert wandb_hooks.secret("NO_SUCH_SECRET_ANYWHERE") is None


def test_secret_falls_back_to_a_colab_secret(monkeypatch):
    google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
    colab.userdata = types.SimpleNamespace(get=lambda name: f"colab-{name}")
    google.colab = colab
    for name, module in (("google", google), ("google.colab", colab)):
        monkeypatch.setitem(sys.modules, name, module)
    assert wandb_hooks.secret("WANDB_API_KEY") == "colab-WANDB_API_KEY"
    monkeypatch.setenv("WANDB_API_KEY", "from-env")
    assert wandb_hooks.secret("WANDB_API_KEY") == "from-env"  # the environment wins


def test_a_colab_secret_that_is_not_granted_counts_as_not_found(monkeypatch):
    def refuse(name):
        raise PermissionError("notebook has no access")

    google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
    colab.userdata = types.SimpleNamespace(get=refuse)
    google.colab = colab
    for name, module in (("google", google), ("google.colab", colab)):
        monkeypatch.setitem(sys.modules, name, module)
    assert wandb_hooks.secret("WANDB_API_KEY") is None


def test_saved_login_reads_netrc(tmp_path):
    assert not wandb_hooks.saved_login()
    (tmp_path / ".netrc").write_text("machine example.com login a password b\n", encoding="utf-8")
    assert not wandb_hooks.saved_login()
    (tmp_path / ".netrc").write_text("machine api.wandb.ai\n  login user\n  password key\n", encoding="utf-8")
    assert wandb_hooks.saved_login()


class FakeWandb(types.ModuleType):
    """Records what wandb is asked to do. ``summary`` is a plain dict, which has the ``update`` the real one has."""

    def __init__(self):
        super().__init__("wandb")
        self.inits, self.finishes, self.summary = [], [], {}

    def init(self, **kwargs):
        self.inits.append(kwargs)
        return types.SimpleNamespace(summary=self.summary)

    def finish(self, exit_code=0):
        self.finishes.append(exit_code)


@pytest.fixture
def fake_wandb(monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return fake


def test_the_run_is_opened_with_the_whole_config(fake_wandb):
    config = QLoRAConfig(model="m").updated({"lora": {"rank": 8}})
    with wandb_run(config, wandb_env("proj", entity="me", mode="offline"), "run-1") as run:
        assert run.summary is fake_wandb.summary
        assert os.environ["WANDB_PROJECT"] == "proj" and os.environ["WANDB_ENTITY"] == "me"
    init = fake_wandb.inits[0]
    assert (init["project"], init["name"], init["mode"]) == ("proj", "run-1", "offline")
    assert init["config"] == config.to_dict() and init["config"]["lora"]["rank"] == 8
    assert fake_wandb.finishes == [0]


def test_the_run_is_marked_failed_when_the_block_raises(fake_wandb):
    with pytest.raises(RuntimeError, match="boom"):
        with wandb_run(QLoRAConfig(), wandb_env("p"), None):
            raise RuntimeError("boom")
    assert fake_wandb.finishes == [1]


def test_no_env_means_no_wandb_at_all(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # importing it would raise
    with wandb_run(QLoRAConfig(), None, "name") as run:
        assert run is None
    assert not any(key.startswith("WANDB_") for key in os.environ)


# ---------- checking the machine ----------

def hide(monkeypatch, *names):
    """Pretend every library is installed except ``names``, whatever this machine really has."""
    monkeypatch.setattr(sft.importlib.util, "find_spec", lambda name, *a: None if name in names else object())


def test_preflight_names_the_missing_libraries(monkeypatch):
    hide(monkeypatch, "peft", "trl")
    monkeypatch.setattr(sft, "detect_gpu", lambda: "t4")
    config = QLoRAConfig().updated({"quant": {"bits": 16}, "train": {"optimizer": "adamw_torch"}})
    [issue] = sft.preflight(config)
    assert issue == Issue("error", "libraries", "not installed: peft, trl; pip install peft trl")


@pytest.mark.parametrize("bits, optimizer, needs", [(4, "adamw_torch", True), (8, "adamw_torch", True), (16, "paged_adamw_32bit", True),
                                                    (16, "paged_adamw_8bit", True), (16, "adamw_bnb_8bit", True),
                                                    (16, "adamw_torch", False)])
def test_bitsandbytes_is_needed_for_quantized_loading_and_for_its_optimizers(monkeypatch, bits, optimizer, needs):
    hide(monkeypatch, "bitsandbytes")
    monkeypatch.setattr(sft, "detect_gpu", lambda: "t4")
    config = QLoRAConfig().updated({"quant": {"bits": bits}, "train": {"optimizer": optimizer}})
    assert any("bitsandbytes" in issue.message for issue in sft.preflight(config)) is needs


def test_wandb_is_needed_only_when_asked_for(monkeypatch):
    hide(monkeypatch, "wandb")
    monkeypatch.setattr(sft, "detect_gpu", lambda: "t4")
    config = QLoRAConfig().updated({"quant": {"bits": 16}, "train": {"optimizer": "adamw_torch"}})
    assert sft.preflight(config) == []
    assert [issue.message for issue in sft.preflight(config, wandb=True)] == ["not installed: wandb; pip install wandb"]


def test_quantized_loading_needs_a_gpu_and_plain_lora_does_not(monkeypatch):
    monkeypatch.setattr(sft, "detect_gpu", lambda: None)
    hide(monkeypatch)
    four_bit = sft.preflight(QLoRAConfig(), level="warning")
    assert [(issue.level, issue.where) for issue in four_bit if issue.where == "gpu"] == [("warning", "gpu")]
    plain = QLoRAConfig().updated({"quant": {"bits": 16}})
    assert not [issue for issue in sft.preflight(plain) if issue.where == "gpu"]


def fake_torch(monkeypatch, *, cuda, name="", total=0):
    cuda_module = types.SimpleNamespace(is_available=lambda: cuda, get_device_properties=lambda i: types.SimpleNamespace(name=name, total_memory=total))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda_module))


def test_detect_gpu_without_cuda(monkeypatch):
    fake_torch(monkeypatch, cuda=False)
    assert sft.detect_gpu() is None


def test_detect_gpu_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # a None entry makes the import raise ImportError
    assert sft.detect_gpu() is None


def test_detect_gpu_names_a_t4_and_measures_the_rest(monkeypatch):
    fake_torch(monkeypatch, cuda=True, name="Tesla T4", total=15 * 2**30)
    assert sft.detect_gpu() == "t4"
    fake_torch(monkeypatch, cuda=True, name="NVIDIA A100-SXM4-40GB", total=int(39.6 * 2**30))
    assert sft.detect_gpu() == 39.6


# ---------- the command line ----------

@pytest.fixture
def cli(monkeypatch, capsys, tmp_path):
    """Run ``train.main`` with the machine checks stubbed out. Returns ``(exit code, stdout, stderr)``."""
    monkeypatch.setattr(train, "preflight", lambda *a, **k: [])
    monkeypatch.setattr(train, "detect_gpu", lambda: None)
    data = write_data(tmp_path / "train.jsonl")

    def run(*argv, data_path=data):
        code = train.main(["--data", data_path, *argv])
        out, err = capsys.readouterr()
        return code, out, err

    return run


def test_dry_run_prints_the_plan_and_loads_nothing(cli, monkeypatch):
    monkeypatch.setattr(train, "run_sft", lambda *a, **k: pytest.fail("a dry run must not train"))
    code, out, err = cli("--model", "org/instruct", "--dry-run", "--gpu", "t4", "--shape", "8b")
    assert code == 0
    assert "model:     org/instruct" in out and "compute in float16" in out  # the T4 gets fp16
    assert "plan:      24 examples, 2 steps per epoch, 2 steps in all" in out
    assert "memory:    about 9.2 GiB, fits in 16 GiB" in out
    assert out.strip().endswith("dry run: nothing was loaded and no GPU was used")
    assert re.search(r"data:      24 examples, about [\d,]+ tokens \(estimate\); the loss covers every token", out)
    assert "trained on" not in out + err  # Day 23's line counts only assistant tokens, which is not what TRL's loss does


def test_a_model_is_required(cli):
    code, out, err = cli("--dry-run")
    assert code == 1 and "error: model: needs a model id or path" in err and "plan:" not in out


def test_the_config_file_can_carry_the_model(cli, tmp_path):
    QLoRAConfig(model="org/from-file").save(tmp_path / "c.json")
    code, out, _ = cli("--config", str(tmp_path / "c.json"), "--dry-run")
    assert code == 0 and "org/from-file" in out


def test_set_and_max_steps_change_the_plan(cli):
    code, out, _ = cli("--model", "m", "--dry-run", "--set", "lora.rank=8", "--set", "train.batch_size=2", "--max-steps", "5")
    assert code == 0 and "rank 8" in out and "5 steps in all" in out and "2 x 16 accumulation" in out


def test_config_errors_stop_the_run(cli):
    code, out, err = cli("--model", "m", "--dry-run", "--set", "lora.rank=0")
    assert code == 1 and "error: lora.rank" in err and "plan:" not in out


def test_a_job_that_does_not_fit_the_gpu_stops_the_run(cli):
    code, _, err = cli("--model", "m", "--dry-run", "--gpu", "t4", "--shape", "70b")
    assert code == 1 and "error: memory" in err


def test_data_errors_stop_the_run(cli, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(chat(1)) + "\nnot json\n", encoding="utf-8")
    code, out, err = cli("--model", "m", "--dry-run", data_path=str(bad))
    assert code == 1 and "error: data line 2: not JSON" in err and "plan:" not in out


def test_only_the_first_data_problems_are_listed(cli, tmp_path):
    bad = tmp_path / "many.jsonl"
    bad.write_text("not json\n" * 25, encoding="utf-8")
    code, _, err = cli("--model", "m", "--dry-run", data_path=str(bad))
    listed = [line for line in err.splitlines() if line.startswith("error: data")]  # 9 bad lines, then the "0 usable" summary
    assert code == 1 and len(listed) == 10 and "... and 16 more" in err


def test_a_missing_data_file_is_a_failure_not_a_traceback(cli, tmp_path):
    code, _, err = cli("--model", "m", "--dry-run", data_path=str(tmp_path / "nope.jsonl"))
    assert code == 1 and err.startswith("failed:")


def test_zero_weight_and_packing_are_warned_about(cli, tmp_path):
    path = write_data(tmp_path / "w.jsonl", count=5, weight=0)
    code, _, err = cli("--model", "m", "--dry-run", "--set", "train.packing=true", data_path=path)
    assert code == 0
    assert "warning: data: 5 message(s) have weight 0, which is not supported" in err and "warning: train.packing" in err


def test_wandb_flags_turn_on_wandb_in_the_config_and_the_plan(cli):
    code, out, _ = cli("--model", "m", "--dry-run", "--wandb-project", "my-sft", "--wandb-mode", "offline")
    assert code == 0 and "wandb:     offline, project my-sft, log_model=false" in out


def test_a_dry_run_only_warns_about_a_missing_wandb_key(cli):
    code, _, err = cli("--model", "m", "--dry-run", "--wandb-project", "p")
    assert code == 0 and "warning: wandb: no WANDB_API_KEY" in err


def test_a_real_run_stops_before_loading_anything_when_the_key_is_missing(cli, monkeypatch):
    monkeypatch.setattr(train, "run_sft", lambda *a, **k: pytest.fail("must stop before training"))
    code, _, err = cli("--model", "m", "--wandb-project", "p")
    assert code == 1 and "error: wandb: no WANDB_API_KEY" in err


def test_preflight_problems_are_warnings_in_a_dry_run_and_errors_in_a_real_run(cli, monkeypatch):
    monkeypatch.setattr(train, "preflight", lambda config, wandb=False, level="error": [Issue(level, "libraries", "x missing")])
    monkeypatch.setattr(train, "run_sft", lambda *a, **k: pytest.fail("must stop before training"))
    assert cli("--model", "m", "--dry-run")[0] == 0
    code, _, err = cli("--model", "m")
    assert code == 1 and "error: libraries: x missing" in err


def test_a_real_run_trains_and_prints_one_json_line(cli, monkeypatch):
    calls = []

    def fake_run(config, rows, **options):
        calls.append((config, rows, options))
        return {"steps": 2, "loss": 1.5, "adapter": "outputs/qlora/adapter", "peak_gib": None}

    monkeypatch.setattr(train, "run_sft", fake_run)
    code, out, _ = cli("--model", "org/m", "--max-steps", "2")
    assert code == 0
    assert json.loads(out.strip().splitlines()[-1]) == {"steps": 2, "loss": 1.5, "adapter": "outputs/qlora/adapter", "peak_gib": None}
    config, rows, options = calls[0]
    assert (config.model, config.train.max_steps, len(rows), options) == ("org/m", 2, 24, {"run_name": None})
    assert config.train.report_to == "none"


def test_a_failure_while_training_is_reported_plainly(cli, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(train, "run_sft", fail)
    code, out, err = cli("--model", "m")
    assert code == 1 and "failed: RuntimeError: CUDA out of memory" in err and not out.strip().endswith("}")


def test_a_real_run_with_wandb_opens_the_run_and_records_the_result(cli, monkeypatch, fake_wandb):
    seen = {}

    def fake_run(config, rows, **options):
        seen.update(report_to=config.train.report_to, options=options, key=os.environ.get("WANDB_API_KEY"))
        return {"steps": 2, "loss": 1.25, "adapter": "a", "peak_gib": 7.5}

    monkeypatch.setattr(train, "run_sft", fake_run)
    monkeypatch.setattr(train, "secret", lambda name: "colab-key")  # a Colab secret, not an environment variable
    code, _, _ = cli("--model", "m", "--wandb-project", "proj", "--wandb-run", "try-1", "--wandb-mode", "offline")
    assert code == 0
    assert seen == {"report_to": "wandb", "options": {"run_name": "try-1"}, "key": "colab-key"}
    init = fake_wandb.inits[0]
    assert (init["project"], init["name"], init["mode"]) == ("proj", "try-1", "offline")
    assert fake_wandb.summary == {"loss": 1.25, "peak_gib": 7.5} and fake_wandb.finishes == [0]


def test_the_wandb_run_is_closed_as_failed_when_training_fails(cli, monkeypatch, fake_wandb):
    def fail(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(train, "run_sft", fail)
    code, _, err = cli("--model", "m", "--wandb-project", "p", "--wandb-mode", "disabled")
    assert code == 1 and "failed: RuntimeError: boom" in err and fake_wandb.finishes == [1]


def test_runs_as_a_module(tmp_path):
    env = {**os.environ, "PYTHONPATH": SRC}
    done = subprocess.run([sys.executable, "-m", "genai30.lora.train", "--data", write_data(tmp_path / "t.jsonl"), "--model", "org/m",
                           "--dry-run", "--gpu", "t4", "--shape", "8b"], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "dry run: nothing was loaded" in done.stdout


def test_importing_the_package_does_not_import_the_training_libraries():
    code = ("import sys, genai30.lora, genai30.lora.train; "
            "print(sorted(m for m in ('torch', 'transformers', 'peft', 'trl', 'datasets', 'wandb', 'bitsandbytes') if m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SRC}, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


# ---------- loading the model: only the glue, with a stand-in for transformers ----------

def stand_in_transformers(monkeypatch):
    seen = {}
    module = types.ModuleType("transformers")
    module.BitsAndBytesConfig = lambda **kwargs: ("BitsAndBytesConfig", kwargs)
    module.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda name, **kwargs: seen.update(name=name, **kwargs) or "model")
    monkeypatch.setitem(sys.modules, "transformers", module)
    return seen


def test_load_model_passes_the_quantization_and_dtype(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = stand_in_transformers(monkeypatch)
    config = QLoRAConfig(model="org/m").updated({"quant": {"compute_dtype": "float16"}})
    assert sft.load_model(config) == "model"
    assert seen["name"] == "org/m" and seen["dtype"] is torch.float16
    assert seen["quantization_config"] == ("BitsAndBytesConfig", config.quant.bnb_kwargs())


def test_load_model_without_quantization_passes_none(monkeypatch):
    pytest.importorskip("torch")
    seen = stand_in_transformers(monkeypatch)
    sft.load_model(QLoRAConfig(model="m").updated({"quant": {"bits": 16}}))
    assert "quantization_config" not in seen


def test_load_model_puts_everything_on_the_gpu_when_there_is_one(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = stand_in_transformers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    sft.load_model(QLoRAConfig(model="m"))
    assert seen["device_map"] == {"": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen.clear()
    sft.load_model(QLoRAConfig(model="m"))
    assert "device_map" not in seen


# ---------- the real libraries, on a tiny model on the CPU (skipped when they are not installed) ----------

TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")


@pytest.fixture(scope="module")
def tiny():
    """A tokenizer trained on one sentence and a random 2-layer Llama of 37k weights. Nothing is downloaded."""
    for name in ("torch", "transformers", "peft", "trl", "datasets", "tokenizers"):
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
                                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id))

    return tokenizer, model


def rows_of(count):
    return [{"messages": [{"role": "user", "content": f"what is {i}"}, {"role": "assistant", "content": f"answer {i}"}]} for i in range(count)]


def cpu_config(tmp_path, **train):
    """Unquantized LoRA on the CPU: no bitsandbytes, so the plain AdamW. bf16 and fp16 are switched off by cpu_run."""
    base = {"output_dir": str(tmp_path / "out"), "batch_size": 2, "grad_accum": 2, "max_length": 64, "logging_steps": 1,
            "save_steps": 1000, "gradient_checkpointing": False, "optimizer": "adamw_torch"}
    return QLoRAConfig().updated({"quant": {"bits": 16, "compute_dtype": "float32"}, "lora": {"rank": 4, "alpha": 8},
                                  "train": {**base, **train}})


def cpu_run(tiny, config, rows, **options):
    tokenizer, model = tiny
    return sft.run_sft(config, rows, model=model(), tokenizer=tokenizer, overrides={"bf16": False, "fp16": False, "use_cpu": True}, **options)


def test_a_short_run_trains_and_saves_the_adapter(tiny, tmp_path):
    config, rows = cpu_config(tmp_path), rows_of(10)
    result = cpu_run(tiny, config, rows)
    assert result["steps"] == 3 == make_plan(config, len(rows)).total_steps
    assert 0 < result["loss"] < 20 and result["peak_gib"] is None
    adapter = Path(result["adapter"])
    assert adapter == tmp_path / "out" / "adapter"
    saved = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    assert (saved["r"], saved["lora_alpha"], saved["peft_type"]) == (4, 8, "LORA")
    assert set(saved["target_modules"]) == set(config.lora.targets)
    assert (adapter / "adapter_model.safetensors").stat().st_size > 0


@pytest.mark.parametrize("examples, batch, accum, epochs", [(10, 2, 2, 1.0), (7, 1, 3, 2.0), (5, 2, 1, 1.5), (4, 1, 16, 1.0)])
def test_the_plan_matches_the_steps_the_trainer_takes(tiny, tmp_path, examples, batch, accum, epochs):
    config = cpu_config(tmp_path, batch_size=batch, grad_accum=accum, epochs=epochs)
    assert cpu_run(tiny, config, rows_of(examples))["steps"] == make_plan(config, examples).total_steps


def test_max_steps_stops_the_run_early(tiny, tmp_path):
    config = cpu_config(tmp_path, max_steps=2)
    assert cpu_run(tiny, config, rows_of(10))["steps"] == make_plan(config, 10).total_steps == 2


def test_training_changes_only_the_adapter(tiny, tmp_path):
    tokenizer, model = tiny
    base = model()
    before = {name: param.detach().clone() for name, param in base.named_parameters()}
    sft.run_sft(cpu_config(tmp_path), rows_of(10), model=base, tokenizer=tokenizer, overrides={"bf16": False, "fp16": False, "use_cpu": True})
    after = dict(base.named_parameters())
    for name, weight in before.items():  # peft renames a wrapped layer's weight to ...base_layer.weight
        assert after.get(name, after.get(name.replace(".weight", ".base_layer.weight"))).equal(weight), name
    trained = {name for name, param in after.items() if param.requires_grad}
    assert trained and all("lora_" in name for name in trained)
    assert any(after[name].abs().sum() > 0 for name in trained if "lora_B" in name)  # B starts at zero, so training moved it


def test_a_bad_setting_fails_before_the_model_is_loaded(tiny, tmp_path, monkeypatch):
    import torch

    if torch.cuda.is_available():
        pytest.skip("bf16 is allowed when there is a GPU")
    monkeypatch.setattr(sft, "load_model", lambda config: pytest.fail("the model was loaded before the settings were checked"))
    with pytest.raises(ValueError):
        sft.run_sft(cpu_config(tmp_path, precision="bf16"), rows_of(4), tokenizer=tiny[0])  # SFTConfig refuses bf16 on a CPU


def test_a_tokenizer_without_a_chat_template_is_refused(tiny, tmp_path):
    tokenizer = tiny[0]
    tokenizer.save_pretrained(tmp_path / "with")
    assert sft.load_tokenizer(QLoRAConfig(model=str(tmp_path / "with"))).chat_template
    template, tokenizer.chat_template = tokenizer.chat_template, None
    try:
        tokenizer.save_pretrained(tmp_path / "without")
    finally:
        tokenizer.chat_template = template
    with pytest.raises(ValueError, match="no chat template"):
        sft.load_tokenizer(QLoRAConfig(model=str(tmp_path / "without")))


def test_load_model_reads_a_saved_model(tiny, tmp_path):
    import torch

    tiny[1]().save_pretrained(tmp_path / "m")
    model = sft.load_model(QLoRAConfig(model=str(tmp_path / "m")).updated({"quant": {"bits": 16, "compute_dtype": "float32"}}))
    assert next(model.parameters()).dtype is torch.float32


def test_the_wandb_hook_joins_the_trainers_own_logging(tiny, tmp_path, monkeypatch):
    """Real wandb in offline mode: no key and no network. The run is opened with the QLoRA config, and the Trainer adds its own."""
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    config = cpu_config(tmp_path, report_to="wandb")
    with wandb_run(config, wandb_env("sft-test", mode="offline"), "try-1") as run:
        assert run.config["lora"]["rank"] == 4 and run.project == "sft-test"
        result = cpu_run(tiny, config, rows_of(10), run_name="try-1")
        run.summary.update({"loss": result["loss"]})
        assert {"quant", "lora", "train", "peft_config"} <= set(run.config.keys())  # the trainer's keys and ours, in one run
        assert run.config["quant"]["bits"] == 16 and run.config["lora"]["rank"] == 4
        assert run.name == "try-1"
    assert any(path.name.startswith("offline-run-") for path in (tmp_path / "wandb").iterdir())


def test_disabled_mode_needs_no_key_and_still_accepts_the_summary(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    with wandb_run(QLoRAConfig(), wandb_env("p", mode="disabled"), "x") as run:
        run.summary.update({"loss": 1.0})
