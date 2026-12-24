import os
import shutil
import tempfile
import pytest
from utils import *

# A context checkpoint that the context rejects must count as a miss: the
# prompt is processed again and the server stays up.

PROMPT = " ".join(f"word{i}" for i in range(200))
TAIL_A = " one two three"
TAIL_B = " one four five"


def make_server(ctk: str, env: dict, save_dir: str) -> ServerProcess:
    for key, val in env.items():
        os.environ[key] = val
    server = ServerPreset.tinygemma3()
    server.slot_save_path = save_dir
    server.n_ctx = 4096
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    server.ctk = ctk
    server.ctv = "turbo3"
    return server


def completion(server: ServerProcess, prompt: str, id_slot: int):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body


def slot_action(server: ServerProcess, id_slot: int, action: str, filename: str | None = None):
    data = {"filename": filename} if filename else {}
    res = server.make_request("POST", f"/slots/{id_slot}?action={action}", data=data)
    assert res.status_code == 200
    return res.body


def save_prompt(server: ServerProcess, save_dir: str, filename: str) -> int:
    # an erase first: an InnerQ scale comes into use only in an empty cache
    completion(server, "warm up", 0)
    slot_action(server, 0, "erase")
    n_prompt = completion(server, PROMPT + TAIL_A, 0)["timings"]["prompt_n"]
    slot_action(server, 0, "save", filename)
    assert os.path.exists(os.path.join(save_dir, filename + ".ckpt"))
    return n_prompt


# what differs between the server that wrote the checkpoints and the one that reads them
CASES = {
    # runs with any backend
    "ktype": {
        "ctk_other": "turbo3",
        "env_other": {},
    },
    # the scale is calibrated by the CUDA/HIP kernels only: needs such a build,
    # N_GPU_LAYERS and TURBO_INNERQ (on HIP also GGML_CUDA_DISABLE_GRAPHS=1)
    "innerq": {
        "ctk_other": "turbo4",
        "env_other": {"TURBO_INNERQ_STRENGTH": "0.3"},
    },
}


@pytest.mark.parametrize("case", ["ktype", "innerq"])
def test_ctx_checkpoint_rejected(case: str):
    if case == "innerq" and int(os.environ.get("TURBO_INNERQ", "0")) <= 0:
        pytest.skip("needs a CUDA/HIP build and TURBO_INNERQ")

    # a fresh directory: no slot file or sidecar of an earlier run
    save_dir = os.path.join(tempfile.mkdtemp(prefix="ctx_checkpoints_"), "")

    env_orig = {key: os.environ.get(key) for key in CASES[case]["env_other"]}
    try:
        # checkpoints the second server cannot load
        server = make_server(CASES[case]["ctk_other"], CASES[case]["env_other"], save_dir)
        server.start()
        save_prompt(server, save_dir, "ckpt_other.bin")
        server.stop()
    finally:
        for key, val in env_orig.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    server = make_server("turbo4", {}, save_dir)
    server.start()
    n_prompt = save_prompt(server, save_dir, "ckpt_same.bin")

    # the state of this server next to the checkpoints of the other one
    shutil.copyfile(os.path.join(save_dir, "ckpt_same.bin"), os.path.join(save_dir, "ckpt_mixed.bin"))
    shutil.copyfile(os.path.join(save_dir, "ckpt_other.bin.ckpt"), os.path.join(save_dir, "ckpt_mixed.bin.ckpt"))

    # cells in another slot: an empty cache would take over a saved scale
    completion(server, "another slot", 1)

    # control: its own checkpoints are restored
    slot_action(server, 0, "erase")
    slot_action(server, 0, "restore", "ckpt_same.bin")
    ref = completion(server, PROMPT + TAIL_B, 0)
    assert ref["timings"]["cache_n"] > 0
    assert ref["timings"]["prompt_n"] < 16

    # the other checkpoints are rejected and the prompt is processed again
    slot_action(server, 0, "erase")
    slot_action(server, 0, "restore", "ckpt_mixed.bin")
    res = completion(server, PROMPT + TAIL_B, 0)
    assert res["timings"]["cache_n"] == 0
    assert res["timings"]["prompt_n"] == n_prompt
    assert res["content"] == ref["content"]

    # and the slot goes on from there
    res = completion(server, PROMPT + TAIL_B + " six", 0)
    assert res["timings"]["cache_n"] > 0
    assert res["timings"]["prompt_n"] < 16

    server.stop()
    shutil.rmtree(save_dir, ignore_errors=True)
