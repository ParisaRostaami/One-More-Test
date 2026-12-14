"""The NumPy copy of the PPO actor must act exactly like Stable-Baselines3,
and the JavaScript agent in the web demo must act exactly like Python."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from onemoretest import config
from onemoretest.data import load_wdbc
from onemoretest.ppo_agent import numpy_policy_from_model
from onemoretest.utils import fold_env, iter_folds


def test_numpy_policy_matches_sb3_predict():
    sb3 = pytest.importorskip("sb3_contrib")
    from stable_baselines3.common.vec_env import DummyVecEnv

    fold = next(iter_folds(load_wdbc(), seeds=(0,)))
    vec = DummyVecEnv([lambda: fold_env(fold, "fit", 0.1, 1.0, seed=0)])
    model = sb3.MaskablePPO("MlpPolicy", vec, n_steps=256, batch_size=64, seed=0, device="cpu",
                            policy_kwargs=dict(net_arch=[64, 64]))
    model.learn(1024)
    pol = numpy_policy_from_model(model)
    env = fold_env(fold, "test", 0.1, 1.0)
    rng = np.random.default_rng(0)
    for i in range(30):
        obs, _ = env.reset(options={"patient": i})
        for _ in range(3):                      # also check states after a few tests
            mask = env.action_masks()
            a_sb3, _ = model.predict(obs, action_masks=mask, deterministic=True)
            assert pol(obs, mask) == int(a_sb3)
            legal_tests = np.flatnonzero(mask[: env.K])
            if len(legal_tests) == 0:
                break
            obs, *_ = env.step(int(rng.choice(legal_tests)))


def test_browser_agent_matches_python():
    page = config.DEMO_DIR / "index.html"
    node = shutil.which("node")
    if node is None or not page.exists() or "window.DEMO = " not in page.read_text(encoding="utf-8"):
        pytest.skip("needs node and the built demo (run experiments.export_demo)")
    html = page.read_text(encoding="utf-8")
    data = html.split("window.DEMO = ", 1)[1].split(";\n</script>", 1)[0]
    script = html.split('<script>\n"use strict";')[1].split("// ------------------------------------------------------------------ state")[0]
    js = f"""
    global.window = {{ DEMO: {data} }};
    {script}
    let bad = 0, badProb = 0;
    D.patients.forEach(p => {{
      const e = agentEpisode(p);
      if (JSON.stringify(e.path) !== JSON.stringify(p.agent_path) || e.pred !== p.agent_pred) bad++;
      // the most probable action of the softmax view must be the action the agent takes
      const ordered = new Array(K).fill(false), pr = agentProbs(p, ordered);
      if (pr.indexOf(Math.max(...pr)) !== agentAction(p, ordered)) badProb++;
    }});
    console.log(JSON.stringify({{n: D.patients.length, bad, badProb}}));
    """
    out = subprocess.run([node, "-"], input=js, capture_output=True, text=True, check=True).stdout   # stdin: the script is large
    res = json.loads(out.strip().splitlines()[-1])
    assert res["bad"] == 0 and res["badProb"] == 0, res
