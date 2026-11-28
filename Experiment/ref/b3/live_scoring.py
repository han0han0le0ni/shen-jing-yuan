"""B3 双条件 B：100 轮实时 AI 评分接入（DeepSeek chat completions）。

正式 B3 的输入是随机稀疏模式，LLM 无法判读；本脚本用一个 10 类中文意图子任务
（100 条话语、每类 10 条）承载"系统输出"，其余底物复用 spiking_dialogue：
G4（除性增益归一 + 每单元 θ + T=40）+ 全率码 + 误差门控写入 + 6 轮睡眠重放 + idf 读出。

条件 B：对 100 条逐条调用 deepseek-chat 给「话语 vs 预测意图」打 0–100 一致性分，
记录每次尝试的延迟、失败类型与分数；AI 不接收 ground-truth。

    python ref/b3/live_scoring.py --rounds 100
    python ref/b3/live_scoring.py --check-only      # 仅验证神经管线，不调用 API

密钥：环境变量 DEEPSEEK_API_KEY，或 ~/.deepseek_api_key 首行；不写入任何记录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import torch as th

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import spiking_dialogue as sd  # noqa: E402
from common.runlog import RunLog, norm_path  # noqa: E402
from common.seed_bundle import SeedBundle  # noqa: E402

INTENTS: list[tuple[str, str]] = [
    ("问候", "打招呼、寒暄"),
    ("天气", "查询天气"),
    ("订餐", "订餐或点外卖"),
    ("取消订单", "取消已下的订单"),
    ("余额", "查询账户余额"),
    ("转账", "转账或汇款"),
    ("投诉", "投诉或表达不满"),
    ("快递", "查询快递物流"),
    ("挂号", "预约挂号或看病"),
    ("道别", "告别或结束对话"),
]

UTTERANCES: list[tuple[str, int]] = [
    ("你好，早上好", 0), ("嗨，在吗", 0), ("您好呀", 0), ("早上好，新的一天", 0),
    ("哈喽，最近怎么样", 0), ("你好，很高兴见到你", 0), ("晚上好", 0), ("嗨，打扰一下", 0),
    ("您好，请问在吗", 0), ("你好呀朋友", 0),
    ("今天天气怎么样", 1), ("明天会下雨吗", 1), ("查一下北京天气", 1), ("外面冷不冷", 1),
    ("周末天气如何", 1), ("这几天气温多少", 1), ("会出太阳吗", 1), ("帮我看看天气预报", 1),
    ("上海今天多少度", 1), ("后天有雨吗", 1),
    ("我想订一份午饭", 2), ("帮我点个外卖", 2), ("来一份牛肉面", 2), ("中午想订餐", 2),
    ("给我点杯咖啡", 2), ("订两份盖饭", 2), ("我想吃火锅，能订吗", 2), ("帮我下单一份沙拉", 2),
    ("晚上订个披萨", 2), ("来一份炒饭加蛋", 2),
    ("我要取消订单", 3), ("把刚才那单退了", 3), ("取消我的外卖", 3), ("这单不要了，取消", 3),
    ("帮我退掉订单", 3), ("我不想买了，取消吧", 3), ("撤销刚才的订单", 3), ("订单能取消吗", 3),
    ("把预订取消掉", 3), ("我不需要了，退单", 3),
    ("我的余额还有多少", 4), ("查一下账户余额", 4), ("卡里还有多少钱", 4), ("看看我的钱还剩多少", 4),
    ("查询余额", 4), ("我账户里有多少", 4), ("钱包余额是多少", 4), ("帮我看下余额", 4),
    ("我还有多少可用额度", 4), ("账户余额查询", 4),
    ("我要转账", 5), ("给他汇两百块", 5), ("帮我转五百过去", 5), ("转账给张三", 5),
    ("我想汇款", 5), ("把钱转到另一个账户", 5), ("转一百块给我朋友", 5), ("发起一笔转账", 5),
    ("帮我转点钱过去", 5), ("汇款到银行卡", 5),
    ("我要投诉", 6), ("服务太差了", 6), ("我要投诉你们的客服", 6), ("这体验太糟糕了", 6),
    ("我要反映问题", 6), ("你们的商品有问题", 6), ("我非常不满意", 6), ("必须给我个说法", 6),
    ("我要举报", 6), ("太让人失望了", 6),
    ("查一下我的快递", 7), ("我的包裹到哪了", 7), ("物流信息更新了吗", 7), ("快递几天能到", 7),
    ("帮我追踪包裹", 7), ("我的件什么时候送到", 7), ("查物流单号", 7), ("包裹现在在哪里", 7),
    ("快递怎么还没到", 7), ("查看配送进度", 7),
    ("我想预约挂号", 8), ("帮我挂个号", 8), ("明天能约医生吗", 8), ("我要看牙医，预约一下", 8),
    ("挂号看内科", 8), ("帮我约个专家号", 8), ("我想看病，怎么挂号", 8), ("预约明天的门诊", 8),
    ("挂号要排队吗", 8), ("帮我预约体检", 8),
    ("再见", 9), ("拜拜，下次聊", 9), ("那就这样吧，再见", 9), ("我走了，回见", 9),
    ("好的，结束吧", 9), ("先这样，拜", 9), ("谢谢你，再见", 9), ("回头见", 9),
    ("不聊了，晚安", 9), ("再见啦", 9),
]

SYSTEM_PROMPT = "你是严格的意图识别评审，只输出 JSON，不要输出任何其他文字。"
USER_TMPL = (
    "用户话语：{text}\n"
    "系统预测意图：{name}（{definition}）\n"
    "请判断该预测意图是否与用户话语一致，给出 0-100 的一致性分数："
    "100=完全一致，0=完全无关。只输出 {{\"score\": <整数>, \"reason\": \"<不超过20字>\"}}。"
)


def load_key() -> tuple[str, str]:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key, "env"
    p = Path.home() / ".deepseek_api_key"
    if p.exists():
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        if lines and lines[0].strip():
            return lines[0].strip(), "file"
    raise SystemExit("缺少 DEEPSEEK_API_KEY：请设置环境变量或写入 ~/.deepseek_api_key")


def encode_text(text: str, dim: int = sd.D_IN, k: int = sd.K_IN) -> th.Tensor:
    grams = [text[i:i + 2] for i in range(max(1, len(text) - 1))]
    idx = sorted({int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % dim for g in grams})[:k]
    x = th.zeros(dim)
    x[idx] = 1.0
    return x


def train_readout(net, raws: list[th.Tensor], labels: list[int], seed: int,
                  rounds: int, replay: int) -> tuple[th.Tensor, list[th.Tensor]]:
    g_noise = SeedBundle(seed).child("b3live").torch("noise")
    n = len(raws)
    codes = [net.encode(x) for x in raws]
    w = th.zeros(sd.N_LAB, net.n_exc)
    visits = th.zeros(n)
    errs = th.zeros(n)
    for _ in range(rounds):
        q = int(th.randint(0, n, (1,), generator=g_noise))
        target = labels[q]
        a = net.encode(sd.dropout(raws[q], 0.5, g_noise))
        an = a / a.norm().clamp(min=1e-8)
        pred = int(th.argmax(sd.score(w, a)))
        if pred != target:
            nov = 1.0 / (1.0 + float(visits[q]))
            er = float(errs[q]) / (1.0 + float(errs[q]))
            w[target].add_(an * nov * sd.LTP)
            w[pred].sub_(an * (0.5 + er) * sd.LTP)
            errs[q] += 1
        visits[q] += 1
    for _ in range(replay):
        for q in range(n):
            if int(th.argmax(sd.score(w, codes[q]))) != labels[q]:
                an = codes[q] / codes[q].norm().clamp(min=1e-8)
                w[labels[q]].add_(an * sd.LTP)
    df = th.zeros(w.shape[1])
    for a in codes:
        df += (a > 0).float()
    w = w * th.log1p(n / df.clamp(min=1.0)).unsqueeze(0)
    return w, codes


def call_api(key: str, base: str, model: str, text: str, name: str, definition: str,
             timeout: float, retries: int) -> tuple[float | None, str, list[dict]]:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 120,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TMPL.format(text=text, name=name, definition=definition)},
        ],
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    attempts: list[dict] = []
    for _ in range(retries + 1):
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{base.rstrip('/')}/chat/completions", headers=headers,
                              json=payload, timeout=timeout)
            ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                attempts.append({"ms": round(ms, 1), "ok": False, "err": f"http_{r.status_code}"})
                continue
            content = r.json()["choices"][0]["message"]["content"]
            obj = json.loads(content)
            score = float(obj["score"])
            if not math.isfinite(score):
                raise ValueError("non-finite score")
            attempts.append({"ms": round(ms, 1), "ok": True, "err": None})
            return max(0.0, min(100.0, score)), str(obj.get("reason", ""))[:60], attempts
        except requests.Timeout:
            ms = (time.perf_counter() - t0) * 1000.0
            attempts.append({"ms": round(ms, 1), "ok": False, "err": "timeout"})
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            ms = (time.perf_counter() - t0) * 1000.0
            attempts.append({"ms": round(ms, 1), "ok": False, "err": "parse"})
        except requests.RequestException:
            ms = (time.perf_counter() - t0) * 1000.0
            attempts.append({"ms": round(ms, 1), "ok": False, "err": "request"})
    return None, "", attempts


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return s[i]


def perm_p(correct: list[float], wrong: list[float], n_perm: int = 2000, seed: int = 20261128) -> float:
    if not correct or not wrong:
        return float("nan")
    obs = sum(correct) / len(correct) - sum(wrong) / len(wrong) if wrong else float("inf")
    vals = th.tensor(correct + wrong)
    n1 = len(correct)
    g = th.Generator().manual_seed(seed)
    hits = 0
    for _ in range(n_perm):
        p = th.randperm(len(vals), generator=g)
        d = float(vals[p[:n1]].mean() - vals[p[n1:]].mean())
        if abs(d) >= abs(obs):
            hits += 1
    return (hits + 1) / (n_perm + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--train-rounds", type=int, default=1000)
    ap.add_argument("--replay-rounds", type=int, default=6)
    ap.add_argument("--t-steps", type=int, default=40)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--api-base", default="https://api.deepseek.com")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", default="data/b3/spiking/liveB_100.jsonl")
    args = ap.parse_args()

    th.set_num_threads(2)
    sd.T_STEPS = args.t_steps
    assert len(UTTERANCES) == 100 and len(INTENTS) == 10

    sb = SeedBundle(args.seed)
    g_conn = sb.torch("input")
    g_order = sb.torch("plasticity")
    raws = [encode_text(t) for t, _ in UTTERANCES]
    labels = [y for _, y in UTTERANCES]
    # 每类前 8 条训练、后 2 条留出（数据顺序固定）
    held = [i for i in range(100) if (i % 10) >= 8]
    train_idx = [i for i in range(100) if (i % 10) < 8]

    net = sd.SpikingNet(g_conn, inh_gain=sd.INH_GAIN, gain_norm=True, unit_theta=True, code="rate")
    net.calibrate([raws[i] for i in train_idx[:16]])

    w, _ = train_readout(net, [raws[i] for i in train_idx], [labels[i] for i in train_idx],
                         args.seed, args.train_rounds, args.replay_rounds)

    def predict(i: int) -> tuple[int, float]:
        s = sd.score(w, net.encode(raws[i]))
        return int(th.argmax(s)), float(th.softmax(s, dim=0).max())

    acc_train = sum(1 for i in train_idx if predict(i)[0] == labels[i]) / len(train_idx)
    acc_held = sum(1 for i in held if predict(i)[0] == labels[i]) / len(held)
    acc_all = sum(1 for i in range(100) if predict(i)[0] == labels[i]) / 100
    print(f"train_acc={acc_train:.3f} held_acc={acc_held:.3f} all_acc={acc_all:.3f}")

    if args.check_only:
        print("check-only: 未调用 API、未写记录")
        return

    key, key_src = load_key()
    order = [int(x) for x in th.randperm(100, generator=g_order).tolist()][:args.rounds]
    out = Path(args.out)
    log = RunLog(out, meta={
        "experiment": "b3_spiking_double_condition_B",
        "prereg": "b3_spiking_prereg_2026-11-28 补充 19",
        "task": "10-intent Chinese text subset (100 utterances, 80 train / 20 held)",
        "encoder": "char-bigram md5 -> 16384, top-32",
        "substrate": {"input": sd.D_IN, "exc": sd.E_NEU, "inh": sd.I_NEU, "labels": sd.N_LAB},
        "config": {"gain_norm": True, "unit_theta": True, "code": "rate", "t_steps": args.t_steps,
                   "readout_idf": True, "train_rounds": args.train_rounds,
                   "replay_rounds": args.replay_rounds},
        "rounds": args.rounds, "seed": args.seed, "model": args.model, "api_base": args.api_base,
        "temperature": 0, "timeout_s": args.timeout, "max_retries": args.retries,
        "key_source": key_src, "called_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_acc": round(acc_train, 4), "held_acc": round(acc_held, 4), "all_acc": round(acc_all, 4),
        "data": norm_path(out),
    })

    scores_ok: list[float] = []
    lat_ok: list[float] = []
    sc_correct: list[float] = []
    sc_wrong: list[float] = []
    fails = 0
    for r, i in enumerate(order):
        pred, conf = predict(i)
        score, reason, attempts = call_api(key, args.api_base, args.model, UTTERANCES[i][0],
                                           INTENTS[pred][0], INTENTS[pred][1],
                                           args.timeout, args.retries)
        ok = score is not None
        if ok:
            scores_ok.append(score)
            lat_ok.append(attempts[-1]["ms"])
            (sc_correct if pred == labels[i] else sc_wrong).append(score)
        else:
            fails += 1
        log.write({"kind": "round", "round": r + 1, "idx": i, "split": "held" if i in held else "train",
                   "text": UTTERANCES[i][0], "label": labels[i], "pred": pred,
                   "correct": pred == labels[i], "conf": round(conf, 4), "ai_score": score,
                   "ai_reason": reason, "ok": ok, "attempts": attempts,
                   "total_ms": round(sum(a["ms"] for a in attempts), 1)})
        print(f"[{r+1:03d}/{args.rounds}] {'OK ' if ok else 'FAIL'} "
              f"y={labels[i]} pred={pred} ai={score} ms={attempts[-1]['ms']:.0f}")

    success = len(scores_ok)
    fail_rate = fails / max(1, args.rounds)
    p = perm_p(sc_correct, sc_wrong)
    summary = {
        "kind": "summary", "rounds": args.rounds, "success": success, "fail": fails,
        "fail_rate": round(fail_rate, 4),
        "p50_ms": round(pct(lat_ok, 0.50), 1), "p95_ms": round(pct(lat_ok, 0.95), 1),
        "ai_mean": round(sum(scores_ok) / len(scores_ok), 2) if scores_ok else None,
        "ai_mean_correct": round(sum(sc_correct) / len(sc_correct), 2) if sc_correct else None,
        "ai_mean_wrong": round(sum(sc_wrong) / len(sc_wrong), 2) if sc_wrong else None,
        "n_correct": len(sc_correct), "n_wrong": len(sc_wrong), "perm_p": round(p, 4),
        "model": args.model,
    }
    log.write(summary)
    log.close()
    print(json.dumps(summary, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
