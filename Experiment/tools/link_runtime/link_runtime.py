"""Link 契约 v1 的 host 侧端口运行时（参考实现）。

严格按 spec/link_contract_v1.md 实现：
- 信封版本门控、msg_type/payload 对应；
- 端口 principal 权限矩阵；
- EXECUTE 的 E_SLEEPING / E_NO_INTENT；
- MODULATION、CAPS/QUOTA、SLEEP、REPAIR、HEALTH 的字段校验；
- PROPOSE→EXECUTE 的内存意图缓冲（窗口由构造参数给出）。

边界：只做 host 侧状态机与校验；无 Body UI、无真实 Brain/B3 接入、无跨进程共享内存、
无 C 绑定。状态不落盘。
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.join(_HERE, "gen")
if _GEN not in sys.path:
    sys.path.insert(0, _GEN)

import flatbuffers  # noqa: E402
from neuro.link import (Envelope, BrainIn, BrainInModulation,  # noqa: E402
                        BrainOutPropose, BrainInExecute, BrainHealth,
                        BrainRepair, BrainSleep, CapsQuota, PortPayload,
                        ErrorCode, Principal)

SCHEMA_VERSION = 1

E_OK = ErrorCode.ErrorCode.E_OK
E_SLEEPING = ErrorCode.ErrorCode.E_SLEEPING
E_NO_INTENT = ErrorCode.ErrorCode.E_NO_INTENT
E_QUOTA = ErrorCode.ErrorCode.E_QUOTA
E_DEGRADED = ErrorCode.ErrorCode.E_DEGRADED
E_FORMAT_TOO_NEW = ErrorCode.ErrorCode.E_FORMAT_TOO_NEW
E_RUNNER_TOO_OLD = ErrorCode.ErrorCode.E_RUNNER_TOO_OLD
E_BAD_ARG = ErrorCode.ErrorCode.E_BAD_ARG

PRINCIPAL_BODY = Principal.Principal.PRINCIPAL_BODY
PRINCIPAL_BRAIN_CORE = Principal.Principal.PRINCIPAL_BRAIN_CORE

# 端口 -> 期望发起方（契约 §3）；3/5 为 Brain→Body。
PORT_PRINCIPAL = {
    1: PRINCIPAL_BODY,
    2: PRINCIPAL_BODY,
    3: PRINCIPAL_BRAIN_CORE,
    4: PRINCIPAL_BODY,
    5: PRINCIPAL_BRAIN_CORE,
    6: PRINCIPAL_BODY,
    7: PRINCIPAL_BODY,
    8: PRINCIPAL_BODY,
}

# 端口 -> max_payload（契约 §3），端口层只读表；权重/结构位全 false。
PORT_MAX_PAYLOAD = {1: 256, 2: 256, 3: 512, 4: 64,
                    5: 64, 6: 64, 7: 64, 8: 128}

# 契约 §3：权重读写与结构裁决不经 Link 暴露；运行时也不提供对应入口。
CAN_READ_WEIGHTS = False
CAN_WRITE_WEIGHTS = False
CAN_DECIDE_STRUCTURE = False


def _view(table, cls):
    obj = cls()
    obj.Init(table.Bytes, table.Pos)
    return obj


class LinkRuntime(object):
    def __init__(self, intent_ttl_ticks):
        if not isinstance(intent_ttl_ticks, int) or intent_ttl_ticks <= 0:
            raise ValueError("intent_ttl_ticks must be a positive int")
        self.intent_ttl_ticks = intent_ttl_ticks
        self.sleeping = False
        self.degraded = False
        self.caps = 0
        self.quota = {"max_neurons": 0, "max_links_per_n": 12,
                      "burst_tick_hz": 60, "idle_tick_hz": 5,
                      "compete_tick_hz": 30}
        self._intents = {}
        self._health = {"struct_ok": 0, "weight_overflow_ppm": 0,
                        "trace_anomaly_ppm": 0, "degraded": 0}
        self._last_response = None

    # ------------------------------------------------------------- 公共 API
    def wake(self):
        """契约没有唤醒端口；宿主通过该 API 唤醒。"""
        self.sleeping = False

    def health(self):
        return dict(self._health, sleeping=self.sleeping,
                    capped=bool(self.caps), intents=len(self._intents))

    def last_response(self):
        return self._last_response

    def dispatch(self, buf, principal=PRINCIPAL_BODY):
        """解析一个 Envelope，执行对应端口语义；返回 ErrorCode。"""
        if not isinstance(buf, (bytes, bytearray)) or len(buf) < 8:
            return E_BAD_ARG
        if not Envelope.Envelope.EnvelopeBufferHasIdentifier(buf, 0):
            return E_BAD_ARG
        env = Envelope.Envelope.GetRootAs(bytes(buf), 0)

        ver = env.SchemaVersion()
        if ver > SCHEMA_VERSION:
            return E_FORMAT_TOO_NEW
        if ver < 1:
            return E_BAD_ARG

        msg = env.MsgType()
        if msg < 1 or msg > 8:
            return E_BAD_ARG
        if env.PayloadType() != msg:
            return E_BAD_ARG
        if PORT_PRINCIPAL.get(msg) != principal:
            return E_BAD_ARG

        table = env.Payload()
        if table is None:
            return E_BAD_ARG

        handler = {
            1: self._brain_in,
            2: self._modulation,
            3: self._propose,
            4: self._execute,
            5: self._health_in,
            6: self._repair,
            7: self._sleep,
            8: self._caps_quota,
        }.get(msg)
        if handler is None:
            return E_BAD_ARG
        return handler(env, table)

    # ------------------------------------------------------------- 端口实现
    def _brain_in(self, env, table):
        p = _view(table, BrainIn.BrainIn)
        if p.Modality() > 5:
            return E_BAD_ARG
        return E_OK

    def _modulation(self, env, table):
        p = _view(table, BrainInModulation.BrainInModulation)
        if p.ErDim() < 1 or p.ErDim() > 4:
            return E_BAD_ARG
        if p.MErLength() != 4:
            return E_BAD_ARG
        if p.RewardValid() > 1:
            return E_BAD_ARG
        if p.Source() > 3:
            return E_BAD_ARG
        if p.RewardValid() == 0:
            return E_OK  # 整条奖励丢弃，基线不更新
        if self.degraded:
            return E_DEGRADED
        return E_OK

    def _propose(self, env, table):
        p = _view(table, BrainOutPropose.BrainOutPropose)
        if p.TopK() > 16:
            return E_BAD_ARG
        if p.Type() > 3:
            return E_BAD_ARG
        self._prune(env.Tick())
        self._intents[p.IntentId()] = {
            "created": env.Tick(),
            "ttl": self.intent_ttl_ticks,
            "type": p.Type(),
            "confidence": p.Confidence(),
            "top_k": p.TopK(),
        }
        self._last_response = bytes(env._tab.Bytes)  # 宿主回执原始信封
        return E_OK

    def _execute(self, env, table):
        p = _view(table, BrainInExecute.BrainInExecute)
        if p.MaxLen() < 1:
            return E_BAD_ARG
        if self.sleeping:
            return E_SLEEPING  # 不执行、不排队
        item = self._intents.get(p.IntentId())
        if item is None:
            return E_NO_INTENT
        now = env.Tick()
        if now < item["created"] or now - item["created"] >= item["ttl"]:
            self._intents.pop(p.IntentId(), None)
            return E_NO_INTENT
        return E_OK

    def _health_in(self, env, table):
        p = _view(table, BrainHealth.BrainHealth)
        if p.StructOk() > 1 or p.Degraded() > 1:
            return E_BAD_ARG
        self._health = {
            "struct_ok": p.StructOk(),
            "weight_overflow_ppm": p.WeightOverflowPpm(),
            "trace_anomaly_ppm": p.TraceAnomalyPpm(),
            "degraded": p.Degraded(),
        }
        self._last_response = bytes(env._tab.Bytes)
        return E_OK

    def _repair(self, env, table):
        p = _view(table, BrainRepair.BrainRepair)
        if p.TracePolicy() < 1 or p.TracePolicy() > 2:
            return E_BAD_ARG
        return E_OK

    def _sleep(self, env, table):
        p = _view(table, BrainSleep.BrainSleep)
        if p.Mode() < 1 or p.Mode() > 3:
            return E_BAD_ARG
        if p.ReplayBudget() < 1:
            return E_BAD_ARG
        self.sleeping = True
        return E_OK

    def _caps_quota(self, env, table):
        p = _view(table, CapsQuota.CapsQuota)
        rc = self.validate_caps(p.Caps(), p.MaxNeurons(), p.MaxLinksPerN(),
                                p.BurstTickHz(), p.IdleTickHz(),
                                p.CompeteTickHz())
        if rc != E_OK:
            return rc
        self.caps = p.Caps()
        self.quota = {
            "max_neurons": p.MaxNeurons(),
            "max_links_per_n": p.MaxLinksPerN(),
            "burst_tick_hz": p.BurstTickHz(),
            "idle_tick_hz": p.IdleTickHz(),
            "compete_tick_hz": p.CompeteTickHz(),
        }
        return E_OK

    # ------------------------------------------------------------- 工具
    @staticmethod
    def validate_caps(caps, max_neurons, max_links, burst, idle, compete):
        if not (0 <= caps <= 0xFFFFFFFF):
            return E_BAD_ARG
        if not (0 <= max_neurons <= 0xFFFFFFFF):
            return E_BAD_ARG
        for v in (max_links, burst, idle, compete):
            if not (0 <= v <= 0xFFFF):
                return E_BAD_ARG
        return E_OK

    def _prune(self, now):
        dead = [k for k, v in self._intents.items()
                if now < v["created"] or now - v["created"] >= v["ttl"]]
        for k in dead:
            self._intents.pop(k, None)
