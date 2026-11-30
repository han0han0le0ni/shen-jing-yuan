"""Link 契约 v1 参考校验器（测试侧，不是生产运行时）。

只实现 link_contract_v1.md 中可被 schema/测试验证的规则：
- 信封版本门控与 msg_type/payload 对应；
- 端口权限矩阵（PortCatalog 的期望值）；
- 睡眠态 EXECUTE 拒绝且不排队；
- caps/quota 数值域与配额拒绝（无部分写入）；
- 未知 msg_type 不兜底。

生产运行时尚未接入，本模块只在 build_link.ps1 的测试进程里使用。
"""

SCHEMA_VERSION = 1

# ErrorCode（与 spec/link.fbs 一致）
E_OK = 0
E_SLEEPING = 1
E_NO_INTENT = 2
E_QUOTA = 3
E_DEGRADED = 4
E_FORMAT_TOO_NEW = 5
E_RUNNER_TOO_OLD = 6
E_BAD_ARG = 7

# Envelope.PayloadType 编号 = 端口号 1..8
PAYLOAD_NONE = 0
PORT_COUNT = 8

# 端口权限矩阵期望值：port_id -> dict
PORT_MATRIX = {
    1: {"direction": 1, "principal": 1, "max_payload": 256,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": False,
        "can_decide_structure": False},
    2: {"direction": 1, "principal": 1, "max_payload": 256,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": True, "can_trigger_sleep": False,
        "can_decide_structure": False},
    3: {"direction": 2, "principal": 3, "max_payload": 512,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": False,
        "can_decide_structure": False},
    4: {"direction": 1, "principal": 1, "max_payload": 64,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": False,
        "can_decide_structure": False},
    5: {"direction": 2, "principal": 3, "max_payload": 64,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": False,
        "can_decide_structure": False},
    6: {"direction": 1, "principal": 1, "max_payload": 64,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": False,
        "can_decide_structure": False},
    7: {"direction": 1, "principal": 1, "max_payload": 64,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": True,
        "can_decide_structure": False},
    8: {"direction": 0, "principal": 1, "max_payload": 128,
        "can_read_weights": False, "can_write_weights": False,
        "can_write_modulation": False, "can_trigger_sleep": False,
        "can_decide_structure": False},
}

# caps 已定义位：bit0 文本 / bit1 图像 / bit2 音频 / bit3 关节 / bit4 记忆
CAPS_DEFINED_MASK = 0x1F


def validate_envelope(schema_version, msg_type, payload_type):
    """版本门控 + msg_type/payload 对应；返回 ErrorCode。"""
    if schema_version > SCHEMA_VERSION:
        return E_FORMAT_TOO_NEW
    if schema_version < 1:
        return E_BAD_ARG
    if msg_type < 1 or msg_type > PORT_COUNT:
        return E_BAD_ARG
    if payload_type != msg_type:
        return E_BAD_ARG
    return E_OK


def validate_caps(caps, max_neurons, max_links_per_n,
                  burst_tick_hz, idle_tick_hz, compete_tick_hz):
    """caps/quota 数值域；超出字段可表示范围按 E_BAD_ARG。"""
    if caps < 0 or caps > 0xFFFFFFFF:
        return E_BAD_ARG
    if max_neurons < 0 or max_neurons > 0xFFFFFFFF:
        return E_BAD_ARG
    for v in (max_links_per_n, burst_tick_hz, idle_tick_hz, compete_tick_hz):
        if v < 0 or v > 0xFFFF:
            return E_BAD_ARG
    return E_OK


def decode_caps(caps):
    """读时忽略未定义位；返回已定义位视图。"""
    return caps & CAPS_DEFINED_MASK


def check_quota(quota, current_neurons, add_neurons,
                current_links_per_neuron, add_links):
    """超配额拒绝且不产生部分写入（调用方只在返回 E_OK 时提交）。"""
    if add_neurons < 0 or add_links < 0:
        return E_BAD_ARG
    if current_neurons + add_neurons > quota["max_neurons"]:
        return E_QUOTA
    if current_links_per_neuron + add_links > quota["max_links_per_n"]:
        return E_QUOTA
    return E_OK


class Session(object):
    """最小状态机：只有睡眠态与意图缓冲影响的执行语义。"""

    def __init__(self, sleeping=False):
        self.sleeping = bool(sleeping)
        self.intents = {}
        self.executed = []

    def add_intent(self, intent_id):
        self.intents[intent_id] = True

    def execute(self, envelope):
        rc = validate_envelope(envelope["schema_version"], envelope["msg_type"],
                               envelope["payload_type"])
        if rc != E_OK:
            return rc
        if self.sleeping:
            return E_SLEEPING  # 不执行、不排队
        intent_id = envelope["payload"]["intent_id"]
        if intent_id not in self.intents:
            return E_NO_INTENT
        self.executed.append(intent_id)
        return E_OK

    def wake(self):
        self.sleeping = False
