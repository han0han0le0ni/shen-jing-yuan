"""Link host 侧运行时验收（R1–R8）。

依赖 `tools/link_runtime/link_runtime.py` 与其入库绑定 `tools/link_runtime/gen`。
只验证契约语义；不接 Body/B3、不改 core/。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "link_runtime"))

import flatbuffers  # noqa: E402
import link_runtime as rt  # noqa: E402
from neuro.link import (Envelope, BrainIn, BrainInModulation,  # noqa: E402
                        BrainOutPropose, BrainInExecute, BrainHealth,
                        BrainRepair, BrainSleep, CapsQuota)

CHECKS = 0
FAILS = 0


def check(cond, name):
    global CHECKS, FAILS
    CHECKS += 1
    if not cond:
        FAILS += 1
        print("FAIL %s" % name)


def make_env(b, msg_type, payload_off=None, payload_type=None,
             version=1, tick=0, unknown_slot=None):
    if unknown_slot is None:
        Envelope.EnvelopeStart(b)
    else:
        b.StartObject(6)  # v1 有 5 槽；第 6 槽模拟 v2 追加字段
    Envelope.EnvelopeAddSchemaVersion(b, version)
    Envelope.EnvelopeAddMsgType(b, msg_type)
    Envelope.EnvelopeAddTick(b, tick)
    Envelope.EnvelopeAddPayloadType(
        b, msg_type if payload_type is None else payload_type)
    if payload_off is not None:
        Envelope.EnvelopeAddPayload(b, payload_off)
    if unknown_slot is not None:
        b.PrependUint32Slot(5, unknown_slot, 0)
    root = Envelope.EnvelopeEnd(b)
    b.Finish(root, file_identifier=b"NRLK")
    return bytes(b.Output())


def brain_in(modality=1):
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    BrainIn.BrainInAddModality(b, modality)
    BrainIn.BrainInAddFeatureRef(b, 0x1234)
    BrainIn.BrainInAddFeatureLen(b, 8)
    BrainIn.BrainInAddContextFlags(b, 1)
    p = BrainIn.BrainInEnd(b)
    return make_env(b, 1, p)


def modulation(er_dim=4, mer=None, reward_valid=1, source=1):
    mer = [0.1, 0.2, 0.3, 0.4] if mer is None else mer
    b = flatbuffers.Builder(0)
    BrainInModulation.BrainInModulationStartMErVector(b, len(mer))
    for v in reversed(mer):
        b.PrependFloat32(v)
    vec = b.EndVector()
    BrainInModulation.BrainInModulationStart(b)
    BrainInModulation.BrainInModulationAddMRw(b, -0.5)
    BrainInModulation.BrainInModulationAddMAc(b, 0.25)
    BrainInModulation.BrainInModulationAddMEr(b, vec)
    BrainInModulation.BrainInModulationAddErDim(b, er_dim)
    BrainInModulation.BrainInModulationAddRewardValid(b, reward_valid)
    BrainInModulation.BrainInModulationAddSource(b, source)
    p = BrainInModulation.BrainInModulationEnd(b)
    return make_env(b, 2, p)


def propose(intent_id=7, tick=0, top_k=5, ptype=2):
    b = flatbuffers.Builder(0)
    BrainOutPropose.BrainOutProposeStart(b)
    BrainOutPropose.BrainOutProposeAddIntentId(b, intent_id)
    BrainOutPropose.BrainOutProposeAddType(b, ptype)
    BrainOutPropose.BrainOutProposeAddLabelRef(b, 99)
    BrainOutPropose.BrainOutProposeAddConfidence(b, 0.5)
    BrainOutPropose.BrainOutProposeAddPosteriorRef(b, 55)
    BrainOutPropose.BrainOutProposeAddTopK(b, top_k)
    p = BrainOutPropose.BrainOutProposeEnd(b)
    return make_env(b, 3, p, tick=tick)


def execute(intent_id=7, tick=0, max_len=16):
    b = flatbuffers.Builder(0)
    BrainInExecute.BrainInExecuteStart(b)
    BrainInExecute.BrainInExecuteAddIntentId(b, intent_id)
    BrainInExecute.BrainInExecuteAddMaxLen(b, max_len)
    p = BrainInExecute.BrainInExecuteEnd(b)
    return make_env(b, 4, p, tick=tick)


def sleep(mode=3, budget=10):
    b = flatbuffers.Builder(0)
    BrainSleep.BrainSleepStart(b)
    BrainSleep.BrainSleepAddMode(b, mode)
    BrainSleep.BrainSleepAddReplayBudget(b, budget)
    p = BrainSleep.BrainSleepEnd(b)
    return make_env(b, 7, p)


def repair(policy=1):
    b = flatbuffers.Builder(0)
    BrainRepair.BrainRepairStart(b)
    BrainRepair.BrainRepairAddCheckpointId(b, 3)
    BrainRepair.BrainRepairAddTracePolicy(b, policy)
    p = BrainRepair.BrainRepairEnd(b)
    return make_env(b, 6, p)


def health(struct_ok=1, degraded=0):
    b = flatbuffers.Builder(0)
    BrainHealth.BrainHealthStart(b)
    BrainHealth.BrainHealthAddStructOk(b, struct_ok)
    BrainHealth.BrainHealthAddWeightOverflowPpm(b, 1)
    BrainHealth.BrainHealthAddTraceAnomalyPpm(b, 2)
    BrainHealth.BrainHealthAddDegraded(b, degraded)
    p = BrainHealth.BrainHealthEnd(b)
    return make_env(b, 5, p)


def caps(caps_val=0x1F, max_neurons=100000, max_links=12,
         burst=60, idle=5, compete=30):
    b = flatbuffers.Builder(0)
    CapsQuota.CapsQuotaStart(b)
    CapsQuota.CapsQuotaAddCaps(b, caps_val)
    CapsQuota.CapsQuotaAddMaxNeurons(b, max_neurons)
    CapsQuota.CapsQuotaAddMaxLinksPerN(b, max_links)
    CapsQuota.CapsQuotaAddBurstTickHz(b, burst)
    CapsQuota.CapsQuotaAddIdleTickHz(b, idle)
    CapsQuota.CapsQuotaAddCompeteTickHz(b, compete)
    p = CapsQuota.CapsQuotaEnd(b)
    return make_env(b, 8, p)


def test_r2_envelope():
    r = rt.LinkRuntime(10)
    check(r.dispatch(brain_in()) == rt.E_OK, "R2 v1 accepted")
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    p = BrainIn.BrainInEnd(b)
    buf = make_env(b, 1, p, version=2)
    check(r.dispatch(buf) == rt.E_FORMAT_TOO_NEW, "R2 v2 rejected")
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    p = BrainIn.BrainInEnd(b)
    check(r.dispatch(make_env(b, 1, p, version=0)) == rt.E_BAD_ARG,
          "R2 v0 rejected")
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    p = BrainIn.BrainInEnd(b)
    check(r.dispatch(make_env(b, 9, p, payload_type=9)) == rt.E_BAD_ARG,
          "R2 msg_type 9 rejected")
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    p = BrainIn.BrainInEnd(b)
    check(r.dispatch(make_env(b, 1, p, payload_type=2)) == rt.E_BAD_ARG,
          "R2 payload mismatch rejected")
    b = flatbuffers.Builder(0)
    Envelope.EnvelopeStart(b)
    Envelope.EnvelopeAddSchemaVersion(b, 1)
    Envelope.EnvelopeAddMsgType(b, 1)
    Envelope.EnvelopeAddTick(b, 0)
    Envelope.EnvelopeAddPayloadType(b, 1)
    root = Envelope.EnvelopeEnd(b)
    b.Finish(root, file_identifier=b"NRLK")
    check(r.dispatch(bytes(b.Output())) == rt.E_BAD_ARG, "R2 missing payload")
    check(r.dispatch(b"not-a-flatbuffer") == rt.E_BAD_ARG, "R2 bad buffer")


def test_r3_principal():
    r = rt.LinkRuntime(10)
    check(r.dispatch(brain_in(), rt.PRINCIPAL_BODY) == rt.E_OK, "R3 port1 body")
    check(r.dispatch(brain_in(), rt.PRINCIPAL_BRAIN_CORE) == rt.E_BAD_ARG,
          "R3 port1 wrong principal")
    check(r.dispatch(propose(), rt.PRINCIPAL_BODY) == rt.E_BAD_ARG,
          "R3 port3 rejects body")
    check(r.dispatch(propose(), rt.PRINCIPAL_BRAIN_CORE) == rt.E_OK,
          "R3 port3 brain")
    check(rt.PORT_PRINCIPAL[5] == rt.PRINCIPAL_BRAIN_CORE, "R3 port5 brain")
    check(rt.PORT_MAX_PAYLOAD == {1: 256, 2: 256, 3: 512, 4: 64,
                                  5: 64, 6: 64, 7: 64, 8: 128},
          "R3 max payload table")
    check(rt.CAN_READ_WEIGHTS is False and rt.CAN_WRITE_WEIGHTS is False and
          rt.CAN_DECIDE_STRUCTURE is False, "R3 weight/structure bits false")


def test_r4_roundtrip():
    r = rt.LinkRuntime(10)
    check(r.dispatch(propose(7, tick=100), rt.PRINCIPAL_BRAIN_CORE) == rt.E_OK,
          "R4 propose stored")
    check(r.last_response() is not None, "R4 propose response recorded")
    check(r.dispatch(execute(7, tick=101)) == rt.E_OK, "R4 execute known id")
    check(r.dispatch(execute(8, tick=101)) == rt.E_NO_INTENT,
          "R4 unknown id -> E_NO_INTENT")


def test_r5_sleeping():
    r = rt.LinkRuntime(100)
    check(r.dispatch(propose(1, tick=0), rt.PRINCIPAL_BRAIN_CORE) == rt.E_OK,
          "R5 propose before sleep")
    check(r.dispatch(sleep(3, 10)) == rt.E_OK, "R5 sleep accepted")
    check(r.dispatch(execute(1, tick=2)) == rt.E_SLEEPING, "R5 sleeping reject")
    r.wake()
    check(r.dispatch(execute(1, tick=2)) == rt.E_OK, "R5 executes after wake")


def test_r6_expiry():
    r = rt.LinkRuntime(10)
    check(r.dispatch(propose(2, tick=200), rt.PRINCIPAL_BRAIN_CORE) == rt.E_OK,
          "R6 propose")
    check(r.dispatch(execute(2, tick=209)) == rt.E_OK, "R6 last valid tick")
    check(r.dispatch(propose(3, tick=200), rt.PRINCIPAL_BRAIN_CORE) == rt.E_OK,
          "R6 propose 2")
    check(r.dispatch(execute(3, tick=210)) == rt.E_NO_INTENT,
          "R6 expiry boundary")
    check(r.dispatch(propose(4, tick=300), rt.PRINCIPAL_BRAIN_CORE) == rt.E_OK,
          "R6 propose 3")
    check(r.dispatch(execute(4, tick=299)) == rt.E_NO_INTENT,
          "R6 clock regression")


def test_r7_fields():
    r = rt.LinkRuntime(10)
    check(r.dispatch(modulation(reward_valid=0)) == rt.E_OK,
          "R7 reward_valid=0 dropped")
    check(r.dispatch(modulation(er_dim=5)) == rt.E_BAD_ARG,
          "R7 er_dim out of range")
    check(r.dispatch(modulation(mer=[0.1, 0.2, 0.3])) == rt.E_BAD_ARG,
          "R7 m_er length")
    check(r.dispatch(modulation(source=4)) == rt.E_BAD_ARG,
          "R7 source enum")
    check(r.dispatch(sleep(0, 10)) == rt.E_BAD_ARG, "R7 sleep mode 0")
    check(r.dispatch(sleep(3, 0)) == rt.E_BAD_ARG, "R7 replay budget 0")
    check(r.dispatch(repair(0)) == rt.E_BAD_ARG, "R7 trace policy 0")
    check(r.dispatch(health(2, 0)) == rt.E_BAD_ARG, "R7 struct_ok 2")
    check(r.dispatch(caps()) == rt.E_OK, "R7 caps accepted")
    check(r.quota["max_neurons"] == 100000, "R7 quota updated")
    check(rt.LinkRuntime.validate_caps(0x1F, 100000, 70000, 60, 5, 30) ==
          rt.E_BAD_ARG, "R7 uint16 overflow")
    check(rt.LinkRuntime.validate_caps(0xFFFFFFFF + 1, 1, 1, 1, 1, 1) ==
          rt.E_BAD_ARG, "R7 uint32 overflow")


def test_r8_compat():
    r = rt.LinkRuntime(10)
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    BrainIn.BrainInAddModality(b, 1)
    p = BrainIn.BrainInEnd(b)
    check(r.dispatch(make_env(b, 1, p, unknown_slot=0xDEADBEEF)) == rt.E_OK,
          "R8 unknown appended field ignored")
    h = r.health()
    check(h["sleeping"] is False and h["intents"] == 0, "R8 health snapshot")


def main():
    print("Link runtime acceptance")
    test_r2_envelope()
    test_r3_principal()
    test_r4_roundtrip()
    test_r5_sleeping()
    test_r6_expiry()
    test_r7_fields()
    test_r8_compat()
    print("CHECKS %d FAIL %d" % (CHECKS, FAILS))
    return 0 if FAILS == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
