"""Link 契约 v1 校验测试（L1-L8）。

依赖 build_link.ps1 生成的 Python 绑定（路径由环境变量 LINK_GEN 给出）。
只验证 schema/契约文本；不接生产路径、不改 core/、不实现 Body。
输出末行固定为 "CHECKS <n> FAIL <m>"。
"""

import os
import sys

GEN = os.environ.get("LINK_GEN")
if not GEN or not os.path.isdir(GEN):
    print("ERROR LINK_GEN not set or not a directory")
    sys.exit(2)
sys.path.insert(0, GEN)

import flatbuffers
from neuro.link import (Envelope, PortPayload, BrainIn, BrainInModulation,
                        BrainOutPropose, BrainInExecute, BrainHealth,
                        BrainRepair, BrainSleep, CapsQuota, PortMeta,
                        PortCatalog, Modality, ProposeType, ModSource,
                        SleepMode, TracePolicy, Principal)  # noqa: E402
import link_check  # noqa: E402

CHECKS = 0
FAILS = 0


def check(cond, name):
    global CHECKS, FAILS
    CHECKS += 1
    if not cond:
        FAILS += 1
        print("FAIL %s" % name)


def payload_view(env, cls):
    t = env.Payload()
    obj = cls()
    obj.Init(t.Bytes, t.Pos)
    return obj


def make_envelope(b, msg_type, payload_off, version=1, tick=42, unknown_slot=None):
    if unknown_slot is None:
        Envelope.EnvelopeStart(b)
    else:
        b.StartObject(6)  # v1 有 5 槽；第 6 槽模拟 v2 追加字段
    Envelope.EnvelopeAddSchemaVersion(b, version)
    Envelope.EnvelopeAddMsgType(b, msg_type)
    Envelope.EnvelopeAddTick(b, tick)
    Envelope.EnvelopeAddPayloadType(b, msg_type)
    Envelope.EnvelopeAddPayload(b, payload_off)
    if unknown_slot is not None:
        b.PrependUint32Slot(5, unknown_slot, 0)
    root = Envelope.EnvelopeEnd(b)
    b.Finish(root, file_identifier=b"NRLK")
    return bytes(b.Output())


def test_l1_identifier():
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    BrainIn.BrainInAddModality(b, Modality.Modality.MODALITY_TEXT)
    BrainIn.BrainInAddFeatureRef(b, 1)
    p = BrainIn.BrainInEnd(b)
    buf = make_envelope(b, 1, p)
    check(Envelope.Envelope.EnvelopeBufferHasIdentifier(buf, 0), "L1 file_identifier NRLK")
    check(len(buf) > 8, "L1 buffer non-empty")


def test_l2_roundtrip():
    # 端口 1 BrainIn
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    BrainIn.BrainInAddModality(b, 1)
    BrainIn.BrainInAddFeatureRef(b, 0x12345678)
    BrainIn.BrainInAddFeatureLen(b, 100)
    BrainIn.BrainInAddContextFlags(b, 0x5)
    p = BrainIn.BrainInEnd(b)
    buf = make_envelope(b, 1, p)
    env = Envelope.Envelope.GetRootAs(buf, 0)
    bi = payload_view(env, BrainIn.BrainIn)
    check(env.SchemaVersion() == 1 and env.MsgType() == 1, "L2 env fields")
    check(bi.Modality() == 1 and bi.FeatureRef() == 0x12345678, "L2 BrainIn ref")
    check(bi.FeatureLen() == 100 and bi.ContextFlags() == 0x5, "L2 BrainIn len/flags")

    # 端口 2 BrainInModulation（含向量）
    b = flatbuffers.Builder(0)
    BrainInModulation.BrainInModulationStartMErVector(b, 4)
    for v in reversed([0.1, 0.2, 0.3, 0.4]):
        b.PrependFloat32(v)
    vec = b.EndVector()
    BrainInModulation.BrainInModulationStart(b)
    BrainInModulation.BrainInModulationAddMRw(b, -0.5)
    BrainInModulation.BrainInModulationAddMAc(b, 0.25)
    BrainInModulation.BrainInModulationAddMEr(b, vec)
    BrainInModulation.BrainInModulationAddErDim(b, 4)
    BrainInModulation.BrainInModulationAddRewardValid(b, 1)
    BrainInModulation.BrainInModulationAddSource(b, 1)
    p = BrainInModulation.BrainInModulationEnd(b)
    buf = make_envelope(b, 2, p)
    env = Envelope.Envelope.GetRootAs(buf, 0)
    bm = payload_view(env, BrainInModulation.BrainInModulation)
    check(abs(bm.MRw() + 0.5) < 1e-6 and abs(bm.MAc() - 0.25) < 1e-6, "L2 Mod rw/ac")
    check(bm.MErLength() == 4 and abs(bm.MEr(2) - 0.3) < 1e-6, "L2 Mod vector")
    check(bm.ErDim() == 4 and bm.RewardValid() == 1 and bm.Source() == 1, "L2 Mod scalars")

    # 端口 3 BrainOutPropose
    b = flatbuffers.Builder(0)
    BrainOutPropose.BrainOutProposeStart(b)
    BrainOutPropose.BrainOutProposeAddIntentId(b, 7)
    BrainOutPropose.BrainOutProposeAddType(b, 2)
    BrainOutPropose.BrainOutProposeAddLabelRef(b, 99)
    BrainOutPropose.BrainOutProposeAddConfidence(b, 0.8125)
    BrainOutPropose.BrainOutProposeAddPosteriorRef(b, 55)
    BrainOutPropose.BrainOutProposeAddTopK(b, 5)
    p = BrainOutPropose.BrainOutProposeEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 3, p), 0)
    bp = payload_view(env, BrainOutPropose.BrainOutPropose)
    check(bp.IntentId() == 7 and bp.Type() == 2 and bp.LabelRef() == 99,
          "L2 Propose ids")
    check(abs(bp.Confidence() - 0.8125) < 1e-6 and bp.TopK() == 5,
          "L2 Propose conf/topk")

    # 端口 4 BrainInExecute
    b = flatbuffers.Builder(0)
    BrainInExecute.BrainInExecuteStart(b)
    BrainInExecute.BrainInExecuteAddIntentId(b, 7)
    BrainInExecute.BrainInExecuteAddMaxLen(b, 16)
    p = BrainInExecute.BrainInExecuteEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 4, p), 0)
    be = payload_view(env, BrainInExecute.BrainInExecute)
    check(be.IntentId() == 7 and be.MaxLen() == 16, "L2 Execute fields")

    # 端口 5 BrainHealth
    b = flatbuffers.Builder(0)
    BrainHealth.BrainHealthStart(b)
    BrainHealth.BrainHealthAddStructOk(b, 1)
    BrainHealth.BrainHealthAddWeightOverflowPpm(b, 12)
    BrainHealth.BrainHealthAddTraceAnomalyPpm(b, 34)
    BrainHealth.BrainHealthAddDegraded(b, 0)
    p = BrainHealth.BrainHealthEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 5, p), 0)
    bh = payload_view(env, BrainHealth.BrainHealth)
    check(bh.StructOk() == 1 and bh.WeightOverflowPpm() == 12, "L2 Health ok/overflow")
    check(bh.TraceAnomalyPpm() == 34 and bh.Degraded() == 0, "L2 Health trace/degraded")

    # 端口 6 BrainRepair
    b = flatbuffers.Builder(0)
    BrainRepair.BrainRepairStart(b)
    BrainRepair.BrainRepairAddCheckpointId(b, 3)
    BrainRepair.BrainRepairAddTracePolicy(b, 1)
    p = BrainRepair.BrainRepairEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 6, p), 0)
    br = payload_view(env, BrainRepair.BrainRepair)
    check(br.CheckpointId() == 3 and br.TracePolicy() == 1, "L2 Repair fields")

    # 端口 7 BrainSleep
    b = flatbuffers.Builder(0)
    BrainSleep.BrainSleepStart(b)
    BrainSleep.BrainSleepAddMode(b, 3)
    BrainSleep.BrainSleepAddReplayBudget(b, 1000)
    p = BrainSleep.BrainSleepEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 7, p), 0)
    bs = payload_view(env, BrainSleep.BrainSleep)
    check(bs.Mode() == 3 and bs.ReplayBudget() == 1000, "L2 Sleep fields")

    # 端口 8 CapsQuota
    b = flatbuffers.Builder(0)
    CapsQuota.CapsQuotaStart(b)
    CapsQuota.CapsQuotaAddCaps(b, 0x1F)
    CapsQuota.CapsQuotaAddMaxNeurons(b, 100000)
    CapsQuota.CapsQuotaAddMaxLinksPerN(b, 12)
    CapsQuota.CapsQuotaAddBurstTickHz(b, 60)
    CapsQuota.CapsQuotaAddIdleTickHz(b, 5)
    CapsQuota.CapsQuotaAddCompeteTickHz(b, 30)
    p = CapsQuota.CapsQuotaEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 8, p), 0)
    cq = payload_view(env, CapsQuota.CapsQuota)
    check(cq.Caps() == 0x1F and cq.MaxNeurons() == 100000, "L2 Caps caps/neurons")
    check(cq.MaxLinksPerN() == 12 and cq.BurstTickHz() == 60, "L2 Caps links/burst")
    check(cq.IdleTickHz() == 5 and cq.CompeteTickHz() == 30, "L2 Caps idle/compete")


def test_l3_version_gate():
    check(link_check.validate_envelope(1, 1, 1) == link_check.E_OK, "L3 v1 accepted")
    check(link_check.validate_envelope(2, 1, 1) == link_check.E_FORMAT_TOO_NEW,
          "L3 v2 -> E_FORMAT_TOO_NEW")
    check(link_check.validate_envelope(0, 1, 1) == link_check.E_BAD_ARG,
          "L3 v0 -> E_BAD_ARG")

    # 缓冲区里的版本也要能被门控拒绝
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    p = BrainIn.BrainInEnd(b)
    env = Envelope.Envelope.GetRootAs(make_envelope(b, 1, p, version=2), 0)
    check(env.SchemaVersion() == 2, "L3 buffer carries v2")
    check(link_check.validate_envelope(env.SchemaVersion(), env.MsgType(),
                                       env.PayloadType()) ==
          link_check.E_FORMAT_TOO_NEW, "L3 v2 buffer rejected")


def test_l4_port_matrix():
    b = flatbuffers.Builder(0)
    offs = []
    for pid in range(1, 9):
        m = link_check.PORT_MATRIX[pid]
        PortMeta.PortMetaStart(b)
        PortMeta.PortMetaAddPortId(b, pid)
        PortMeta.PortMetaAddDirection(b, m["direction"])
        PortMeta.PortMetaAddPrincipal(b, m["principal"])
        PortMeta.PortMetaAddCanReadWeights(b, m["can_read_weights"])
        PortMeta.PortMetaAddCanWriteWeights(b, m["can_write_weights"])
        PortMeta.PortMetaAddCanWriteModulation(b, m["can_write_modulation"])
        PortMeta.PortMetaAddCanTriggerSleep(b, m["can_trigger_sleep"])
        PortMeta.PortMetaAddCanDecideStructure(b, m["can_decide_structure"])
        PortMeta.PortMetaAddMaxPayload(b, m["max_payload"])
        offs.append(PortMeta.PortMetaEnd(b))
    PortCatalog.PortCatalogStartPortsVector(b, 8)
    for o in reversed(offs):
        b.PrependUOffsetTRelative(o)
    vec = b.EndVector()
    PortCatalog.PortCatalogStart(b)
    PortCatalog.PortCatalogAddPorts(b, vec)
    root = PortCatalog.PortCatalogEnd(b)
    b.Finish(root)
    buf = bytes(b.Output())

    cat = PortCatalog.PortCatalog.GetRootAs(buf, 0)
    check(cat.PortsLength() == 8, "L4 catalog has 8 ports")
    for i in range(min(8, cat.PortsLength())):
        pm = cat.Ports(i)
        pid = pm.PortId()
        exp = link_check.PORT_MATRIX[pid]
        check(not pm.CanReadWeights() and not pm.CanWriteWeights(),
              "L4 p%d weight bits false" % pid)
        check(not pm.CanDecideStructure(), "L4 p%d structure false" % pid)
        check(pm.CanWriteModulation() == exp["can_write_modulation"],
              "L4 p%d modulation bit" % pid)
        check(pm.CanTriggerSleep() == exp["can_trigger_sleep"],
              "L4 p%d sleep bit" % pid)
        check(pm.Direction() == exp["direction"], "L4 p%d direction" % pid)
        check(pm.Principal() == exp["principal"], "L4 p%d principal" % pid)
        check(pm.MaxPayload() == exp["max_payload"], "L4 p%d max_payload" % pid)


def test_l5_sleeping():
    s = link_check.Session(sleeping=True)
    s.add_intent(7)
    env = {"schema_version": 1, "msg_type": 4, "payload_type": 4,
           "payload": {"intent_id": 7, "max_len": 16}}
    check(s.execute(env) == link_check.E_SLEEPING, "L5 sleeping -> E_SLEEPING")
    check(len(s.executed) == 0, "L5 not executed while sleeping")
    check(len(s.intents) == 1, "L5 not queued/consumed while sleeping")
    s.wake()
    check(s.execute(env) == link_check.E_OK, "L5 executes after wake")
    check(s.executed == [7], "L5 executed once after wake")


def test_l6_caps_quota():
    check(link_check.validate_caps(0x1F, 100000, 12, 60, 5, 30) ==
          link_check.E_OK, "L6 caps valid")
    check(link_check.validate_caps(0x1F, 0xFFFFFFFF + 1, 12, 60, 5, 30) ==
          link_check.E_BAD_ARG, "L6 max_neurons overflow")
    check(link_check.validate_caps(0x1F, 100000, 65536, 60, 5, 30) ==
          link_check.E_BAD_ARG, "L6 max_links overflow")
    check(link_check.decode_caps(0xFFFFFFFF) == 0x1F, "L6 unknown caps ignored")
    quota = {"max_neurons": 100000, "max_links_per_n": 12}
    check(link_check.check_quota(quota, 99990, 10, 8, 4) == link_check.E_OK,
          "L6 quota boundary ok")
    check(link_check.check_quota(quota, 99995, 10, 8, 4) == link_check.E_QUOTA,
          "L6 neurons quota")
    check(link_check.check_quota(quota, 99990, 0, 10, 3) == link_check.E_QUOTA,
          "L6 links quota")
    store = {"neurons": 99995, "links": 8}
    rc = link_check.check_quota(quota, store["neurons"], 10, store["links"], 0)
    if rc == link_check.E_OK:
        store["neurons"] += 10
    check(store["neurons"] == 99995, "L6 quota reject has no partial write")


def test_l7_unknown_appended_field():
    b = flatbuffers.Builder(0)
    BrainIn.BrainInStart(b)
    BrainIn.BrainInAddModality(b, 1)
    BrainIn.BrainInAddFeatureRef(b, 0xABCDEF)
    BrainIn.BrainInAddFeatureLen(b, 7)
    p = BrainIn.BrainInEnd(b)
    buf = make_envelope(b, 1, p, unknown_slot=0xDEADBEEF)
    env = Envelope.Envelope.GetRootAs(buf, 0)
    bi = payload_view(env, BrainIn.BrainIn)
    check(env.SchemaVersion() == 1 and env.MsgType() == 1 and env.Tick() == 42,
          "L7 known envelope fields readable")
    check(bi.Modality() == 1 and bi.FeatureRef() == 0xABCDEF and
          bi.FeatureLen() == 7, "L7 known payload fields readable")
    check(bi.ContextFlags() == 0, "L7 absent known field stays default")


def test_l8_unknown_msg_type():
    check(link_check.validate_envelope(1, 9, 0) == link_check.E_BAD_ARG,
          "L8 msg_type 9 -> E_BAD_ARG")
    check(link_check.validate_envelope(1, 0, 0) == link_check.E_BAD_ARG,
          "L8 msg_type 0 -> E_BAD_ARG")
    check(link_check.validate_envelope(1, 1, 2) == link_check.E_BAD_ARG,
          "L8 payload/msg mismatch -> E_BAD_ARG")


def main():
    print("Link contract v1 acceptance")
    test_l1_identifier()
    test_l2_roundtrip()
    test_l3_version_gate()
    test_l4_port_matrix()
    test_l5_sleeping()
    test_l6_caps_quota()
    test_l7_unknown_appended_field()
    test_l8_unknown_msg_type()
    print("CHECKS %d FAIL %d" % (CHECKS, FAILS))
    return 0 if FAILS == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
