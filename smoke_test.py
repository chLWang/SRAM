"""Check both methods on four synthetic nodes on CPU. No files or checkpoints required."""

from dataclasses import replace

import numpy as np
import torch

from baselines import conducting_path_only, rail_based, restricted_oracle
from common.conductance import solve_groups
from common.decoder import voltage_to_state
from common.graph import GraphTensor, LocalHierarchyTensor, RELATIONS
from common.matching import select_p1_reference_by_metadata
from ecgr import Circuit, ECGR
from ecgr.electrical import RailConnectivity, switch_features
from radc import Transfer


def example_graph():
    n = 4
    rows = torch.arange(n)
    eye = torch.eye(n).to_sparse()
    relations = {key: eye for key in RELATIONS}
    roles = torch.eye(n, 10).to_sparse()
    local = LocalHierarchyTensor(
        template_count=2, net_semantic_id=rows, net_descriptor_features=torch.rand(n, 4),
        net_template_index=rows % 2, device_kind_id=rows, device_descriptor_features=torch.rand(n, 4),
        device_template_index=rows % 2, net_from_device=eye, device_from_net=eye,
        net_role=roles, device_role=roles, block_template_index=rows % 2,
        query_factor_net_index=rows, query_slot_hash_features=torch.rand(n, 4),
        interface_from_local=relations, interface_from_block=relations,
        block_from_interface=relations, local_from_interface=relations,
    )
    names = np.arange(2 * n, dtype=np.uint64).reshape(n, 2)
    return GraphTensor(
        circuit="target", canonical_name_stream_sha256="", node_count=n,
        block_features=torch.rand(n, 73), net_features=torch.rand(n, 15),
        block_edge_features=torch.rand(n, 6), net_edge_features=torch.rand(n, 6),
        relation_block_to_net=relations, relation_net_to_block=relations,
        block_index=rows, motif_id=rows % 2, slot_id=rows, query_indices=np.arange(n),
        motif_matched=torch.ones(n, 1), coordinates=torch.eye(n) * 2 - 1, name_hash=names,
        condition=torch.rand(13), state=None, value_norm=None, local_hierarchy=local,
        homogeneous=None, p2_base_name_hash=names.copy(),
    )


def observations():
    # Two powered rails, two floating groups and two switches.
    groups = np.arange(4)
    seeds = np.array([0, 1, -1, -1])
    d, s, g, p = np.array([[2, 3], [0, 1], [3, 2], [0, 1]])
    mos = (d, s, g, p, np.ones(2), np.full(2, 0.3))
    physical, inverse = solve_groups(groups, seeds, mos, 4, 4, 1.0)
    network = RailConnectivity(groups, physical[:, 0], physical[:, 1], d, s, g, p.astype(bool))
    features, _ = switch_features(network)
    np.testing.assert_array_equal(rail_based(physical[inverse], 0., 1.), [0., 1., 0., 0.])
    np.testing.assert_allclose(conducting_path_only(physical[inverse], 0., 1.), physical[inverse, 3])
    np.testing.assert_array_equal(restricted_oracle(np.array([-.01, .55, 1.02]), [2, 0]), [1.02, -.01])
    structure = torch.cat((torch.rand(4, 120), torch.from_numpy(features),
                           torch.from_numpy(physical[inverse])), dim=1)
    return structure, network


def check_voltage(v):
    assert v.shape == (4,) and torch.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()


@torch.inference_mode()
def main():
    torch.manual_seed(2027)
    torch.set_num_threads(1)
    graph = example_graph()
    voltage = torch.tensor([0., 1., .35, .91])
    reference = replace(graph, circuit="reference", state=voltage_to_state(voltage),
                        value_norm=voltage, condition=graph.condition + .1)
    assert select_p1_reference_by_metadata(graph, (reference,))[0] == 0
    degree = np.ones(4, dtype=np.int64)
    target = Circuit(graph, torch.rand(4, 24), torch.rand(4, 2), degree)
    donor = Circuit(reference, torch.rand(4, 24), torch.rand(4, 2), degree)
    structure, network = observations()
    slots = torch.arange(12).view(4, 3)
    unmatched = replace(reference, name_hash=reference.name_hash + 100,
                        p2_base_name_hash=reference.p2_base_name_hash + 100, slot_id=graph.slot_id + 10)
    for use_conductance in (False, True):
        model = ECGR(conductance=use_conductance).eval()
        x = structure[:, :model.width]
        independent = model(target, x, slots)
        check_voltage(independent.independent)
        for scenario in ("P1", "P2", "P3"):
            out = model(target, x, slots, protocol=scenario, reference=donor)
            check_voltage(out.paired)
            torch.testing.assert_close(out.independent, independent.independent)
            assert out.evidence[:, -1].bool().all()
            np.testing.assert_allclose(out.relax(network)[:2], [0, 1])
            missing = model(target, x, slots, protocol=scenario, reference=replace(donor, graph=unmatched))
            assert not missing.evidence[:, -1].bool().any()
            torch.testing.assert_close(missing.paired, independent.independent)
        print(type(model.readout).__name__, "independent, P1/P2/P3, unmatched fallback OK")

    radc = Transfer().eval()
    for scenario in ("P1", "P2", "P3"):
        pred, matched = radc(scenario, graph, reference, target_degree=degree, reference_degree=degree)
        check_voltage(pred.value_norm)
        assert matched == graph.node_count
    print("RADC P1/P2/P3 OK")


if __name__ == "__main__":
    main()
